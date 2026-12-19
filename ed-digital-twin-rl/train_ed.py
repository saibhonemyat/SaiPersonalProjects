"""
Multi-agent deep Q-learning for the ED digital twin: every doctor is an agent choosing which triage queue to serve.

    python train_ed.py            (a few minutes on a laptop CPU)

- doctors act only when free, so this is a semi-Markov problem: one transition = from one decision of a doctor to
  its next decision; the reward is the team's waiting penalty collected in between, discounted per 5-minute step
- shared Q-network (parameter sharing) 20 -> 64 -> 64 -> 5, Double DQN, experience replay, target network
- invalid actions (empty queues) are masked in both acting and the learning target
- domain randomisation: every training day has a random load (95-165 patients) and 3-5 doctors, so one model
  works across the what-if settings in the app
Writes models/ed_dqn.json with weights, the learning curve and the evaluation against real-world rules.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ed_env as E                     # noqa: E402
from train_outreach import MLP         # noqa: E402  (same hand-written network and Adam optimiser)

OUT = os.environ.get('OUT_JSON') or os.path.join(HERE, 'models', 'ed_dqn.json')
GAMMA = 0.99                           # per 5-minute step (about an 8-hour horizon)
SCALE = 0.1                            # reward scale


def masked(q, valid):
    return np.where(valid, q, -1e9)


def evaluate(policy, seeds=range(1000, 1040), settings=((130, 4), (150, 4), (110, 3), (165, 5))):
    res = {}
    for per, doc in settings:
        ks = [E.run_day(E.ED(s, per, doc).reset(), policy) for s in seeds]
        res[f'{per}/{doc}'] = {'overall': round(float(np.mean([k['overall'] for k in ks])), 1),
                               'ats2': round(float(np.mean([k['ats2'] or 0 for k in ks])), 1),
                               'ats3': round(float(np.mean([k['ats3'] or 0 for k in ks])), 1),
                               'median_wait': round(float(np.mean([k['median_wait_min'] for k in ks])), 1)}
    res['mean_overall'] = round(float(np.mean([v['overall'] for k, v in res.items() if '/' in k])), 1)
    return res


def main(days=1500, seed=0):
    rng = np.random.default_rng(seed)
    net, tgt = MLP(rng, E.OBS, E.A), MLP(rng, E.OBS, E.A)
    tgt.copy_from(net)
    size, bi, full = 100000, 0, False
    S = np.zeros((size, E.OBS), np.float32); S2 = np.zeros_like(S)
    Aa = np.zeros(size, np.int64); R = np.zeros(size, np.float32); Dg = np.zeros(size, np.float32)
    M2 = np.zeros((size, E.A), bool)
    updates, curve, t0 = 0, [], time.time()
    ed = E.ED(seed + 1)
    for day in range(days):
        eps = max(0.05, 1.0 - day / (0.5 * days))
        ed.reset(int(rng.integers(95, 166)), int(rng.integers(3, 6)))
        pend = [None] * ed.n_doc                        # per doctor: [obs, action, reward so far, discount so far]
        while not ed.done():
            for d in range(ed.n_doc):
                if ed.busy[d] == 0 and any(ed.valid()):
                    o, v = ed.obs(), np.array(ed.valid())
                    if pend[d] is not None:                # close this doctor's previous transition
                        po, pa, pr, pg = pend[d]
                        S[bi], Aa[bi], R[bi], S2[bi], Dg[bi], M2[bi] = po, pa, pr, o, pg, v
                        bi = (bi + 1) % size; full = full or bi == 0
                    if rng.random() < eps:
                        a = int(rng.choice(np.flatnonzero(v)))
                    else:
                        q, _ = net.forward(o[None])
                        a = int(np.argmax(masked(q[0], v)))
                    a = E.shield(ed, a)                    # the safety rule overrides the agent for ATS 1
                    ed.assign(d, a)
                    pend[d] = [o, a, 0.0, 1.0]
            cost = ed.tick()
            for p in pend:                                   # shared team penalty while waiting for the next decision
                if p is not None:
                    p[2] -= SCALE * cost * p[3]
                    p[3] *= GAMMA
            n = size if full else bi
            if n > 3000 and ed.t % 2 == 0:
                idx = rng.integers(0, n, 64)
                q2o, _ = net.forward(S2[idx]); q2t, _ = tgt.forward(S2[idx])
                best = masked(q2o, M2[idx]).argmax(1)        # Double DQN with masking
                y = R[idx] + Dg[idx] * q2t[np.arange(64), best]
                net.train(S[idx], Aa[idx], y, lr=3e-4)
                updates += 1
                if updates % 1000 == 0:
                    tgt.copy_from(net)
        for p in pend:                                       # end of day: terminal transitions
            if p is not None:
                S[bi], Aa[bi], R[bi], S2[bi], Dg[bi], M2[bi] = p[0], p[1], p[2], p[0], 0.0, np.ones(E.A, bool)
                bi = (bi + 1) % size; full = full or bi == 0
        curve.append(ed.kpi()['overall'])
        if day % 100 == 0 or day == days - 1:
            print(f'day {day:4d}  eps {eps:.2f}  on time {np.mean(curve[-100:]):5.1f}%  ({time.time() - t0:.0f}s)', flush=True)

    def learned(e):
        q, _ = net.forward(e.obs()[None])
        return int(np.argmax(masked(q[0], np.array(e.valid()))))
    results = {'fcfs': evaluate(E.fcfs), 'strict': evaluate(E.strict), 'ratio': evaluate(E.ratio), 'dqn': evaluate(learned)}
    print(json.dumps({k: v['mean_overall'] for k, v in results.items()}))
    smooth = [round(float(np.mean(curve[max(0, i - 49):i + 1])), 1) for i in range(0, len(curve), 10)]
    json.dump({'weights': {k: np.round(v, 5).tolist() for k, v in net.p.items()}, 'eval': results, 'curve': smooth,
               'days': days, 'trained': time.strftime('%Y-%m-%d'), 'seconds': round(time.time() - t0)}, open(OUT, 'w'))
    print('saved', OUT)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1500)
