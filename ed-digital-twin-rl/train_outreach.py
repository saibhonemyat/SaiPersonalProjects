"""
Multi-agent deep Q-learning for the rural outreach problem, written from scratch in numpy.

    python train_outreach.py            (about 2-4 minutes on a laptop CPU)

Method (independent DQN learners with parameter sharing):
  - every van is an agent; all vans share ONE Q-network (they are identical), each sees its own local observation
  - Q-network: MLP 14 -> 64 -> 64 -> 5 (ReLU), trained with Adam on the Huber loss, backprop written by hand
  - experience replay (all agents' transitions go into one buffer) and a target network updated every 500 steps
  - epsilon-greedy exploration from 1.0 down to 0.05
  - Double DQN target: the online net picks the next action, the target net scores it
  - each map is random, so the agents must learn a general strategy, not one route
Writes models/outreach_dqn.json: weights, learning curve and evaluation against random and greedy baselines.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from outreach_env import CAP, N_TOWNS, N_VANS, OBS, STEPS, Env, greedy_policy, random_policy, split_greedy_policy  # noqa: E402

OUT = os.environ.get('OUT_JSON') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'outreach_dqn.json')
H, A = 64, 5
DUEL = os.environ.get('DUEL') == '1'


class MLP:
    def __init__(self, rng, n_in=OBS, n_out=A):
        he = lambda i, o: rng.normal(0, np.sqrt(2 / i), (i, o)).astype(np.float32)
        self.p = {'W1': he(n_in, H), 'b1': np.zeros(H, np.float32), 'W2': he(H, H), 'b2': np.zeros(H, np.float32),
                  'W3': he(H, n_out) * 0.1, 'b3': np.zeros(n_out, np.float32)}
        if DUEL:                                   # dueling: Q = V(s) + A(s,a) - mean_a A(s,a)
            self.p.update({'Wv': he(H, 1) * 0.1, 'bv': np.zeros(1, np.float32)})
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def forward(self, x):
        p = self.p
        z1 = x @ p['W1'] + p['b1']; h1 = np.maximum(z1, 0)
        z2 = h1 @ p['W2'] + p['b2']; h2 = np.maximum(z2, 0)
        adv = h2 @ p['W3'] + p['b3']
        if DUEL:
            return h2 @ p['Wv'] + p['bv'] + adv - adv.mean(1, keepdims=True), (x, z1, h1, z2, h2)
        return adv, (x, z1, h1, z2, h2)

    def train(self, x, a, target, lr=5e-4):
        q, cache = self.forward(x)
        err = q[np.arange(len(a)), a] - target
        self.backward(cache, q, a, np.clip(err, -1, 1) / len(a), lr)        # Huber loss gradient
        return float(np.mean(np.minimum(err ** 2, np.abs(err))))

    def backward(self, cache, q, a, derr, lr=5e-4):
        x, z1, h1, z2, h2 = cache
        dq = np.zeros_like(q); dq[np.arange(len(a)), a] = derr
        if DUEL:
            dv = dq.sum(1, keepdims=True)                          # dQ/dV = 1 for every action
            dadv = dq - dq.mean(1, keepdims=True)                  # through the mean-subtraction
            g = {'W3': h2.T @ dadv, 'b3': dadv.sum(0), 'Wv': h2.T @ dv, 'bv': dv.sum(0)}
            dh2 = (dadv @ self.p['W3'].T + dv @ self.p['Wv'].T) * (z2 > 0)
        else:
            g = {'W3': h2.T @ dq, 'b3': dq.sum(0)}
            dh2 = dq @ self.p['W3'].T * (z2 > 0)
        g['W2'], g['b2'] = h1.T @ dh2, dh2.sum(0)
        dh1 = dh2 @ self.p['W2'].T * (z1 > 0)
        g['W1'], g['b1'] = x.T @ dh1, dh1.sum(0)
        self.t += 1                                                # Adam
        for k in self.p:
            gk = np.clip(g[k], -5, 5)
            self.m[k] = 0.9 * self.m[k] + 0.1 * gk
            self.v[k] = 0.999 * self.v[k] + 0.001 * gk * gk
            mh, vh = self.m[k] / (1 - 0.9 ** self.t), self.v[k] / (1 - 0.999 ** self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)

    def copy_from(self, other):
        self.p = {k: v.copy() for k, v in other.p.items()}


def evaluate(policy, episodes=60, seed=12345):
    env, rng, scores = Env(seed), np.random.default_rng(seed), []
    for _ in range(episodes):
        env.reset(); done = False
        while not done:
            _, _, done, _ = env.step(policy(env, rng))
        scores.append(100 * (1 - env.pop.sum() / env.total))
    return round(float(np.mean(scores)), 1), round(float(np.std(scores)), 1)


NSTEP = int(os.environ.get('NSTEP', 1))
VDN = os.environ.get('VDN') == '1'      # value decomposition: Q_team = sum of each van's Q, trained on the TEAM reward


def main(episodes=900, seed=0):
    rng = np.random.default_rng(seed)
    net, tgt = MLP(rng), MLP(rng); tgt.copy_from(net)
    env = Env(seed + 1)
    size, buf_i, full = 60000, 0, False
    S = np.zeros((size, OBS), np.float32); S2 = np.zeros_like(S)
    Aa = np.zeros(size, np.int64); R = np.zeros(size, np.float32); D = np.zeros(size, np.float32); G_ = np.zeros(size, np.float32)
    JS = np.zeros((size, N_VANS, OBS), np.float32); JS2 = np.zeros_like(JS); JA = np.zeros((size, N_VANS), np.int64)
    JR = np.zeros(size, np.float32); JD = np.zeros(size, np.float32); ji, jfull = 0, False
    gamma, step, curve, t0 = 0.97, 0, [], time.time()
    for ep in range(episodes):
        eps = max(0.05, 1.0 - ep / (0.6 * episodes))
        o = env.reset(); done = False; hist = []
        while not done:
            q, _ = net.forward(o)
            acts = [int(rng.integers(A)) if rng.random() < eps else int(np.argmax(q[i])) for i in range(N_VANS)]
            o2, r, done, _ = env.step(acts)
            if VDN:                                                # one joint transition per step
                JS[ji], JA[ji], JR[ji], JS2[ji], JD[ji] = o, acts, r.sum(), o2, float(done)
                ji = (ji + 1) % size; jfull = jfull or ji == 0
                o = o2; step += 1
                n = size if jfull else ji
                if n > 700:
                    idx = rng.integers(0, n, 64)
                    nxt = JS2[idx].reshape(-1, OBS)                 # all agents' next observations, stacked
                    q2o, _ = net.forward(nxt); q2t, _ = tgt.forward(nxt)
                    best = q2o.argmax(1)                           # Double DQN per agent
                    qn = q2t[np.arange(len(best)), best].reshape(64, N_VANS).sum(1)
                    y = JR[idx] + gamma * (1 - JD[idx]) * qn       # team target
                    cur = JS[idx].reshape(-1, OBS); act = JA[idx].reshape(-1)
                    q, cache = net.forward(cur)
                    qtot = q[np.arange(len(act)), act].reshape(64, N_VANS).sum(1)
                    derr = np.repeat(np.clip(qtot - y, -1, 1) / 64, N_VANS)   # the team error flows into every agent's Q
                    net.backward(cache, q, act, derr)
                if step % 500 == 0:
                    tgt.copy_from(net)
                continue
            hist.append((o, acts, r))
            # n-step return: store (s_t, a_t, r_t + g r_t+1 + ... , s_t+n); at the end flush the remaining shorter ones
            while len(hist) >= NSTEP or (done and hist):
                so, sa, _ = hist[0]
                ret = sum(gamma ** j * hist[j][2] for j in range(len(hist)))
                for i in range(N_VANS):                            # every agent's experience, one shared buffer
                    S[buf_i], Aa[buf_i], R[buf_i], S2[buf_i], D[buf_i] = so[i], sa[i], ret[i], o2[i], float(done)
                    G_[buf_i] = gamma ** len(hist)
                    buf_i = (buf_i + 1) % size; full = full or buf_i == 0
                hist.pop(0)
                if not done:
                    break
            o = o2; step += 1
            n = size if full else buf_i
            if n > 2000:
                idx = rng.integers(0, n, 64)
                q2_online, _ = net.forward(S2[idx]); q2_tgt, _ = tgt.forward(S2[idx])
                best = q2_online.argmax(1)                         # Double DQN
                y = R[idx] + G_[idx] * (1 - D[idx]) * q2_tgt[np.arange(64), best]
                net.train(S[idx], Aa[idx], y)
            if step % 500 == 0:
                tgt.copy_from(net)
        curve.append(round(100 * (1 - env.pop.sum() / env.total), 1))
        if ep % 50 == 0 or ep == episodes - 1:
            print(f'episode {ep:4d}  eps {eps:.2f}  screened {np.mean(curve[-50:]):5.1f}%  ({time.time() - t0:.0f}s)')

    def dqn_policy(e, _rng):
        q, _ = net.forward(e.obs())
        return [int(np.argmax(q[i])) for i in range(N_VANS)]
    results = {'random': evaluate(random_policy), 'greedy': evaluate(greedy_policy), 'split_greedy': evaluate(split_greedy_policy), 'dqn': evaluate(dqn_policy)}
    print('evaluation on 60 new maps (% of at-risk people screened, mean, sd):', results)
    smooth = [round(float(np.mean(curve[max(0, i - 24):i + 1])), 1) for i in range(0, len(curve), 10)]
    json.dump({'weights': {k: np.round(v, 5).tolist() for k, v in net.p.items()}, 'curve': smooth, 'curve_every': 10,
               'eval': results, 'episodes': episodes, 'config': {'grid': 12, 'towns': N_TOWNS, 'vans': N_VANS, 'cap': CAP, 'steps': STEPS},
               'trained': time.strftime('%Y-%m-%d'), 'seconds': round(time.time() - t0)}, open(OUT, 'w'))
    print('saved', OUT)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 900)
