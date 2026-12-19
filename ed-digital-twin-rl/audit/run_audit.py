"""Browser driver for the Saivera simulation audit. Also runs in the browser (Pyodide) on the project site.
run(n_ed, n_van, n_route) returns a dict; with 50, 100, 100 it reproduces results.txt and joint-results.txt exactly."""
import numpy as np, json
import benchmark as B, ed_env as ed, routes as R

def boot(x, seed):
    rng = np.random.default_rng(seed)
    return float(x.mean()), [float(v) for v in np.percentile(rng.choice(x, (10000, len(x))).mean(1), [2.5, 97.5])]

def run(n_ed=50, n_van=100, n_route=100, log=print):
    out = {'n': [n_ed, n_van, n_route]}
    rows = []
    for n, d in [(130, 4), (150, 4), (110, 3), (165, 5)]:
        log(f'ED: {n} patients/day, {d} doctors')
        for seed in range(41000, 41000 + n_ed):
            a, b = [B.day(seed, n, d, p) for p in (ed.strict, B.dispatch)]
            rows.append([n, d, *a[1:], *b[1:]])
    a = np.array(rows, float)
    out['ed_scen'] = [[int(n), int(d)] + [float(v) for v in a[a[:, 0] == n][:, 2:].mean(0)] for n, d in [(130, 4), (150, 4), (110, 3), (165, 5)]]
    out['ed_mean'] = [float(v) for v in a[:, 2:].mean(0)]
    rng = np.random.default_rng(100)   # same order of draws as summary.py
    diff = (a[:, 5] - a[:, 2]).reshape(4, n_ed).mean(0)
    log('Vans: DQN, split greedy, reservation')
    v = np.array([[B.coverage(s, k) for k in ('dqn', 'split', 'reserved')] for s in range(51000, 51000 + n_van)])
    res = []
    for x in [diff, v[:, 2] - v[:, 1], v[:, 2] - v[:, 0]]:
        res.append((float(x.mean()), [float(t) for t in np.percentile(rng.choice(x, (10000, len(x))).mean(1), [2.5, 97.5])]))
    out['ed_gain'], out['res_split'], out['res_dqn'] = res
    out['van_mean'] = [float(t) for t in v.mean(0)]
    log('Joint route planner')
    r = []
    for s in range(72000, 72000 + n_route):
        r.append([B.coverage(s, k) for k in ('dqn', 'split', 'reserved')] + list(R.replay(s)))
    r = np.array(r)
    out['route_mean'] = [float(t) for t in r.mean(0)]
    rng = np.random.default_rng(964)   # same as compare.py
    out['joint'] = []
    for i in range(3):
        x = r[:, 3] - r[:, i]
        m, ci = float(x.mean()), [float(t) for t in np.percentile(rng.choice(x, (10000, len(x))).mean(1), [2.5, 97.5])]
        out['joint'].append([m, ci, int((x > 1e-8).sum()), int((abs(x) <= 1e-8).sum()), int((x < -1e-8).sum())])
    return out

if __name__ == '__main__':
    import os, time; os.chdir(os.path.dirname(os.path.abspath(__file__)) or '.')
    import sys; q = '--quick' in sys.argv
    t = time.time(); print(json.dumps(run(*((10, 20, 20) if q else (50, 100, 100))), indent=1)[:2500]); print('seconds', round(time.time() - t, 1))
