"""
Rural outreach: several mobile eye-screening vans (agents) must screen as many at-risk people as possible
across remote towns in a limited number of days.

Collective behaviour problem: a town has ONE screening room, so it screens at most CAP people per step no matter
how many vans are there. Vans that crowd the same town waste time; good teams spread out.
The same rules are re-implemented in static/outreach.js for the live browser demo.
"""
import numpy as np

G = 12            # map is G x G cells
N_TOWNS = 12
N_VANS = 3
CAP = 25          # people a town can screen per step (one room)
STEPS = 36        # one episode = 36 half-days (about 3 weeks of outreach)
MOVES = [(0, -1), (0, 1), (1, 0), (-1, 0), (0, 0)]       # N, S, E, W, stay
OBS = 14


class Env:
    def __init__(self, seed=None, fixed=None):
        self.rng = np.random.default_rng(seed)
        self.fixed = fixed            # a real map from tools/build_outreach_map.py: {'towns', 'pop', 'start'}

    def reset(self):
        r = self.rng
        if self.fixed:
            f = self.fixed
            self.towns = np.array(f['towns'], float)
            self.pop = np.array(f['pop'], float)
            self.total = self.pop.sum()
            self.vans = np.array([f['start']] * N_VANS, float)
            self.t = 0
            return self.obs()
        cells = r.choice(G * G, N_TOWNS + N_VANS, replace=False)
        self.towns = np.array([[c % G, c // G] for c in cells[:N_TOWNS]], float)
        self.pop = r.integers(80, 320, N_TOWNS).astype(float)          # at-risk people still to screen
        if r.random() < 0.3:                                             # some maps have smaller, uneven towns (like real regions)
            self.pop = np.maximum(20, self.pop * r.uniform(0.15, 1.0, N_TOWNS)).round()
        self.total = self.pop.sum()
        self.vans = np.array([[c % G, c // G] for c in cells[N_TOWNS:]], float)
        if r.random() < 0.4:                                             # often all vans leave from one depot (a regional hospital)
            self.vans[:] = self.vans[0]
        self.t = 0
        return self.obs()

    def _phi(self, p):
        d = np.abs(self.towns - p).sum(1)                              # Manhattan distance (roads on a grid)
        return float((self.pop / CAP / (1.0 + d)).sum())

    def obs(self):
        out = []
        for i, p in enumerate(self.vans):
            others = np.delete(self.vans, i, 0)
            f = []
            for dx, dy in MOVES:                                        # how promising is each move?
                q = np.clip(p + (dx, dy), 0, G - 1)
                f.append(self._phi(q) / 10.0)
            for dx, dy in MOVES:                                        # how crowded is each move by other vans?
                q = np.clip(p + (dx, dy), 0, G - 1)
                f.append(float((1.0 / (1.0 + np.abs(others - q).sum(1))).sum()))
            here = np.where((self.towns == p).all(1))[0]
            f += [min(1.0, self.pop[here].sum() / CAP) if len(here) else 0.0,
                  float((np.abs(others - p).sum(1) == 0).sum()),
                  1.0 - self.t / STEPS, i / (N_VANS - 1)]                      # agent ID breaks ties between vans that see the same thing
            out.append(f)
        return np.array(out, np.float32)

    def step(self, actions):
        for i, a in enumerate(actions):
            self.vans[i] = np.clip(self.vans[i] + MOVES[a], 0, G - 1)
        rewards = np.zeros(N_VANS)
        screened = 0.0
        for k, town in enumerate(self.towns):
            at = np.where((self.vans == town).all(1))[0]
            if len(at) and self.pop[k] > 0:
                n = min(CAP, self.pop[k])                               # one room: crowding does not help
                self.pop[k] -= n
                screened += n
                rewards[at] += n / CAP / len(at)                        # share the credit between vans there
        rewards -= 0.01 * np.array([a != 4 for a in actions])           # small fuel cost for driving
        self.t += 1
        return self.obs(), rewards, self.t >= STEPS, screened


# ---------- baselines ----------
def random_policy(env, rng):
    return [int(rng.integers(5)) for _ in range(N_VANS)]


def greedy_policy(env, rng=None):
    """Each van heads for the town with the most people per distance, ignoring the other vans."""
    acts = []
    for p in env.vans:
        d = np.abs(env.towns - p).sum(1)
        score = np.where(env.pop > 0, env.pop / (1.0 + d), -1)
        tgt = env.towns[int(np.argmax(score))]
        if (tgt == p).all() or score.max() < 0:
            acts.append(4)
            continue
        dx, dy = np.sign(tgt - p)
        acts.append(2 if dx > 0 else 3 if dx < 0 else 1 if dy > 0 else 0)
    return acts


def split_greedy_policy(env, rng=None):
    """Hand-coded coordination: vans pick their best town in turn, and never chase a town another van has picked."""
    acts, taken = [], set()
    for p in env.vans:
        d = np.abs(env.towns - p).sum(1)
        score = np.where(env.pop > 0, env.pop / (1.0 + d), -1)
        for k in taken:
            score[k] = -1
        if score.max() < 0:
            acts.append(4)
            continue
        k = int(np.argmax(score)); taken.add(k)
        tgt = env.towns[k]
        if (tgt == p).all():
            acts.append(4)
            continue
        dx, dy = np.sign(tgt - p)
        acts.append(2 if dx > 0 else 3 if dx < 0 else 1 if dy > 0 else 0)
    return acts
