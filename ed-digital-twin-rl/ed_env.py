"""
Emergency department digital twin (discrete-event simulation in 5-minute steps).

Patients arrive through the day (busier from late morning to evening), are triaged on the Australian Triage
Scale (ATS 1 = resuscitation ... ATS 5 = non-urgent), wait, and are seen by one of the doctors.
Each doctor is an agent: when free, it chooses which triage queue to take the longest-waiting patient from.
The Australian performance measure is the % of patients seen within their ATS target time.

The twin is "calibrated" by its parameters (arrivals per day, number of doctors, case mix, treatment times),
which can be changed to match a real ED; static/edtwin.js runs the same rules in the browser.
"""
import math

import numpy as np

STEP_MIN = 5
DAY = 24 * 60 // STEP_MIN                     # 288 steps
TARGET_MIN = [2, 10, 30, 60, 120]             # ATS target times to be seen (minutes)
TARGET = [max(1, t // STEP_MIN) for t in TARGET_MIN]
MIX = [0.01, 0.12, 0.36, 0.40, 0.11]          # realistic case mix (ATS 1..5)
TREAT_MIN = [90, 60, 45, 30, 20]              # mean doctor time per patient (minutes)
WEIGHT = [20.0, 8.0, 6.0, 1.0, 1.0]           # penalty when a patient becomes late: urgent patients count far more
# relative arrivals by hour (quiet overnight, peak late morning to evening)
HOURLY = [0.45, 0.4, 0.35, 0.3, 0.3, 0.35, 0.5, 0.7, 0.95, 1.15, 1.3, 1.35, 1.35, 1.3, 1.25, 1.2,
          1.2, 1.25, 1.3, 1.25, 1.1, 0.9, 0.7, 0.55]
OBS = 20
A = 5                                          # pick a patient from ATS queue 1..5


class ED:
    def __init__(self, seed=None, per_day=130, doctors=4):
        self.rng = np.random.default_rng(seed)
        self.per_day, self.n_doc = per_day, doctors

    def reset(self, per_day=None, doctors=None):
        if per_day:
            self.per_day = per_day
        if doctors:
            self.n_doc = doctors
        self.t = 0
        self.queues = [[] for _ in range(5)]        # arrival step of each waiting patient
        self.busy = [0] * self.n_doc                # steps left with current patient
        self.seen = []                              # (category, wait in steps)
        self.waiting_cost = 0.0
        return self

    def arrivals(self):
        h = (self.t * STEP_MIN // 60) % 24
        lam = self.per_day * HOURLY[h] / sum(HOURLY) / (60 // STEP_MIN)
        for _ in range(self.rng.poisson(lam)):
            c = int(self.rng.choice(5, p=MIX))
            self.queues[c].append(self.t)

    def obs(self):
        f = []
        for c in range(5):
            q = self.queues[c]
            oldest = (self.t - q[0]) / TARGET[c] if q else 0.0
            over = sum(1 for a in q if self.t - a > TARGET[c])
            f += [len(q) / 10.0, min(oldest, 4.0) / 4.0, over / 10.0]
        h = self.t * STEP_MIN / 60.0
        f += [math.sin(2 * math.pi * h / 24), math.cos(2 * math.pi * h / 24),
              sum(1 for b in self.busy if b == 0) / self.n_doc, sum(len(q) for q in self.queues) / 30.0,
              self.n_doc / 6.0]
        return np.array(f, np.float32)

    def valid(self):
        return [len(q) > 0 for q in self.queues]

    def assign(self, d, c):
        """Doctor d takes the longest-waiting patient from ATS queue c."""
        arr = self.queues[c].pop(0)
        self.seen.append((c, self.t - arr))
        mean = TREAT_MIN[c] / STEP_MIN
        self.busy[d] = max(1, int(round(self.rng.lognormal(math.log(mean) - 0.125, 0.5))))

    def cost_now(self):
        """Penalty for this 5-minute step: each patient who has JUST gone past their ATS target (counted once),
        weighted by urgency. This lines the reward up with the real measure, % seen within target."""
        return sum(WEIGHT[c] * sum(1 for a in q if self.t - a == TARGET[c] + 1) for c, q in enumerate(self.queues))

    def tick(self):
        self.busy = [max(0, b - 1) for b in self.busy]
        self.t += 1
        self.arrivals()
        c = self.cost_now()
        self.waiting_cost += c
        return c

    def done(self):
        return self.t >= DAY

    def kpi(self):
        """% seen within ATS target (by category and overall), counting patients still waiting at the end as late."""
        out, tot_ok, tot = {}, 0, 0
        for c in range(5):
            w = [x for k, x in self.seen if k == c]
            late_left = sum(1 for a in self.queues[c] if self.t - a > TARGET[c])
            ok = sum(1 for x in w if x <= TARGET[c])
            n = len(w) + late_left
            out[f'ats{c + 1}'] = round(100 * ok / n, 1) if n else None
            tot_ok += ok; tot += n
        out['overall'] = round(100 * tot_ok / tot, 1) if tot else None
        waits = [x * STEP_MIN for _, x in self.seen]
        out['median_wait_min'] = float(np.median(waits)) if waits else 0.0
        out['patients'] = tot
        return out


# ---------- rules used in real EDs (baselines) ----------
def fcfs(ed):
    """First come, first served: the patient who arrived earliest, whatever their triage."""
    best, c_best = None, None
    for c, q in enumerate(ed.queues):
        if q and (best is None or q[0] < best):
            best, c_best = q[0], c
    return c_best


def strict(ed):
    """Strict triage order: always the most urgent category first."""
    return next(c for c, q in enumerate(ed.queues) if q)


def ratio(ed):
    """Most overdue relative to its target (wait / ATS target), the common 'clinical judgement' rule."""
    return max((c for c, q in enumerate(ed.queues) if q), key=lambda c: (ed.t - ed.queues[c][0] + 1) / TARGET[c])


def shield(ed, c):
    """Safety rule outside any AI: ATS 1 (resuscitation) and ATS 2 (emergency) patients are always seen first.
    The learned doctors only decide the order of ATS 3-5, where real EDs also use judgement."""
    return 0 if ed.queues[0] else 1 if ed.queues[1] else c


def run_day(ed, choose):
    while not ed.done():
        for d in range(ed.n_doc):
            if ed.busy[d] == 0 and any(ed.valid()):
                ed.assign(d, shield(ed, choose(ed)))
        ed.tick()
    return ed.kpi()
