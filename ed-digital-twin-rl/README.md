# ED digital twin + multi-agent RL

A discrete-event simulation of a regional emergency department, with doctors trained as cooperative
reinforcement learning agents to choose which triage queue to serve next. It also has a second
environment: rural screening vans, where learned agents are tested against a joint route planner.

This is the research code behind the simulations on my project site, Saivera Health:
https://bhonesai-saivera-health.hf.space/edtwin

## Main results (rerun with `python audit/run_audit.py`)

| Test | Result |
|---|---|
| ED: learned dispatch vs strict triage, 200 matched simulated days | **+4.2 percentage points** of patients seen on time (95% CI 3.3–5.2) |
| Vans: joint route planner vs learned DQN vans, 100 maps | 87.4% vs 75.5% coverage (**+11.9 points**, 95% CI 10.3–13.5) |

The second result is a negative result for RL: the learned vans did not learn to coordinate,
and a planner with the full map beats them. I keep it because RL should always be tested against
strong optimisation baselines.

## What is inside

| File | What it does |
|---|---|
| `ed_env.py` | ED simulation in 5-minute steps: arrivals through the day, Australian Triage Scale (ATS 1–5), doctors, waiting targets |
| `train_ed.py` | Multi-agent Double DQN: shared Q-network, semi-Markov discounting (doctors act only when free), action masking, replay, target network, domain randomisation (95–165 patients, 3–5 doctors) |
| `outreach_env.py`, `train_outreach.py` | Rural screening-van environment and its multi-agent DQN; the small NumPy network and Adam optimiser live here |
| `audit/` | Benchmarks, the route planner and the script that reproduces the numbers above |
| `models/` | Trained weights (JSON), so the audit runs without training |

**Safety rule:** the two most urgent triage categories (ATS 1–2) are always served first, outside
the learned policy. The agent only decides among the remaining queues.

Everything is written in NumPy (no deep learning framework), so it runs on any laptop CPU.

## Run it

```
pip install -r requirements.txt
python audit/run_audit.py --quick   # about 2 seconds
python audit/run_audit.py           # full audit, reproduces the table above
python train_ed.py                  # retrain the ED agents (a few minutes on CPU)
python train_outreach.py            # retrain the van agents
```

Retraining overwrites the files in `models/`. All runs are seeded.

## Limitations

- The simulation is synthetic. It is not calibrated against live hospital data, so it is a simulation, not yet a full digital twin.
- The learned policy improves the on-time rate, but the slowest 10% of patients still wait 6–9 hours.

© 2026 Sai Bhone Myat Naing. All rights reserved. Shared for review.
