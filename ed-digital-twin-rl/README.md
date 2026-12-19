<div align="center">

# 🏥 ED Digital Twin + Multi-Agent RL

**Doctors as cooperative RL agents in a simulated emergency department, with a safety shield the AI cannot override**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![NumPy only](https://img.shields.io/badge/NumPy-only-013243?logo=numpy&logoColor=white)
![RL](https://img.shields.io/badge/Multi--agent-Double%20DQN-8E44AD)
![Reproducible](https://img.shields.io/badge/results-reproducible%20%7C%20seeded-2EA44F)
![CPU](https://img.shields.io/badge/runs%20on-laptop%20CPU-555)

[**Live demo**](https://bhonesai-saivera-health.hf.space/edtwin) · [Saivera Health](https://bhonesai-saivera-health.hf.space/) · [Run it](#-run-it) · [Limitations](#-limitations)

</div>

---

A discrete-event simulation of a regional emergency department, where each doctor is a reinforcement
learning agent choosing which triage queue to serve next. A second environment, rural screening vans,
tests learned agents against a joint route planner.

## 📊 Main results

<p align="center"><img src="docs/results.png" alt="Results: learned dispatch 55.0% vs strict triage 50.8% on time; vans DQN 75.5% vs joint planner 87.4% coverage" width="100%"></p>

| Test | Result |
|---|---|
| 🏥 ED: learned dispatch vs strict triage, 200 matched simulated days | **+4.2 percentage points** of patients seen on time (95% CI 3.3–5.2) |
| 🚐 Vans: joint route planner vs learned DQN vans, 100 maps | 87.4% vs 75.5% coverage (**+11.9 points**, 95% CI 10.3–13.5) |

> [!NOTE]
> The van result is a **negative result for RL**: the learned vans did not learn to coordinate, and a
> planner with the full map beats them. I keep it because RL should always be tested against strong
> optimisation baselines.

Rerun every number above with `python audit/run_audit.py`.

## 🧠 How it works

```mermaid
flowchart LR
    A[Patients arrive<br/>busier late morning] --> T[Triage<br/>ATS 1–5]
    T --> Q[(5 waiting queues)]
    Q --> S{Safety shield}
    S -- ATS 1–2 waiting --> U[Serve most urgent first]
    S -- otherwise --> D[Doctor agent<br/>shared Double DQN]
    D --> P[Pick ATS 3–5 queue]
    U --> R[Treatment time]
    P --> R
    R -- doctor free again --> S
```

- **Semi-Markov RL:** doctors only act when free, so one transition runs from one decision to the next, discounted per 5-minute step.
- **Shared Q-network** (20 → 64 → 64 → 5) for all doctors, with Double DQN, replay, a target network and **action masking** for empty queues.
- **Domain randomisation:** every training day has 95–165 patients and 3–5 doctors, so one model works across the what-if settings.
- **Safety shield:** ATS 1 (resuscitation) and ATS 2 (emergency) are always served first, outside the learned policy. The agent only orders ATS 3–5.

## 📁 What is inside
| File | What it does |
|---|---|
| `ed_env.py` | ED simulation in 5-minute steps: arrivals through the day, Australian Triage Scale (ATS 1–5), doctors, waiting targets |
| `train_ed.py` | Multi-agent Double DQN: shared Q-network, semi-Markov discounting (doctors act only when free), action masking, replay, target network, domain randomisation (95–165 patients, 3–5 doctors) |
| `outreach_env.py`, `train_outreach.py` | Rural screening-van environment and its multi-agent DQN; the small NumPy network and Adam optimiser live here |
| `audit/` | Benchmarks, the route planner and the script that reproduces the numbers above |
| `models/` | Trained weights (JSON), so the audit runs without training |

Everything is written in NumPy (no deep learning framework), so it runs on any laptop CPU.

## ▶️ Run it

```
pip install -r requirements.txt
python audit/run_audit.py --quick   # about 2 seconds
python audit/run_audit.py           # full audit, reproduces the table above
python train_ed.py                  # retrain the ED agents (a few minutes on CPU)
python train_outreach.py            # retrain the van agents
```

Retraining overwrites the files in `models/`. All runs are seeded.

## ⚠️ Limitations

- The simulation is synthetic. It is not calibrated against live hospital data, so it is a simulation, not yet a full digital twin.
- The learned policy improves the on-time rate, but the slowest 10% of patients still wait 6–9 hours.

---

<sub>© 2026 Sai Bhone Myat Naing. All rights reserved. Shared for review.</sub>
