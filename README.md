# HABITAT — Closed-Loop Mars Habitat AI

Integrated AI for environmental control, predictive maintenance, and in-situ resource utilization on Mars.

## What

A time-stepped Mars habitat simulator + learning agent that jointly optimizes:

1. **Environmental control** — O₂ generation, CO₂ scrubbing, temperature regulation
2. **Predictive maintenance** — Equipment wear tracking, stochastic failure prediction
3. **ISRU** — Water extraction from regolith, methane fuel production

All three run in one physics loop. An RL agent (PPO + TCN) learns to balance them — keep the crew alive while minimizing power and maximizing fuel production.

## Why this doesn't exist yet

NASA's ECLSS uses separate PID controllers per subsystem with human oversight.
MOXIE (oxygen ISRU) is manually operated. Predictive maintenance is threshold-based alerts.

No open-source system learns to optimize all three jointly. That's the gap.

## Architecture

```
habitat_ai/
├── sim/
│   ├── atmosphere.py    # O₂/CO₂/N₂ partial pressure, leaks, humidity
│   ├── eclss.py         # OGA electrolysis, Sabatier reactor, CO₂ scrubber
│   ├── thermal.py       # Heaters, insulation, radiative/conductive loss
│   ├── power.py         # Solar panels, battery, load distribution
│   ├── isru.py          # Water extraction, methane production
│   ├── maintenance.py   # Equipment wear + stochastic failures
│   └── environment.py   # Gym-style step(action) → (obs, reward, done)
├── agent/
│   ├── model.py         # PPO actor-critic with DepthwiseTCN + PDM (~69K params)
│   └── train.py         # PPO training loop with GAE
├── config.py            # NASA-validated constants (BVAD, MOXIE, CHAPEA)
└── run.py               # CLI: train / demo / test_env
```

## Quick Start

```bash
git clone https://github.com/yousef469/habitat-ai.git
cd habitat-ai

# Requires Python 3.10+ with PyTorch
pip install torch numpy

# Test environment
python run.py test_env

# Train agent (PPO)
python run.py train

# Run trained agent
python run.py demo
```

## Physics

Constants sourced from:
- **NASA BVAD** (Baseline Values and Assumptions Document)
- **MOXIE** oxygen production rates (6 g/hr)
- **CHAPEA / Mars Ice Home** thermal validation
- **Perseverance** Mars surface data

## Performance

With a hand-tuned heuristic controller: **~10 sols survival**.
With RL training (in progress): **targeting 100+ sols** with autonomous ISRU production.

## License

MIT
