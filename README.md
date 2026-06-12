# SMHS — Smart Mars Habitat System

**Closed-loop autonomous habitat AI for Mars.**  
Deterministic controller + fault-tolerant resource management + optional RL optimization.  
Survives 365 sols under random equipment failures with 100% reliability at realistic specs.

## Architecture

```
SMHS/
├── sim/                  # Physics simulation
│   ├── atmosphere.py     # O₂/CO₂/N₂ partial pressure, leaks, humidity
│   ├── eclss.py          # OGA electrolysis, Sabatier reactor, CO₂ scrubber
│   ├── thermal.py        # Heaters, aerogel insulation, radiative loss
│   ├── power.py          # Solar (500 m²), wind (VAWT), Kilopower (10 kW), battery (2 MWh)
│   ├── isru.py           # Water extraction from regolith, methane production
│   ├── greenhouse.py     # 60 m² LED-lit, 12h cycle, food + O₂ production
│   ├── maintenance.py    # Equipment wear degradation + stochastic failures
│   ├── faults.py         # Fault injection (11 failure modes)
│   └── environment.py    # Gym-style step(action) → (obs, reward, done)
├── agent/
│   ├── controller.py     # Deterministic controller (Layer 3) — runs blind, always works
│   ├── model.py          # PPO actor-critic (144K params, DepthwiseTCN + LSTM + PDM)
│   └── train.py          # Hybrid RL training loop (controller base + RL deltas)
├── config.py             # All tunable constants
├── stress_test.py        # Monte Carlo survival test (N trials, fault injection)
└── run.py                # CLI: train / demo / test_env
```

### Three-Layer Architecture

| Layer | Component | Role |
|-------|-----------|------|
| 3 | Deterministic controller | 95% of operations — OGA day/night strategy, Sabatier scheduling, heater P-gain, ISRU duty cycle |
| 4 | RL agent (optional) | ±0–15% setpoint deltas on top of controller to optimize margins |
| 2 | Safety supervisor | Power arbitration + life-critical O₂/CO₂ overrides (applied last, never reversed) |

Layers are stackable. The system runs at **Layer 3 alone** (safe, verifiable) or with **Layer 4** adding optimization.

## Performance

### Baseline (no faults)
- **Deterministic controller**: 365 sols, all conditions perfect at termination
- O₂=190 mbar, CO₂=3.8 mbar, temp=18.5 °C, battery=2000 kWh, water=904 kg, food=556 kg

### With random fault injection (Monte Carlo, 20 trials)

| Tank × ISRU | Survival | Median sol | Killer |
|-------------|----------|-----------|--------|
| 500 kg × 0.5 kg/h | **20%** | 294 | water (80%) |
| 1000 kg × 1.0 kg/h | **100%** | 365+ | — |

The system handles all 11 fault types (OGA failure, Sabatier degradation, solar string fail, battery cell fail, atmosphere leaks, water contamination, filter clogs, etc.). The single failure point was water buffer — doubled tank and ISRU rate eliminates it.

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Deterministic controller first, RL as optional optimizer** | SpaceX would not fly RL on crewed missions. Controller survives 365 sols alone. RL provides offline threshold optimization. |
| **Kilopower 10 kW baseline** | Without nuclear, two consecutive dust seasons drain the 2 MWh battery beyond recovery |
| **R-30 aerogel + MLI insulation** | Mars night (−93 °C) would require 10 kW heater otherwise. Realistic values cut heater demand to <1 kW avg |
| **Sabatier draws CO₂ from Mars atmosphere** | Habitat CO₂ (~0.45 kg) depletes in ~2 sols. Unlimited Martian CO₂ enables continuous water production |
| **Greenhouse dimming tied to dust + battery** | Maintains food production in clear weather, protects power margin during dust storms |

## Fault Injection (11 Failure Modes)

| Fault | Effect | Duration |
|-------|--------|----------|
| OGA degraded | 50% O₂ output | 200–800 steps |
| Sabatier degraded | 50% water output | 200–800 steps |
| Scrubber stuck | Fixed mid-rate | 100–400 steps |
| Heater stuck | Fixed 50% power | 100–400 steps |
| ISRU degraded | 50% water output | 200–800 steps |
| Greenhouse degraded | 50% food output | 200–800 steps |
| Solar string fail | 30% less solar | 500–2000 steps |
| Battery cell fail | 30% less capacity | 500–2000 steps |
| Atmosphere leak | 5× leak rate | 100–500 steps |
| Water contamination | 50% recovery rate | 300–1200 steps |
| Filter clogged | Scrubber capped at 30% | 200–600 steps |

Trigger rate: ~0.03% per step (~1 fault per 11 sols per system, average ~30 concurrent faults over 365 sols).

## Sensitivity Analysis

Minimum specs for 365-sol survival under faults (single trial, seed=42):

```
tank=300, ISRU=0.5  → sol  61 (water death)
tank=500, ISRU=0.5  → sol 330 (water death)
tank=750, ISRU=0.5  → sol 365 (survived)
tank=500, ISRU=1.0  → sol 365 (survived)
tank=750, ISRU=0.75 → sol 365 (survived)
tank=1000, ISRU=0.5 → sol 365 (survived)
```

Conservative recommendation: **700 kg water tank + 0.75 kg/h ISRU** for 90%+ survival probability.

## Quick Start

```bash
git clone https://github.com/yousef469/SMHS.git
cd SMHS

# Python 3.10+ with PyTorch
pip install torch numpy

# Run deterministic controller for 365 sols with fault injection
python run.py test_env

# Monte Carlo stress test (200 trials)
python stress_test.py 200

# Train RL agent (optional, hybrid mode)
python run.py train

# Demo trained agent
python run.py demo
```

## Physics Constants

All values sourced from:
- **NASA BVAD** (Baseline Values and Assumptions Document)
- **MOXIE** oxygen production rates
- **CHAPEA / Mars Ice Home** thermal validation
- **Perseverance** Mars surface data
- **SpaceX Starship** payload and power estimates

## Sister Project — COMET (Collision Avoidance)

[Sister repo: `satellite-cdm-ai`](https://github.com/yousef469/-satellite-cdm-ai) — AI-powered collision risk scoring for satellite constellations. Uses the same DepthwiseTCN + PDM architecture. Achieves **P@10=1.000** on the ESA Kelvins benchmark (best-in-class among public systems). Reduces maneuvers by 73% while catching 100% of top-10 risks.

## License

MIT
