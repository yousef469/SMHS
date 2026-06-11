import os
from dataclasses import dataclass, field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Mars Environment ──────────────────────────────────────────
MARS_SURFACE_PRESSURE = 610.0       # Pa
MARS_ATMO_PCT = {"CO2": 95.3, "N2": 2.7, "Ar": 1.6, "O2": 0.13}
MARS_GRAVITY = 3.721                # m/s²
MARS_SOLAR_CONSTANT = 590.0         # W/m² mean
SOL_DURATION = 88775.0              # seconds (24h 39m)
SOL_HOURS = 24.65                   # hours per sol
MARS_GLOBAL_TEMP_K = 210.0          # mean surface temp K
MARS_TEMP_DAY_K = 250.0             # daytime high
MARS_TEMP_NIGHT_K = 180.0           # nighttime low

# ── Habitat Geometry ──────────────────────────────────────────
HABITAT_VOLUME_M3 = 500.0           # m³ internal volume
HABITAT_SURFACE_AREA_M2 = 400.0     # exterior surface area
HABITAT_R_VALUE = 12.0              # m²·K/W insulation
HABITAT_EMISSIVITY = 0.05           # low-e coating
CREW_SIZE = 4
CREW_METABOLIC_W = 120.0            # W per crew (480 W total)

# ── Atmosphere ────────────────────────────────────────────────
O2_MIN_MBAR = 60.0                  # hypoxia threshold
O2_TARGET_MBAR = 180.0              # Earth sea-level equivalent
O2_MAX_MBAR = 250.0                 # fire risk
CO2_MAX_MBAR = 15.0                 # crew health limit
CO2_SCRUBBER_TARGET_MBAR = 2.0
TARGET_PRESSURE_MBAR = 1013.25      # 1 atm internal
N2_BUFFER_MBAR = TARGET_PRESSURE_MBAR * 0.78  # ~790 mbar

# Crew metabolic rates per person per hour
CREW_O2_KG_H = 0.025                # O2 consumed per hour
CREW_CO2_KG_H = 0.030               # CO2 produced per hour
CREW_H2O_KG_H = 0.002               # water vapor from respiration
CREW_HEAT_W = 120.0                 # metabolic heat

# ── ECLSS Subsystems ──────────────────────────────────────────
# OGA: water electrolysis -> O2 + H2
OGA_O2_RATE_KG_H = 0.15             # O2 produced per hour at 100%
OGA_H2O_CONSUME_KG_H = 0.17         # water consumed per hour
OGA_POWER_KW = 2.0
OGA_WEAR_RATE = 0.0005              # wear per hour of operation

# Sabatier: CO2 + 4H2 -> CH4 + 2H2O
SABATIER_CO2_KG_H = 0.10           # CO2 consumed per hour
SABATIER_H2O_KG_H = 0.082          # water produced per hour
SABATIER_CH4_KG_H = 0.036          # methane produced
SABATIER_POWER_KW = 0.5
SABATIER_WEAR_RATE = 0.0003

# CO2 Scrubber (amine swing bed)
SCRUBBER_CO2_KG_H = 0.12            # CO2 removed per hour at 100%
SCRUBBER_POWER_KW = 0.3
SCRUBBER_WEAR_RATE = 0.0004

# ── ISRU ──────────────────────────────────────────────────────
ISRU_H2O_KG_H = 0.5                 # water extracted per hour
ISRU_POWER_KW = 3.0
ISRU_CO2_KG_H = 0.3                 # CO2 processed
ISRU_CH4_KG_H = 0.1                 # methane produced
ISRU_WEAR_RATE = 0.0006

# ── Power ─────────────────────────────────────────────────────
SOLAR_PANEL_AREA_M2 = 250.0
SOLAR_EFFICIENCY = 0.25
BATTERY_CAPACITY_KWH = 150.0
BATTERY_CHARGE_EFF = 0.90
BATTERY_DISCHARGE_EFF = 0.90
HEATER_POWER_KW = 8.0
BASE_POWER_KW = 0.5                  # computers, lights, life monitors

# ── Maintenance ───────────────────────────────────────────────
WEAR_SIGMOID_MID = 0.7
WEAR_SIGMOID_STEEPNESS = 10.0
FAILURE_THRESHOLD = 0.9              # wear > 0.9 triggers stochastic failure
INSPECTION_INTERVAL_H = 24           # hours between wear reports

# ── Time ──────────────────────────────────────────────────────
DT_MINUTES = 5                       # simulation timestep
DT_HOURS = DT_MINUTES / 60.0
DT_SECONDS = DT_MINUTES * 60.0
STEPS_PER_SOL = int(SOL_HOURS / DT_HOURS)

# ── Training ──────────────────────────────────────────────────
HIDDEN_DIM = 96
TCN_BLOCKS = 4
TCN_KERNEL_SIZE = 3
DROPOUT = 0.2
SEQ_LEN = 128                         # history window for agent
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
EPOCHS = 100
MAX_EPISODE_SOLS = 100
RL_GAMMA = 0.99
RL_GAE_LAMBDA = 0.95
RL_CLIP_EPSILON = 0.2
RL_ENTROPY_COEF = 0.01
RL_VALUE_COEF = 0.5
RL_MAX_GRAD_NORM = 0.5

# ── Paths ─────────────────────────────────────────────────────
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ── Observation/Action spec ───────────────────────────────────
# observations are a flat vector
OBS_KEYS = [
    "o2_mbar", "co2_mbar", "n2_mbar",
    "temp_c", "humidity",
    "battery_kwh", "solar_w", "load_w",
    "scrubber_wear", "oga_wear", "sabatier_wear", "isru_wear",
    "water_tank_kg", "o2_tank_kg", "ch4_tank_kg",
    "food_kg",
]
OBS_DIM = len(OBS_KEYS)

# actions are a continuous vector in [0,1]
ACTION_KEYS = [
    "oga_on", "sabatier_on", "scrubber_rate", "heater_power",
    "isru_on",
]
ACTION_DIM = len(ACTION_KEYS)

# ── Rewards ───────────────────────────────────────────────────
REWARD_O2_OK = 0.0
REWARD_CO2_OK = 0.0
REWARD_TEMP_OK = 0.0
REWARD_STABLE = 0.1                  # per timestep all-green
REWARD_O2_PENALTY = -1.0
REWARD_CO2_PENALTY = -1.0
REWARD_TEMP_PENALTY = -0.5
REWARD_EQUIPMENT_FAILURE = -5.0
REWARD_DEATH = -100.0
REWARD_ISRU_BONUS = 0.5             # per kg CH4 produced
