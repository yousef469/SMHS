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
MARS_TEMP_DAY_K = 290.0             # equatorial daytime high (was 250)
MARS_TEMP_NIGHT_K = 180.0           # nighttime low

# ── Habitat Geometry ──────────────────────────────────────────
HABITAT_VOLUME_M3 = 500.0           # m³ internal volume
HABITAT_SURFACE_AREA_M2 = 400.0     # exterior surface area
HABITAT_R_VALUE = 30.0              # m²·K/W insulation (aerogel, realistic for Mars)
HABITAT_EMISSIVITY = 0.02           # multi-layer insulation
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
CREW_O2_KG_H = 0.035                # O2 consumed per hour (NASA: 0.84 kg/day → 0.035)
CREW_CO2_KG_H = 0.030               # CO2 produced per hour
CREW_H2O_KG_H = 0.02                # water vapor from respiration/perspiration (real: ~0.5 kg/day)
CREW_HEAT_W = 120.0                 # metabolic heat

# ── ECLSS Subsystems ──────────────────────────────────────────
# OGA: water electrolysis -> O2 + H2
OGA_O2_RATE_KG_H = 0.15             # O2 produced per hour at 100%
OGA_H2O_CONSUME_KG_H = 0.17         # water consumed per hour
OGA_POWER_KW = 2.0
OGA_WEAR_RATE = 1e-5                # wear per hour (MTBF ~3-5 years)

# Sabatier: CO2 + 4H2 -> CH4 + 2H2O
SABATIER_CO2_KG_H = 0.10           # CO2 consumed per hour
SABATIER_H2O_KG_H = 0.082          # water produced per hour
SABATIER_CH4_KG_H = 0.036          # methane produced
SABATIER_POWER_KW = 0.5
SABATIER_WEAR_RATE = 1e-5           # wear per hour

# CO2 Scrubber (amine swing bed)
SCRUBBER_CO2_KG_H = 0.12            # CO2 removed per hour at 100%
SCRUBBER_POWER_KW = 0.3
SCRUBBER_WEAR_RATE = 1e-5           # wear per hour

# ── Greenhouse ───────────────────────────────────────────────
GREENHOUSE_AREA_M2 = 60.0           # 60 m² produces 5.2 kg/day food (enough for 4 crew)
GREENHOUSE_H2O_KG_H = 0.02          # actual water consumed per hour per m² (transpiration, not recirculation)
GREENHOUSE_O2_KG_H = 0.0035         # O₂ produced per hour per m² (stoichiometric with food)
GREENHOUSE_CO2_KG_H = 0.005         # CO₂ consumed per hour per m² (from habitat air)
GREENHOUSE_FOOD_KG_H = 0.0070        # food per hour per m² (~5.2 kg/day for 60 m² at 12h light)
GREENHOUSE_POWER_KW_M2 = 0.10       # LED power per m² (efficient modern LEDs)
GREENHOUSE_WEAR_RATE = 1e-5         # wear per hour

# ── Water Recycling ──────────────────────────────────────────
WATER_TANK_KG = 1000.0                  # water storage capacity (was 500)
WATER_RECOVERY_RATE = 0.85               # fraction of consumed water recovered
CREW_WATER_KG_H = 0.15                   # total water consumed per person per hour (drink + hygiene)
WATER_RECYCLE_POWER_KW = 0.5

# ── Dust Seasons ────────────────────────────────────────────
DUST_SEASON_LENGTH_SOLS = 90
DUST_BASELINE = 0.85
DUST_PEAK = 0.3
DUST_DEVIL_CHANCE = 0.02             # per sol
DUST_DEVIL_RESTORE = 0.10
SOLAR_DAILY_NOISE = 0.15
STORM_MIN_SOLS = 3
STORM_MAX_SOLS = 10
STORM_TRIGGER_CHANCE = 0.001         # per step

# ── ISRU (In-Situ Resource Utilization) ───────────────────────
ISRU_H2O_KG_H = 1.0                  # water extracted from regolith per hour (was 0.5)
ISRU_POWER_KW = 3.0
ISRU_CO2_KG_H = 0.0                  # not used — Sabatier handles CO₂
ISRU_CH4_KG_H = 0.0                  # not used — Sabatier handles CH₄
ISRU_WEAR_RATE = 1e-5

# ── Power ─────────────────────────────────────────────────────
SOLAR_PANEL_AREA_M2 = 500.0
SOLAR_EFFICIENCY = 0.25
BATTERY_CAPACITY_KWH = 2000.0
BATTERY_CHARGE_EFF = 0.90
BATTERY_DISCHARGE_EFF = 0.90
HEATER_POWER_KW = 10.0
BASE_POWER_KW = 0.5
KILOPOWER_KW = 10.0                     # nuclear baseline (constant output, no fuel limit)

# ── Wind Power (deployable VAWT) ──────────────────────────────
WIND_TURBINE_AREA_M2 = 20.0
WIND_TURBINE_CP = 0.25
MARS_AIR_DENSITY = 0.02
WIND_BASE_MS = 5.0
WIND_STORM_MS = 30.0
WIND_STORM_MAX_MS = 50.0

# ── Environment ──────────────────────────────────────────────
NUM_ENVS = 8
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
MAX_EPISODE_SOLS = 365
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
    "total_pressure_mbar",
    "battery_kwh", "solar_w", "wind_w", "load_w",
    "seasonal_dust",
    "oga_wear", "sabatier_wear", "scrubber_wear", "isru_wear",
    "greenhouse_wear", "filter_wear",
    "water_tank_kg", "food_kg",
    "step_in_sol",
    "n2_reserve_kg",
]
OBS_DIM = len(OBS_KEYS)

# Fault observation keys (appended to OBS_KEYS for RL, but not part of primary spec)
FAULT_OBS_KEYS = [
    "fault_oga_degraded", "fault_sabatier_degraded", "fault_scrubber_stuck",
    "fault_heater_stuck", "fault_isru_degraded", "fault_greenhouse_degraded",
    "fault_solar_string_fail", "fault_battery_cell_fail", "fault_atmosphere_leak",
    "fault_water_contamination", "fault_filter_clogged",
]
OBS_KEYS_FULL = OBS_KEYS + FAULT_OBS_KEYS
OBS_DIM_FULL = len(OBS_KEYS_FULL)

# ── Actions ──────────────────────────────────────────────────
ACTION_KEYS = [
    "oga_on", "sabatier_on", "scrubber_rate", "heater_power",
    "isru_on", "repair",
]
ACTION_DIM = len(ACTION_KEYS)

# ── Rewards ───────────────────────────────────────────────────
REWARD_O2_OK = 0.1
REWARD_CO2_OK = 0.1
REWARD_TEMP_OK = 0.1
REWARD_STABLE = 0.2                  # per timestep all-green
REWARD_O2_PENALTY = -0.2
REWARD_CO2_PENALTY = -0.2
REWARD_TEMP_PENALTY = -0.1
REWARD_EQUIPMENT_FAILURE = -2.0
REWARD_DEATH = -500.0
REWARD_ISRU_BONUS = 0.1             # per kg CH4 produced
REWARD_REPAIR = 1.0                 # bonus for repairing failed equipment
REWARD_FOOD_RESERVE = 0.05          # per 100 kg food above zero
REWARD_WATER_RESERVE = 0.05         # per 100 kg water above zero
REWARD_BATTERY_PER_KWH = 0.001      # per kWh of battery remaining
REWARD_SOL_SURVIVED = 1.0           # bonus at each sol boundary
REWARD_SOL_MILESTONES = {30: 50, 90: 100, 180: 200, 365: 500}  # milestone bonuses

# ── Safety thresholds (used by safety supervisor) ────────────
BATTERY_CRITICAL_KWH = 80.0          # below this: shed greenhouse
BATTERY_EMERGENCY_KWH = 30.0        # below this: shed ISRU + reduce OGA
BATTERY_DEAD_KWH = 10.0             # below this: emergency mode (only base + heater)
O2_CRITICAL_MBAR = 75.0             # below this: force OGA on override
CO2_EMERGENCY_MBAR = 8.0            # above this: force Sabatier + scrubber
