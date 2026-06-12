import math
from config import (
    GREENHOUSE_AREA_M2, GREENHOUSE_CO2_KG_H, GREENHOUSE_H2O_KG_H,
    GREENHOUSE_O2_KG_H, GREENHOUSE_FOOD_KG_H,
    GREENHOUSE_POWER_KW_M2,
    DT_HOURS, STEPS_PER_SOL,
)


class Greenhouse:
    HABITAT_CO2_BLEED_KG_H = 0.03  # max CO₂ drawn from habitat per hour (for balance)

    def __init__(self):
        self.food_storage_kg = 500.0

    def step(self, atmosphere, water_available, step_in_sol, power_frac=1.0):
        area = GREENHOUSE_AREA_M2
        # Greenhouse has its own internal 12/12 light cycle, not tied to external sun
        internal_step = step_in_sol % (STEPS_PER_SOL // 2)
        is_lit = internal_step < STEPS_PER_SOL // 4  # 6 hours light per half-sol = 12 hr/day

        if not is_lit or power_frac <= 0:
            return {
                "co2_consumed_gh_kg": 0.0,
                "h2o_consumed_gh_kg": 0.0,
                "o2_produced_gh_kg": 0.0,
                "food_produced_kg": 0.0,
                "power_demand_kw": 0.0,
            }

        co2_needed = GREENHOUSE_CO2_KG_H * area * DT_HOURS * power_frac
        h2o_needed = GREENHOUSE_H2O_KG_H * area * DT_HOURS * power_frac
        o2_produced = GREENHOUSE_O2_KG_H * area * DT_HOURS * power_frac
        food_produced = GREENHOUSE_FOOD_KG_H * area * DT_HOURS * power_frac

        # Water limits production
        h2o_scale = min(1.0, water_available / max(h2o_needed, 1e-6))

        # CO₂ from habitat for atmospheric balance (limited bleed)
        co2_from_habitat = min(
            self.HABITAT_CO2_BLEED_KG_H * DT_HOURS,
            atmosphere.co2_kg
        )

        # Remaining CO₂ comes from Mars atmosphere (free, unlimited)
        # Scale production by water availability
        scale = h2o_scale

        co2_consumed = co2_from_habitat
        h2o_consumed = h2o_needed * scale
        o2_produced *= scale
        food_produced *= scale

        self.food_storage_kg += food_produced
        power_demand_kw = GREENHOUSE_POWER_KW_M2 * area * power_frac

        return {
            "co2_consumed_gh_kg": co2_consumed,
            "h2o_consumed_gh_kg": h2o_consumed,
            "o2_produced_gh_kg": o2_produced,
            "food_produced_kg": food_produced,
            "power_demand_kw": power_demand_kw,
        }
