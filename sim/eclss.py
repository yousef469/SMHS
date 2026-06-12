import config as _cfg


from config import (
    OGA_O2_RATE_KG_H, OGA_H2O_CONSUME_KG_H, OGA_POWER_KW,
    SABATIER_CO2_KG_H, SABATIER_H2O_KG_H, SABATIER_CH4_KG_H, SABATIER_POWER_KW,
    SCRUBBER_CO2_KG_H, SCRUBBER_POWER_KW,
    DT_HOURS,
)


class ECLSS:
    def __init__(self):
        self.water_tank_kg = _cfg.WATER_TANK_KG

    def step(self, oga_on, sabatier_on, scrubber_rate, atmosphere, power_supply):
        o2_produced_kg = 0.0
        water_used_oga_kg = 0.0
        h2o_produced_sabatier = 0.0
        ch4_produced_kg = 0.0
        co2_consumed_sabatier = 0.0
        co2_removed = 0.0
        power_demand_kw = 0.0

        if oga_on and self.water_tank_kg > 1.0:
            o2_produced_kg = OGA_O2_RATE_KG_H * DT_HOURS
            water_used_oga_kg = OGA_H2O_CONSUME_KG_H * DT_HOURS
            self.water_tank_kg = max(0.0, self.water_tank_kg - water_used_oga_kg)
            power_demand_kw += OGA_POWER_KW

        if sabatier_on:
            co2_consumed_sabatier = SABATIER_CO2_KG_H * DT_HOURS
            h2o_produced_sabatier = SABATIER_H2O_KG_H * DT_HOURS
            ch4_produced_kg = SABATIER_CH4_KG_H * DT_HOURS
            self.water_tank_kg += h2o_produced_sabatier
            power_demand_kw += SABATIER_POWER_KW

        co2_removed = min(
            SCRUBBER_CO2_KG_H * DT_HOURS * scrubber_rate,
            atmosphere.co2_kg
        )
        power_demand_kw += SCRUBBER_POWER_KW * scrubber_rate

        return {
            "o2_produced_kg": o2_produced_kg,
            "water_used_oga_kg": water_used_oga_kg,
            "co2_consumed_sabatier_kg": co2_consumed_sabatier,
            "co2_removed_scrubber_kg": co2_removed,
            "h2o_produced_sabatier_kg": h2o_produced_sabatier,
            "ch4_produced_kg": ch4_produced_kg,
            "power_demand_kw": power_demand_kw,
        }
