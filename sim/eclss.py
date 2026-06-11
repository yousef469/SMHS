from config import (
    OGA_O2_RATE_KG_H, OGA_H2O_CONSUME_KG_H, OGA_POWER_KW, OGA_WEAR_RATE,
    SABATIER_CO2_KG_H, SABATIER_H2O_KG_H, SABATIER_CH4_KG_H, SABATIER_POWER_KW, SABATIER_WEAR_RATE,
    SCRUBBER_CO2_KG_H, SCRUBBER_POWER_KW, SCRUBBER_WEAR_RATE,
    DT_HOURS,
)


class ECLSS:
    def __init__(self):
        self.water_tank_kg = 200.0
        self.oga_wear = 0.0
        self.sabatier_wear = 0.0
        self.scrubber_wear = 0.0

    def step(self, oga_on, sabatier_on, scrubber_rate, atmosphere, power_supply):
        o2_produced_kg = 0.0
        ch4_produced_kg = 0.0
        co2_consumed_sabatier = 0.0
        h2o_produced_sabatier = 0.0
        power_demand_kw = 0.0

        if oga_on and self.water_tank_kg > 1.0:
            o2_produced_kg = OGA_O2_RATE_KG_H * DT_HOURS
            h2o_consumed = OGA_H2O_CONSUME_KG_H * DT_HOURS
            self.water_tank_kg = max(0.0, self.water_tank_kg - h2o_consumed)
            power_demand_kw += OGA_POWER_KW
            self.oga_wear = min(1.0, self.oga_wear + OGA_WEAR_RATE * DT_HOURS)

        if sabatier_on and atmosphere.co2_kg > SABATIER_CO2_KG_H * DT_HOURS:
            co2_consumed_sabatier = SABATIER_CO2_KG_H * DT_HOURS
            h2o_produced_sabatier = SABATIER_H2O_KG_H * DT_HOURS
            ch4_produced_kg = SABATIER_CH4_KG_H * DT_HOURS
            self.water_tank_kg += h2o_produced_sabatier
            power_demand_kw += SABATIER_POWER_KW
            self.sabatier_wear = min(1.0, self.sabatier_wear + SABATIER_WEAR_RATE * DT_HOURS)

        co2_removed = SCRUBBER_CO2_KG_H * DT_HOURS * scrubber_rate
        co2_removed = min(co2_removed, atmosphere.co2_kg)
        power_demand_kw += SCRUBBER_POWER_KW * scrubber_rate
        if scrubber_rate > 0:
            self.scrubber_wear = min(1.0, self.scrubber_wear + SCRUBBER_WEAR_RATE * DT_HOURS * scrubber_rate)

        return {
            "o2_produced_kg": o2_produced_kg,
            "co2_consumed_sabatier_kg": co2_consumed_sabatier,
            "co2_removed_scrubber_kg": co2_removed,
            "h2o_produced_sabatier_kg": h2o_produced_sabatier,
            "ch4_produced_kg": ch4_produced_kg,
            "power_demand_kw": power_demand_kw,
        }
