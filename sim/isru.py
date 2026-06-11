from config import (
    ISRU_H2O_KG_H, ISRU_POWER_KW, ISRU_CO2_KG_H, ISRU_CH4_KG_H, ISRU_WEAR_RATE,
    DT_HOURS,
)


class ISRU:
    def __init__(self):
        self.ch4_tank_kg = 0.0
        self.isru_wear = 0.0

    def step(self, isru_on, power_supply):
        h2o_produced_kg = 0.0
        ch4_produced_kg = 0.0
        power_demand_kw = 0.0

        if isru_on:
            h2o_produced_kg = ISRU_H2O_KG_H * DT_HOURS
            ch4_produced_kg = ISRU_CH4_KG_H * DT_HOURS
            power_demand_kw = ISRU_POWER_KW
            self.ch4_tank_kg += ch4_produced_kg
            self.isru_wear = min(1.0, self.isru_wear + ISRU_WEAR_RATE * DT_HOURS)
            self.isru_wear = max(0.0, self.isru_wear)

        return {
            "h2o_produced_isru_kg": h2o_produced_kg,
            "ch4_produced_isru_kg": ch4_produced_kg,
            "power_demand_kw": power_demand_kw,
        }

    def get_obs(self):
        return {
            "isru_wear": self.isru_wear,
            "ch4_tank_kg": self.ch4_tank_kg,
        }
