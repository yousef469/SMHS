import config as _cfg


from config import (
    ISRU_POWER_KW, ISRU_CO2_KG_H, ISRU_CH4_KG_H, ISRU_WEAR_RATE,
    DT_HOURS,
)


class ISRU:
    def __init__(self):
        self.ch4_tank_kg = 0.0

    def step(self, isru_on, power_available_kw):
        h2o_produced_kg = 0.0
        ch4_produced_kg = 0.0
        co2_consumed_kg = 0.0
        power_demand_kw = 0.0

        if isru_on and power_available_kw >= ISRU_POWER_KW:
            h2o_produced_kg = _cfg.ISRU_H2O_KG_H * DT_HOURS
            ch4_produced_kg = ISRU_CH4_KG_H * DT_HOURS
            co2_consumed_kg = ISRU_CO2_KG_H * DT_HOURS
            power_demand_kw = ISRU_POWER_KW
            self.ch4_tank_kg += ch4_produced_kg

        return {
            "h2o_produced_isru_kg": h2o_produced_kg,
            "ch4_produced_isru_kg": ch4_produced_kg,
            "co2_consumed_isru_kg": co2_consumed_kg,
            "power_demand_kw": power_demand_kw,
        }

    def get_obs(self):
        return {"ch4_tank_kg": self.ch4_tank_kg}
