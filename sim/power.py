import math
import random
from config import (
    SOLAR_PANEL_AREA_M2, SOLAR_EFFICIENCY,
    BATTERY_CAPACITY_KWH, BATTERY_CHARGE_EFF, BATTERY_DISCHARGE_EFF,
    MARS_SOLAR_CONSTANT, DT_HOURS,
)


class Power:
    def __init__(self):
        self.battery_kwh = BATTERY_CAPACITY_KWH * 0.9
        self.solar_w = 0.0
        self.dust_factor = 1.0

    def step(self, solar_hour_angle, total_load_kw, storm_active):
        irradiance = self._solar_irradiance(solar_hour_angle)
        self.dust_factor = max(0.1, self.dust_factor + (-0.01 if storm_active else 0.005) * DT_HOURS)
        self.dust_factor = min(1.0, self.dust_factor)

        self.solar_w = SOLAR_PANEL_AREA_M2 * irradiance * SOLAR_EFFICIENCY * self.dust_factor
        solar_kw = self.solar_w / 1000.0

        net_kw = solar_kw - total_load_kw
        if net_kw > 0:
            charge = net_kw * DT_HOURS * BATTERY_CHARGE_EFF
            self.battery_kwh = min(BATTERY_CAPACITY_KWH, self.battery_kwh + charge)
        else:
            discharge = abs(net_kw) * DT_HOURS / BATTERY_DISCHARGE_EFF
            self.battery_kwh = max(0.0, self.battery_kwh - discharge)

        return {
            "solar_kw": solar_kw,
            "battery_kwh": self.battery_kwh,
            "dust_factor": self.dust_factor,
            "irradiance_w_m2": irradiance,
        }

    def _solar_irradiance(self, hour_angle):
        cos_zenith = max(0, math.cos(hour_angle))
        return MARS_SOLAR_CONSTANT * cos_zenith

    def get_obs(self):
        return {
            "battery_kwh": self.battery_kwh,
            "solar_w": self.solar_w,
        }
