import math
import random as _random
from config import (
    SOLAR_PANEL_AREA_M2, SOLAR_EFFICIENCY,
    BATTERY_CAPACITY_KWH, BATTERY_CHARGE_EFF, BATTERY_DISCHARGE_EFF,
    MARS_SOLAR_CONSTANT, DT_HOURS, STEPS_PER_SOL, KILOPOWER_KW,
    DUST_SEASON_LENGTH_SOLS, DUST_BASELINE, DUST_PEAK,
    DUST_DEVIL_CHANCE, DUST_DEVIL_RESTORE, SOLAR_DAILY_NOISE,
    STORM_MIN_SOLS, STORM_MAX_SOLS, STORM_TRIGGER_CHANCE,
    WIND_TURBINE_AREA_M2, WIND_TURBINE_CP, MARS_AIR_DENSITY,
    WIND_BASE_MS, WIND_STORM_MS, WIND_STORM_MAX_MS,
)


class Power:
    def __init__(self):
        self.battery_kwh = BATTERY_CAPACITY_KWH * 0.9
        self.solar_w = 0.0
        self.wind_w = 0.0
        self.dust_factor = 1.0
        self.storm_active = False
        self.storm_timer = 0
        self.regional_storm_active = False
        self.regional_storm_timer = 0
        self._daily_noise = 1.0
        self._wind_speed_ms = WIND_BASE_MS
        self._sol_counter = -1
        self.seasonal_dust = DUST_BASELINE
        self.combined_dust = DUST_BASELINE

    def step(self, solar_hour_angle, total_load_kw, sol, solar_fault=False, battery_fault=False):
        # New sol: sample daily noise, dust devils, wind
        if sol != self._sol_counter:
            self._sol_counter = sol
            self._daily_noise = 1.0 + _random.uniform(-SOLAR_DAILY_NOISE, SOLAR_DAILY_NOISE)

            # Dust devil cleaning
            if _random.random() < DUST_DEVIL_CHANCE and self.dust_factor < 1.0:
                lost = 1.0 - self.dust_factor
                self.dust_factor = min(1.0, self.dust_factor + lost * DUST_DEVIL_RESTORE)

        # Regional storm lifecycle
        if self.regional_storm_active:
            self.regional_storm_timer -= 1
            if self.regional_storm_timer <= 0:
                self.regional_storm_active = False

        # Random storm trigger
        if not self.regional_storm_active and not self.storm_active:
            if _random.random() < STORM_TRIGGER_CHANCE:
                self.regional_storm_active = True
                self.regional_storm_timer = _random.randint(STORM_MIN_SOLS, STORM_MAX_SOLS) * STEPS_PER_SOL

        # Dust storm lifecycle (inherited from old code for short events)
        if self.storm_active:
            self.storm_timer -= 1
            if self.storm_timer <= 0:
                self.storm_active = False
                self.dust_factor = max(self.dust_factor, 0.3)

        # Compute seasonal dust
        phase = (sol % DUST_SEASON_LENGTH_SOLS) / DUST_SEASON_LENGTH_SOLS
        seasonal_dust = DUST_BASELINE - (DUST_BASELINE - DUST_PEAK) * 0.5 * (1 - math.cos(2 * math.pi * phase))

        # Total dust factor (panel condition × seasonal atmosphere × regional storm)
        dust = self.dust_factor * seasonal_dust
        if self.regional_storm_active:
            dust *= 0.5
        self.seasonal_dust = seasonal_dust
        self.combined_dust = dust  # regional storm cuts solar 50%

        # Solar power
        irradiance = self._solar_irradiance(solar_hour_angle)
        self.solar_w = SOLAR_PANEL_AREA_M2 * irradiance * SOLAR_EFFICIENCY * dust * self._daily_noise
        if solar_fault:
            self.solar_w *= 0.7
        solar_kw = self.solar_w / 1000.0

        # Wind power (only significant during storms)
        if self.regional_storm_active or self.storm_active:
            wind_speed = WIND_STORM_MS + _random.random() * (WIND_STORM_MAX_MS - WIND_STORM_MS)
        else:
            wind_speed = WIND_BASE_MS * _random.uniform(0.5, 1.5)
        self._wind_speed_ms = wind_speed

        # P = 0.5 * ρ * A * v³ * Cp
        wind_power_w = 0.5 * MARS_AIR_DENSITY * WIND_TURBINE_AREA_M2 * (wind_speed ** 3) * WIND_TURBINE_CP
        self.wind_w = wind_power_w
        wind_kw = wind_power_w / 1000.0

        total_supply_kw = solar_kw + wind_kw + KILOPOWER_KW
        net_kw = total_supply_kw - total_load_kw

        effective_capacity = BATTERY_CAPACITY_KWH * (0.7 if battery_fault else 1.0)

        if net_kw > 0:
            charge = net_kw * DT_HOURS * BATTERY_CHARGE_EFF
            self.battery_kwh = min(effective_capacity, self.battery_kwh + charge)
        else:
            discharge = abs(net_kw) * DT_HOURS / BATTERY_DISCHARGE_EFF
            self.battery_kwh = max(0.0, self.battery_kwh - discharge)

        return {
            "solar_kw": solar_kw,
            "wind_kw": wind_kw,
            "wind_speed_ms": wind_speed,
            "battery_kwh": self.battery_kwh,
            "dust_factor": dust,
            "seasonal_dust": seasonal_dust,
            "irradiance_w_m2": irradiance,
            "daily_noise": self._daily_noise,
        }

    def trigger_storm(self):
        self.storm_active = True
        self.storm_timer = 20
        self.dust_factor = 0.3

    def _solar_irradiance(self, hour_angle):
        cos_zenith = max(0, math.cos(hour_angle))
        return MARS_SOLAR_CONSTANT * cos_zenith

    def get_obs(self):
        return {
            "battery_kwh": self.battery_kwh,
            "solar_w": self.solar_w,
        }
