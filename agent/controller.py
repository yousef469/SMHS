from config import (
    O2_TARGET_MBAR, BATTERY_CAPACITY_KWH, STEPS_PER_SOL,
    SOLAR_PANEL_AREA_M2, SOLAR_EFFICIENCY, MARS_SOLAR_CONSTANT,
)
import math


class DeterministicController:
    """Layer 3 — deterministic habitat controller."""

    def __init__(self):
        self.o2_target = O2_TARGET_MBAR

    def _is_day(self, step_norm):
        step = int(step_norm * (STEPS_PER_SOL - 1))
        ha = 2 * math.pi * step / STEPS_PER_SOL
        return math.cos(ha) > 0

    def _estimate_solar_kw(self, step_norm, dust):
        """Estimate current solar power from hour angle (not lagged obs)."""
        step = int(step_norm * (STEPS_PER_SOL - 1))
        ha = 2 * math.pi * step / STEPS_PER_SOL
        cos_zenith = max(0, math.cos(ha))
        irradiance = MARS_SOLAR_CONSTANT * cos_zenith
        return SOLAR_PANEL_AREA_M2 * irradiance * SOLAR_EFFICIENCY * dust / 1000.0

    def get_action(self, obs_dict, power, atmosphere, thermal):
        o2 = obs_dict["o2_mbar"]
        co2 = obs_dict["co2_mbar"]
        temp = obs_dict["temp_c"]
        battery = obs_dict["battery_kwh"]
        water = obs_dict["water_tank_kg"]
        dust = obs_dict["seasonal_dust"]
        is_day = self._is_day(obs_dict["step_in_sol"])
        batt_frac = battery / max(BATTERY_CAPACITY_KWH, 1)

        # ── OGA: top up O₂ during the day, conserve at night ────
        if batt_frac < 0.1 and o2 > self.o2_target - 40:
            oga_on = 0.0
        elif o2 < self.o2_target - 20:
            oga_on = 1.0
        elif o2 > self.o2_target + 10:
            oga_on = 0.0
        elif is_day and water > 5:
            oga_on = 0.8
        else:
            oga_on = 0.2

        # ── Sabatier: eat CO₂ during the day + produce water ──
        if co2 > 5.0:
            sabatier_on = 1.0
        elif batt_frac < 0.05 and not is_day:
            sabatier_on = 0.0
        elif is_day:
            sabatier_on = 0.8
        else:
            sabatier_on = 0.3

        # ── Scrubber ───────────────────────────────────────────
        if batt_frac < 0.1:
            scrubber_rate = 0.1
        elif co2 > 4.0:
            scrubber_rate = 0.8
        elif co2 > 1.5:
            scrubber_rate = 0.4
        else:
            scrubber_rate = 0.2

        # ── Heater ─────────────────────────────────────────────
        temp_error = 20.0 - temp
        if batt_frac < 0.1:
            heater_power = max(0.0, min(0.3, temp_error * 0.15))
        else:
            heater_power = max(0.0, min(1.0, temp_error * 0.15))

        # ── ISRU: produce water when solar is good (estimated) ─
        solar_kw = self._estimate_solar_kw(obs_dict["step_in_sol"], dust)
        isru_on = 1.0 if (is_day and solar_kw > 10 and batt_frac > 0.4) else 0.0

        # ── Repair ─────────────────────────────────────────────
        do_repair = 1.0

        return [oga_on, sabatier_on, scrubber_rate, heater_power, isru_on, do_repair]
