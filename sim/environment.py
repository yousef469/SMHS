import math
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from config import (
    CREW_SIZE, DT_HOURS, STEPS_PER_SOL, MAX_EPISODE_SOLS,
    O2_MIN_MBAR, O2_TARGET_MBAR, O2_MAX_MBAR,
    CO2_MAX_MBAR, TARGET_PRESSURE_MBAR,
    OBS_KEYS, OBS_DIM, ACTION_KEYS, ACTION_DIM,
    REWARD_O2_OK, REWARD_CO2_OK, REWARD_TEMP_OK, REWARD_STABLE,
    REWARD_O2_PENALTY, REWARD_CO2_PENALTY, REWARD_TEMP_PENALTY,
    REWARD_EQUIPMENT_FAILURE, REWARD_DEATH, REWARD_ISRU_BONUS,
    BASE_POWER_KW,
)
from sim.atmosphere import Atmosphere
from sim.eclss import ECLSS
from sim.thermal import Thermal
from sim.power import Power
from sim.isru import ISRU
from sim.maintenance import Maintenance


@dataclass
class HabitatState:
    sol: int = 0
    step_in_sol: int = 0
    o2_mbar: float = O2_TARGET_MBAR
    co2_mbar: float = 0.5
    n2_mbar: float = TARGET_PRESSURE_MBAR * 0.78
    temp_c: float = 20.0
    humidity: float = 0.3
    battery_kwh: float = 50.0
    solar_w: float = 0.0
    load_w: float = 0.0
    water_tank_kg: float = 200.0
    o2_tank_kg: float = 0.0  # not used yet
    ch4_tank_kg: float = 0.0
    food_kg: float = 500.0
    oga_wear: float = 0.0
    sabatier_wear: float = 0.0
    scrubber_wear: float = 0.0
    isru_wear: float = 0.0
    filter_wear: float = 0.0
    deaths: int = 0
    total_power_consumed_kwh: float = 0.0
    total_ch4_produced_kg: float = 0.0
    total_maneuvers_or_actions: int = 0


class HabitatEnv:
    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)
        self.atmosphere = Atmosphere()
        self.eclss = ECLSS()
        self.thermal = Thermal()
        self.power = Power()
        self.isru = ISRU()
        self.maintenance = Maintenance()
        self.sol = 0
        self.step_in_sol = 0
        self.storm_active = False
        self.storm_timer = 0
        self.state = HabitatState()
        self._done = False
        self._history = []

    def reset(self):
        self.atmosphere = Atmosphere()
        self.eclss = ECLSS()
        self.thermal = Thermal()
        self.power = Power()
        self.isru = ISRU()
        self.maintenance = Maintenance()
        self.sol = 0
        self.step_in_sol = 0
        self.storm_active = False
        self.storm_timer = 0
        self._done = False
        self._history = []
        self.state = HabitatState()
        return self._get_obs()

    def step(self, action: np.ndarray):
        if self._done:
            return self._get_obs(), 0.0, True, {}

        action = np.clip(action, 0.0, 1.0)
        action_dict = {key: action[i] for i, key in enumerate(ACTION_KEYS)}

        oga_on = action_dict["oga_on"] > 0.5
        sabatier_on = action_dict["sabatier_on"] > 0.5
        scrubber_rate = action_dict["scrubber_rate"]
        heater_power_frac = action_dict["heater_power"]
        isru_on = action_dict["isru_on"] > 0.5

        # Solar hour angle
        hour_angle = 2 * math.pi * self.step_in_sol / STEPS_PER_SOL

        # Storm events
        if self.storm_active:
            self.storm_timer -= 1
            if self.storm_timer <= 0:
                self.storm_active = False
        elif self.rng.random() < 0.001:
            self.storm_active = True
            self.storm_timer = self.rng.integers(10, 50)

        # Check equipment failures
        failures = self.maintenance.step({
            "oga": 1.0 if oga_on else 0.0,
            "sabatier": 1.0 if sabatier_on else 0.0,
            "scrubber": scrubber_rate,
            "isru": 1.0 if isru_on else 0.0,
            "filter": 0.2,
        })
        oga_on = oga_on and not self.maintenance.equipment["oga"]["failed"]
        sabatier_on = sabatier_on and not self.maintenance.equipment["sabatier"]["failed"]
        scrubber_rate = scrubber_rate * (0.0 if self.maintenance.equipment["scrubber"]["failed"] else 1.0)
        isru_on = isru_on and not self.maintenance.equipment["isru"]["failed"]

        # Step each subsystem
        eclss_result = self.eclss.step(oga_on, sabatier_on, scrubber_rate, self.atmosphere, self.power)
        thermal_result = self.thermal.step(heater_power_frac, hour_angle, self.atmosphere)
        power_result = self.power.step(hour_angle, 0.0, self.storm_active)
        isru_result = self.isru.step(isru_on, self.power)

        # Calculate total load
        total_load_kw = (
            BASE_POWER_KW
            + eclss_result["power_demand_kw"]
            + thermal_result["heater_energy_consumed_kwh"] / DT_HOURS
            + isru_result["power_demand_kw"]
        )
        power_result = self.power.step(hour_angle, total_load_kw, self.storm_active)

        # Update atmosphere
        self.atmosphere.step(
            eclss_result["o2_produced_kg"],
            eclss_result["co2_removed_scrubber_kg"],
            eclss_result["co2_consumed_sabatier_kg"],
            self.thermal.temp_k,
        )

        # Forward water from ISRU and Sabatier to ECLSS water tank
        water_gain = isru_result["h2o_produced_isru_kg"] + eclss_result["h2o_produced_sabatier_kg"]
        self.eclss.water_tank_kg += water_gain
        self.isru.ch4_tank_kg += isru_result["ch4_produced_isru_kg"]

        # Food consumption
        self.state.food_kg -= 0.05 * DT_HOURS * CREW_SIZE  # ~1.2 kg/person/sol
        self.state.food_kg = max(0.0, self.state.food_kg)

        # Update state
        obs = self.atmosphere.get_obs()
        self.state.sol = self.sol
        self.state.step_in_sol = self.step_in_sol
        self.state.o2_mbar = obs["o2_mbar"]
        self.state.co2_mbar = obs["co2_mbar"]
        self.state.n2_mbar = obs["n2_mbar"]
        self.state.temp_c = self.thermal.temp_k - 273.15
        self.state.humidity = self.atmosphere.humidity
        self.state.battery_kwh = self.power.battery_kwh
        self.state.solar_w = self.power.solar_w
        self.state.load_w = total_load_kw * 1000.0
        self.state.water_tank_kg = self.eclss.water_tank_kg
        self.state.ch4_tank_kg = self.isru.ch4_tank_kg
        self.state.oga_wear = self.eclss.oga_wear
        self.state.sabatier_wear = self.eclss.sabatier_wear
        self.state.scrubber_wear = self.eclss.scrubber_wear
        self.state.isru_wear = self.isru.isru_wear
        self.state.filter_wear = self.maintenance.equipment["filter"]["wear"]
        self.state.total_power_consumed_kwh += total_load_kw * DT_HOURS
        self.state.total_ch4_produced_kg += isru_result["ch4_produced_isru_kg"]
        if oga_on or sabatier_on or isru_on or heater_power_frac > 0.1:
            self.state.total_maneuvers_or_actions += 1

        # Advance time
        self.step_in_sol += 1
        if self.step_in_sol >= STEPS_PER_SOL:
            self.step_in_sol = 0
            self.sol += 1

        # Check death conditions
        deaths = 0
        if self.state.o2_mbar < O2_MIN_MBAR:
            deaths = CREW_SIZE
        elif self.state.co2_mbar > CO2_MAX_MBAR:
            deaths = CREW_SIZE
        elif self.state.temp_c < -10 or self.state.temp_c > 45:
            deaths = 1
        elif self.state.food_kg <= 0 and self.sol > 1:
            deaths = CREW_SIZE
        elif self.power.battery_kwh <= 0 and self.power.solar_w < 10:
            if self.rng.random() < 0.01:
                deaths = 1
        self.state.deaths += deaths

        # Reward
        reward = self._compute_reward(
            oga_on, sabatier_on, isru_on,
            isru_result["ch4_produced_isru_kg"],
            failures, deaths,
        )

        done = deaths > 0 or self.sol >= MAX_EPISODE_SOLS or self.state.food_kg <= 0

        info = {
            "deaths": deaths,
            "failures": failures,
            "sol": self.sol,
            "o2_mbar": self.state.o2_mbar,
            "co2_mbar": self.state.co2_mbar,
            "temp_c": self.state.temp_c,
            "battery_kwh": self.state.battery_kwh,
        }

        self._history.append(self.state.__dict__.copy())
        return self._get_obs(), reward, done, info

    def _compute_reward(self, oga_on, sabatier_on, isru_on, ch4_produced, failures, deaths):
        reward = 0.0

        o2_ok = self.atmosphere.o2_mbar >= O2_MIN_MBAR and self.atmosphere.o2_mbar <= O2_MAX_MBAR
        co2_ok = self.atmosphere.co2_mbar <= CO2_MAX_MBAR
        temp_ok = 278.15 <= self.thermal.temp_k <= 308.15

        if o2_ok:
            reward += REWARD_O2_OK
        else:
            reward += REWARD_O2_PENALTY

        if co2_ok:
            reward += REWARD_CO2_OK
        else:
            reward += REWARD_CO2_PENALTY

        if temp_ok:
            reward += REWARD_TEMP_OK
        else:
            reward += REWARD_TEMP_PENALTY

        if o2_ok and co2_ok and temp_ok:
            reward += REWARD_STABLE

        for failure in failures:
            reward += REWARD_EQUIPMENT_FAILURE

        if deaths > 0:
            reward += REWARD_DEATH * deaths / CREW_SIZE

        reward += ch4_produced * REWARD_ISRU_BONUS

        # Efficiency bonus: minimize power while staying safe
        if o2_ok and co2_ok and temp_ok:
            load_kw = self.state.load_w / 1000.0
            reward += max(0, 1.0 - load_kw / 15.0) * 0.1

        return reward

    def _get_obs(self) -> np.ndarray:
        obs_dict = {
            "o2_mbar": self.atmosphere.o2_mbar,
            "co2_mbar": self.atmosphere.co2_mbar,
            "n2_mbar": self.atmosphere.n2_mbar,
            "temp_c": self.thermal.temp_k - 273.15,
            "humidity": self.atmosphere.humidity,
            "battery_kwh": self.power.battery_kwh,
            "solar_w": self.power.solar_w,
            "load_w": self.state.load_w,
            "scrubber_wear": self.eclss.scrubber_wear,
            "oga_wear": self.eclss.oga_wear,
            "sabatier_wear": self.eclss.sabatier_wear,
            "isru_wear": self.isru.isru_wear,
            "water_tank_kg": self.eclss.water_tank_kg,
            "o2_tank_kg": 0.0,
            "ch4_tank_kg": self.isru.ch4_tank_kg,
            "food_kg": self.state.food_kg,
        }
        return np.array([obs_dict[k] for k in OBS_KEYS], dtype=np.float32)

    def render(self):
        obs = {k: v for k, v in zip(OBS_KEYS, self._get_obs().tolist())}
        print(f"Sol {self.sol}.{self.step_in_sol:03d} | "
              f"O2: {obs['o2_mbar']:.0f} CO2: {obs['co2_mbar']:.1f} | "
              f"Temp: {obs['temp_c']:.1f}°C | "
              f"Batt: {obs['battery_kwh']:.0f} kWh | "
              f"CH4: {obs['ch4_tank_kg']:.1f} kg")
