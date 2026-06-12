import math
import numpy as np
from dataclasses import dataclass
from typing import Optional

from config import (
    CREW_SIZE, DT_HOURS, STEPS_PER_SOL, MAX_EPISODE_SOLS, NUM_ENVS,
    O2_MIN_MBAR, O2_TARGET_MBAR, O2_MAX_MBAR,
    CO2_MAX_MBAR, TARGET_PRESSURE_MBAR,
    OBS_KEYS, OBS_DIM, OBS_DIM_FULL, ACTION_KEYS, ACTION_DIM,
    REWARD_O2_OK, REWARD_CO2_OK, REWARD_TEMP_OK, REWARD_STABLE,
    REWARD_O2_PENALTY, REWARD_CO2_PENALTY, REWARD_TEMP_PENALTY,
    REWARD_EQUIPMENT_FAILURE, REWARD_DEATH, REWARD_ISRU_BONUS,
    REWARD_REPAIR, REWARD_FOOD_RESERVE, REWARD_WATER_RESERVE,
    REWARD_BATTERY_PER_KWH, REWARD_SOL_SURVIVED, REWARD_SOL_MILESTONES,
    BASE_POWER_KW, WATER_TANK_KG,
    WATER_RECOVERY_RATE, CREW_WATER_KG_H, WATER_RECYCLE_POWER_KW,
    BATTERY_CRITICAL_KWH, BATTERY_EMERGENCY_KWH, BATTERY_DEAD_KWH, BATTERY_CAPACITY_KWH,
    O2_CRITICAL_MBAR, CO2_EMERGENCY_MBAR,
)
from sim.atmosphere import Atmosphere
from sim.eclss import ECLSS
from sim.thermal import Thermal
from sim.power import Power
from sim.isru import ISRU
from sim.greenhouse import Greenhouse
from sim.maintenance import Maintenance
from sim.faults import FaultInjector


@dataclass
class HabitatState:
    sol: int = 0
    step_in_sol: int = 0
    o2_mbar: float = O2_TARGET_MBAR
    co2_mbar: float = 0.5
    n2_mbar: float = TARGET_PRESSURE_MBAR * 0.78
    temp_c: float = 20.0
    humidity: float = 0.3
    total_pressure_mbar: float = TARGET_PRESSURE_MBAR
    battery_kwh: float = 50.0
    solar_w: float = 0.0
    load_w: float = 0.0
    water_tank_kg: float = 500.0  # default overridden in reset
    food_kg: float = 500.0
    ch4_tank_kg: float = 0.0
    n2_reserve_kg: float = 50.0
    oga_wear: float = 0.0
    sabatier_wear: float = 0.0
    scrubber_wear: float = 0.0
    isru_wear: float = 0.0
    greenhouse_wear: float = 0.0
    filter_wear: float = 0.0
    deaths: int = 0
    total_power_consumed_kwh: float = 0.0
    total_ch4_produced_kg: float = 0.0
    total_food_produced_kg: float = 0.0


class HabitatEnv:
    def __init__(self, seed: Optional[int] = None, mode: str = "rl"):
        self.rng = np.random.default_rng(seed)
        self._milestones_awarded = set()
        self.mode = mode
        self.faults = FaultInjector(seed=(seed or 0) + 999)
        if mode == "deterministic" or mode == "hybrid":
            from agent.controller import DeterministicController
            self.controller = DeterministicController()
        self.reset()

    def reset(self):
        self.atmosphere = Atmosphere()
        self.eclss = ECLSS()
        self.thermal = Thermal()
        self.power = Power()
        self.isru = ISRU()
        self.greenhouse = Greenhouse()
        self.maintenance = Maintenance()
        self.faults = FaultInjector()
        self.sol = 0
        self.step_in_sol = 0
        self._done = False
        self._history = []
        self._milestones_awarded = set()
        self.state = HabitatState()
        self.state.water_tank_kg = WATER_TANK_KG
        return self._get_obs()

    def _safety_supervisor(self, action: dict) -> dict:
        batt = self.power.battery_kwh
        o2 = self.atmosphere.o2_mbar
        co2 = self.atmosphere.co2_mbar

        clamped = dict(action)

        # Power arbitration: shed non-critical loads
        if batt < BATTERY_DEAD_KWH:
            clamped["oga_on"] = 0.0
            clamped["sabatier_on"] = 0.0
            clamped["scrubber_rate"] = 0.0
            clamped["heater_power"] = min(clamped["heater_power"], 0.2)
            clamped["isru_on"] = 0.0
        elif batt < BATTERY_EMERGENCY_KWH:
            clamped["oga_on"] = min(clamped["oga_on"], 0.5)
            clamped["isru_on"] = 0.0
            clamped["heater_power"] = min(clamped["heater_power"], 0.3)
        elif batt < BATTERY_CRITICAL_KWH:
            clamped["isru_on"] = 0.0
            clamped["heater_power"] = min(clamped["heater_power"], 0.5)

        # Life-critical overrides (applied last, never reversed)
        if o2 < O2_CRITICAL_MBAR:
            clamped["oga_on"] = 1.0
        if co2 > CO2_EMERGENCY_MBAR:
            clamped["sabatier_on"] = 1.0
            clamped["scrubber_rate"] = max(clamped["scrubber_rate"], 0.8)

        return clamped

    def step(self, action: np.ndarray):
        if self._done:
            return self._get_obs(), 0.0, True, {}

        if self.mode == "deterministic":
            obs_dict = {k: v for k, v in zip(OBS_KEYS, self._get_obs().tolist())}
            action = np.array(self.controller.get_action(obs_dict, self.power, self.atmosphere, self.thermal), dtype=np.float32)
        elif self.mode == "hybrid":
            obs_dict = {k: v for k, v in zip(OBS_KEYS, self._get_obs().tolist())}
            base = np.array(self.controller.get_action(obs_dict, self.power, self.atmosphere, self.thermal), dtype=np.float32)
            delta = (action - 0.5) * 0.3
            action = np.clip(base + delta, 0.0, 1.0)

        action = np.clip(action, 0.0, 1.0)
        raw_action_dict = {key: action[i] for i, key in enumerate(ACTION_KEYS)}

        # Apply safety supervisor
        action_dict = self._safety_supervisor(raw_action_dict)

        oga_on = action_dict["oga_on"] > 0.5
        sabatier_on = action_dict["sabatier_on"] > 0.5
        scrubber_rate = action_dict["scrubber_rate"]
        heater_power_frac = action_dict["heater_power"]
        isru_on = action_dict["isru_on"] > 0.5
        do_repair = action_dict["repair"] > 0.5

        did_repair = False
        if do_repair:
            failed = self.maintenance.get_failed()
            if failed:
                self.maintenance.repair(failed[0])
                did_repair = True

        hour_angle = 2 * math.pi * self.step_in_sol / STEPS_PER_SOL

        # Random storm events
        if not self.power.storm_active and self.rng.random() < 0.0005:
            self.power.trigger_storm()

        # Equipment failures (wear model, distinct from faults)
        failures = self.maintenance.step({
            "oga": 1.0 if oga_on else 0.0,
            "sabatier": 1.0 if sabatier_on else 0.0,
            "scrubber": scrubber_rate,
            "isru": 1.0 if isru_on else 0.0,
            "filter": 0.2,
            "greenhouse": 1.0,
        })
        oga_on = oga_on and not self.maintenance.equipment["oga"]["failed"]
        sabatier_on = sabatier_on and not self.maintenance.equipment["sabatier"]["failed"]
        scrubber_rate = scrubber_rate * (0.0 if self.maintenance.equipment["scrubber"]["failed"] else 1.0)
        isru_on = isru_on and not self.maintenance.equipment["isru"]["failed"]
        greenhouse_active = not self.maintenance.equipment.get("greenhouse", {}).get("failed", False)

        # Fault injection step
        active_faults = self.faults.step()

        # Pre-subsystem fault effects (modify action params)
        if "heater_stuck" in active_faults:
            heater_power_frac = 0.5
        if "scrubber_stuck" in active_faults:
            scrubber_rate = 0.5  # fixed mid-rate
        if "filter_clogged" in active_faults:
            scrubber_rate = min(scrubber_rate, 0.3)

        # Step subsystems (no power yet — just compute demands)
        eclss_result = self.eclss.step(oga_on, sabatier_on, scrubber_rate, self.atmosphere, self.power)
        thermal_result = self.thermal.step(heater_power_frac, hour_angle, self.atmosphere)
        isru_result = self.isru.step(isru_on, self.power.battery_kwh)

        # Post-subsystem fault effects (degrade outputs)
        if "oga_degraded" in active_faults:
            eclss_result["o2_produced_kg"] *= 0.5
        if "sabatier_degraded" in active_faults:
            eclss_result["h2o_produced_sabatier_kg"] *= 0.5
        if "isru_degraded" in active_faults:
            isru_result["h2o_produced_isru_kg"] *= 0.5

        # Greenhouse dimming: proactive based on dust + battery
        batt_frac = self.power.battery_kwh / max(BATTERY_CAPACITY_KWH, 1)
        dust = getattr(self.power, 'seasonal_dust', 1.0)
        gh_power_frac = min(1.0, dust * 1.5 + batt_frac * 0.5)

        gh_result = self.greenhouse.step(self.atmosphere, self.eclss.water_tank_kg, self.step_in_sol, gh_power_frac)
        gh_result["food_produced_kg"] *= (1.0 if not greenhouse_active else 1.0)
        if "greenhouse_degraded" in active_faults:
            gh_result["food_produced_kg"] *= 0.5
            gh_result["o2_produced_gh_kg"] *= 0.5

        # Shed greenhouse on critically low battery (single block, no duplicates)
        if batt_frac < 0.15 and gh_result["power_demand_kw"] > 0:
            gh_result = {k: 0.0 for k in gh_result}
        elif batt_frac < 0.3 and gh_result["power_demand_kw"] > 0 and self.power.solar_w < 100:
            gh_result = {k: 0.0 for k in gh_result}

        # Solar/battery faults: scale after power step
        solar_fault_active = "solar_string_fail" in active_faults
        battery_fault_active = "battery_cell_fail" in active_faults

        # Compute total load, then power step
        total_load_kw = (
            BASE_POWER_KW
            + eclss_result["power_demand_kw"]
            + thermal_result["heater_energy_consumed_kwh"] / DT_HOURS
            + isru_result["power_demand_kw"]
            + gh_result["power_demand_kw"]
            + WATER_RECYCLE_POWER_KW
        )
        power_result = self.power.step(hour_angle, total_load_kw, self.sol, solar_fault=solar_fault_active, battery_fault=battery_fault_active)

        # Update atmosphere
        leak_mult = 5.0 if "atmosphere_leak" in active_faults else 1.0
        self.atmosphere.step(
            eclss_result["o2_produced_kg"] + gh_result["o2_produced_gh_kg"],
            eclss_result["co2_removed_scrubber_kg"],
            eclss_result["co2_consumed_sabatier_kg"],
            gh_result["co2_consumed_gh_kg"],
            self.thermal.temp_k,
            leak_multiplier=leak_mult,
        )

        # Water management
        water_recovery = WATER_RECOVERY_RATE * (0.5 if "water_contamination" in active_faults else 1.0)
        water_consumed = eclss_result["water_used_oga_kg"] + gh_result["h2o_consumed_gh_kg"]
        water_crew = CREW_WATER_KG_H * DT_HOURS * CREW_SIZE
        water_consumed += water_crew
        water_recovered = water_consumed * water_recovery

        self.eclss.water_tank_kg += isru_result["h2o_produced_isru_kg"]
        self.eclss.water_tank_kg += eclss_result["h2o_produced_sabatier_kg"]
        self.eclss.water_tank_kg += water_recovered
        self.eclss.water_tank_kg -= water_consumed
        self.eclss.water_tank_kg = max(0.0, self.eclss.water_tank_kg)

        # Food
        food_consumed = 0.05 * DT_HOURS * CREW_SIZE
        self.greenhouse.food_storage_kg -= food_consumed
        self.greenhouse.food_storage_kg = max(0.0, self.greenhouse.food_storage_kg)

        # Update state
        maint_obs = self.maintenance.get_obs()
        self.state.sol = self.sol
        self.state.step_in_sol = self.step_in_sol
        self.state.o2_mbar = self.atmosphere.o2_mbar
        self.state.co2_mbar = self.atmosphere.co2_mbar
        self.state.n2_mbar = self.atmosphere.n2_mbar
        self.state.temp_c = self.thermal.temp_k - 273.15
        self.state.humidity = self.atmosphere.humidity
        self.state.total_pressure_mbar = self.atmosphere.total_pressure_mbar
        self.state.battery_kwh = self.power.battery_kwh
        self.state.solar_w = self.power.solar_w
        self.state.load_w = total_load_kw * 1000.0
        self.state.water_tank_kg = self.eclss.water_tank_kg
        self.state.food_kg = self.greenhouse.food_storage_kg
        self.state.ch4_tank_kg = self.isru.ch4_tank_kg
        self.state.n2_reserve_kg = self.atmosphere.n2_reserve_kg
        self.state.oga_wear = maint_obs["oga_wear"]
        self.state.sabatier_wear = maint_obs["sabatier_wear"]
        self.state.scrubber_wear = maint_obs["scrubber_wear"]
        self.state.isru_wear = maint_obs["isru_wear"]
        self.state.greenhouse_wear = maint_obs["greenhouse_wear"]
        self.state.filter_wear = maint_obs["filter_wear"]
        self.state.total_power_consumed_kwh += total_load_kw * DT_HOURS
        self.state.total_ch4_produced_kg += isru_result["ch4_produced_isru_kg"]
        self.state.total_food_produced_kg += gh_result["food_produced_kg"]

        # Advance time
        self.step_in_sol += 1
        if self.step_in_sol >= STEPS_PER_SOL:
            self.step_in_sol = 0
            self.sol += 1

        # Death conditions
        deaths = 0
        if self.state.o2_mbar < O2_MIN_MBAR:
            deaths = CREW_SIZE
        elif self.state.co2_mbar > CO2_MAX_MBAR:
            deaths = CREW_SIZE
        elif self.state.temp_c < -10 or self.state.temp_c > 45:
            deaths = 1
        elif self.state.food_kg <= 1e-6 and self.sol > 3:
            deaths = CREW_SIZE
        elif self.state.water_tank_kg <= 0 and self.sol > 3:
            deaths = CREW_SIZE
        elif self.power.battery_kwh <= 0 and self.power.solar_w < 10:
            if self.rng.random() < 0.01:
                deaths = 1
        self.state.deaths += deaths

        # Reward
        reward = self._compute_reward(
            gh_result["food_produced_kg"], isru_result["ch4_produced_isru_kg"],
            failures, deaths, total_load_kw, did_repair,
        )

        done = deaths > 0 or self.sol >= MAX_EPISODE_SOLS or self.state.food_kg <= 1e-6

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

    def _compute_reward(self, food_produced, ch4_produced, failures, deaths, load_kw, did_repair):
        reward = 0.0

        o2_ok = self.atmosphere.o2_mbar >= O2_MIN_MBAR and self.atmosphere.o2_mbar <= O2_MAX_MBAR
        co2_ok = self.atmosphere.co2_mbar <= CO2_MAX_MBAR
        temp_ok = 278.15 <= self.thermal.temp_k <= 308.15

        reward += REWARD_O2_OK if o2_ok else REWARD_O2_PENALTY
        reward += REWARD_CO2_OK if co2_ok else REWARD_CO2_PENALTY
        reward += REWARD_TEMP_OK if temp_ok else REWARD_TEMP_PENALTY

        if o2_ok and co2_ok and temp_ok:
            reward += REWARD_STABLE

        for _ in failures:
            reward += REWARD_EQUIPMENT_FAILURE

        if deaths > 0:
            reward += REWARD_DEATH * deaths / CREW_SIZE

        reward += food_produced * 2.0
        reward += ch4_produced * REWARD_ISRU_BONUS

        if did_repair:
            reward += REWARD_REPAIR

        reward += REWARD_FOOD_RESERVE * (self.greenhouse.food_storage_kg / 100.0)
        reward += REWARD_WATER_RESERVE * (self.eclss.water_tank_kg / 100.0)
        reward += REWARD_BATTERY_PER_KWH * self.power.battery_kwh

        if o2_ok and co2_ok and temp_ok:
            reward += max(0, 1.0 - load_kw / 20.0) * 0.1

        # Sol survival milestone reward
        if self.step_in_sol == 0 and self.sol > 0:
            reward += REWARD_SOL_SURVIVED
            for milestone_sol, milestone_reward in REWARD_SOL_MILESTONES.items():
                if self.sol == milestone_sol and milestone_sol not in self._milestones_awarded:
                    reward += milestone_reward
                    self._milestones_awarded.add(milestone_sol)

        # Penalty for drifting below target total pressure
        total_p = self.atmosphere.total_pressure_mbar
        if total_p < TARGET_PRESSURE_MBAR * 0.9:
            reward -= 0.1

        return reward

    def _get_obs(self) -> np.ndarray:
        maint_obs = self.maintenance.get_obs()
        step_norm = self.step_in_sol / max(STEPS_PER_SOL - 1, 1)
        obs_dict = {
            "o2_mbar": self.atmosphere.o2_mbar,
            "co2_mbar": self.atmosphere.co2_mbar,
            "n2_mbar": self.atmosphere.n2_mbar,
            "temp_c": self.thermal.temp_k - 273.15,
            "humidity": self.atmosphere.humidity,
            "total_pressure_mbar": self.atmosphere.total_pressure_mbar,
            "battery_kwh": self.power.battery_kwh,
            "solar_w": self.power.solar_w,
            "wind_w": self.power.wind_w,
            "load_w": self.state.load_w,
            "seasonal_dust": self.power.seasonal_dust,
            "oga_wear": maint_obs["oga_wear"],
            "sabatier_wear": maint_obs["sabatier_wear"],
            "scrubber_wear": maint_obs["scrubber_wear"],
            "isru_wear": maint_obs["isru_wear"],
            "greenhouse_wear": maint_obs["greenhouse_wear"],
            "filter_wear": maint_obs["filter_wear"],
            "water_tank_kg": self.eclss.water_tank_kg,
            "food_kg": self.greenhouse.food_storage_kg,
            "step_in_sol": step_norm,
            "n2_reserve_kg": self.atmosphere.n2_reserve_kg,
        }
        base = np.array([obs_dict[k] for k in OBS_KEYS], dtype=np.float32)
        fault_vec = np.array(self.faults.get_fault_vector(), dtype=np.float32)
        return np.concatenate([base, fault_vec])

    def render(self):
        obs = {k: v for k, v in zip(OBS_KEYS, self._get_obs().tolist())}
        dust = self.power.combined_dust if hasattr(self.power, 'combined_dust') else self.power.dust_factor
        storm = " STORM" if getattr(self.power, 'regional_storm_active', False) or getattr(self.power, 'storm_active', False) else ""
        faults = self.faults.get_active_faults()
        fault_str = f" FAULTS:{','.join(f[:3] for f in faults)}" if faults else ""
        print(f"Sol {self.sol}.{self.step_in_sol:03d}{storm}{fault_str} | "
              f"O₂: {obs['o2_mbar']:.0f} CO₂: {obs['co2_mbar']:.1f} | "
              f"T: {obs['temp_c']:.1f}°C | "
              f"P: {obs['total_pressure_mbar']:.0f} | "
              f"Batt: {obs['battery_kwh']:.0f} | "
              f"Sol: {obs['solar_w']:.0f}W Wind: {obs['wind_w']:.0f}W | "
              f"Dust: {dust:.2f} | "
              f"Food: {obs['food_kg']:.0f}kg")
