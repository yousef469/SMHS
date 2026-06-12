import math
from config import (
    HABITAT_VOLUME_M3, CREW_SIZE,
    O2_TARGET_MBAR, N2_BUFFER_MBAR, TARGET_PRESSURE_MBAR,
    CREW_O2_KG_H, CREW_CO2_KG_H, CREW_H2O_KG_H,
    DT_HOURS,
)


def partial_pressure_to_mass(p_mbar, volume_m3, molar_mass_g_mol, temp_k=293.0):
    R = 8.314462618
    p_pa = p_mbar * 100.0
    moles = p_pa * volume_m3 / (R * temp_k)
    return moles * molar_mass_g_mol / 1000.0


def mass_to_partial_pressure(mass_kg, volume_m3, molar_mass_g_mol, temp_k=293.0):
    R = 8.314462618
    moles = mass_kg * 1000.0 / molar_mass_g_mol
    p_pa = moles * R * temp_k / volume_m3
    return p_pa / 100.0


class Atmosphere:
    MOLAR_MASS = {"O2": 32.0, "CO2": 44.01, "N2": 28.02, "Ar": 39.95}
    LEAK_RATE_H = 0.000005

    def __init__(self):
        self.o2_mbar = O2_TARGET_MBAR
        self.co2_mbar = 0.5
        self.n2_mbar = N2_BUFFER_MBAR
        self.ar_mbar = 2.0
        self.humidity = 0.3
        self.water_vapor_mbar = 0.5
        self.temp_k = 293.0
        self.n2_reserve_kg = 50.0
        self._update_mass_budget()

    def _update_mass_budget(self):
        self.o2_kg = partial_pressure_to_mass(self.o2_mbar, HABITAT_VOLUME_M3, self.MOLAR_MASS["O2"], self.temp_k)
        self.co2_kg = partial_pressure_to_mass(self.co2_mbar, HABITAT_VOLUME_M3, self.MOLAR_MASS["CO2"], self.temp_k)
        self.n2_kg = partial_pressure_to_mass(self.n2_mbar, HABITAT_VOLUME_M3, self.MOLAR_MASS["N2"], self.temp_k)
        self.ar_kg = partial_pressure_to_mass(self.ar_mbar, HABITAT_VOLUME_M3, self.MOLAR_MASS["Ar"], self.temp_k)

    def _apply_mass_to_pressures(self):
        self.o2_mbar = mass_to_partial_pressure(self.o2_kg, HABITAT_VOLUME_M3, self.MOLAR_MASS["O2"], self.temp_k)
        self.co2_mbar = mass_to_partial_pressure(self.co2_kg, HABITAT_VOLUME_M3, self.MOLAR_MASS["CO2"], self.temp_k)
        self.n2_mbar = mass_to_partial_pressure(self.n2_kg, HABITAT_VOLUME_M3, self.MOLAR_MASS["N2"], self.temp_k)
        self.ar_mbar = mass_to_partial_pressure(self.ar_kg, HABITAT_VOLUME_M3, self.MOLAR_MASS["Ar"], self.temp_k)

    @property
    def total_pressure_mbar(self):
        return self.o2_mbar + self.co2_mbar + self.n2_mbar + self.ar_mbar + self.water_vapor_mbar

    def step(self, oga_produced_o2_kg, scrubber_removed_co2_kg,
             sabatier_consumed_co2_kg, greenhouse_consumed_co2_kg, temp_k,
             leak_multiplier=1.0):
        self.temp_k = temp_k
        o2_consumed = CREW_O2_KG_H * DT_HOURS * CREW_SIZE
        co2_produced = CREW_CO2_KG_H * DT_HOURS * CREW_SIZE

        self.o2_kg += oga_produced_o2_kg - o2_consumed
        self.co2_kg += co2_produced - scrubber_removed_co2_kg - sabatier_consumed_co2_kg - greenhouse_consumed_co2_kg

        total_mass = self.o2_kg + self.co2_kg + self.n2_kg + self.ar_kg
        leak_kg = total_mass * self.LEAK_RATE_H * DT_HOURS * leak_multiplier
        if total_mass > 1e-6:
            frac_o2 = self.o2_kg / total_mass
            frac_co2 = self.co2_kg / total_mass
            frac_n2 = self.n2_kg / total_mass
            self.o2_kg -= leak_kg * frac_o2
            self.co2_kg -= leak_kg * frac_co2
            self.n2_kg -= leak_kg * frac_n2

        # N2 repressurization if total pressure drops too low
        if self.total_pressure_mbar < TARGET_PRESSURE_MBAR * 0.95 and self.n2_reserve_kg > 0:
            inject_n2 = min(
                self.n2_reserve_kg,
                partial_pressure_to_mass(
                    TARGET_PRESSURE_MBAR * 0.95 - self.total_pressure_mbar,
                    HABITAT_VOLUME_M3, self.MOLAR_MASS["N2"], self.temp_k
                )
            )
            self.n2_kg += inject_n2
            self.n2_reserve_kg -= inject_n2

        for attr in ["o2_kg", "co2_kg", "n2_kg", "ar_kg", "n2_reserve_kg"]:
            setattr(self, attr, max(getattr(self, attr), 0.0))

        self._apply_mass_to_pressures()

        h2o_produced = CREW_H2O_KG_H * DT_HOURS * CREW_SIZE
        h2o_mbar_change = mass_to_partial_pressure(h2o_produced, HABITAT_VOLUME_M3, 18.015, self.temp_k)
        self.water_vapor_mbar = max(0.1, min(20.0, self.water_vapor_mbar + h2o_mbar_change))
        svp = max(0.1, self._saturation_vapor_pressure())
        self.humidity = max(0.0, min(1.0, self.water_vapor_mbar / svp))

    def _saturation_vapor_pressure(self):
        t_c = self.temp_k - 273.15
        return 6.1094 * math.exp(17.625 * t_c / (t_c + 243.04))

    def check_safety(self):
        issues = []
        if self.o2_mbar < 60:
            issues.append(f"O2 critical: {self.o2_mbar:.1f} mbar")
        if self.co2_mbar > 15:
            issues.append(f"CO2 critical: {self.co2_mbar:.1f} mbar")
        if self.temp_k < 278.15 or self.temp_k > 308.15:
            issues.append(f"Temp out of range: {self.temp_k - 273.15:.1f}°C")
        return issues
