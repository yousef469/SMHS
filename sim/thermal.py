import math
from config import (
    HABITAT_SURFACE_AREA_M2, HABITAT_R_VALUE, HABITAT_EMISSIVITY,
    CREW_SIZE, CREW_METABOLIC_W, HEATER_POWER_KW,
    MARS_TEMP_DAY_K, MARS_TEMP_NIGHT_K,
    DT_HOURS,
)
from sim.atmosphere import Atmosphere


STEFAN_BOLTZMANN = 5.670e-8  # W/m²·K⁴

class Thermal:
    def __init__(self):
        self.temp_k = 293.0
        self.thermal_mass_j_k = 40000000  # J/K (habitat structure + air)

    def step(self, heater_power_frac, solar_hour_angle, atmosphere: Atmosphere):
        external_temp_k = self._external_temp(solar_hour_angle)

        # Conductive heat loss through walls
        dT = self.temp_k - external_temp_k
        conductive_loss_w = HABITAT_SURFACE_AREA_M2 / HABITAT_R_VALUE * dT

        # Radiative heat loss (low-e coating)
        radiative_loss_w = HABITAT_SURFACE_AREA_M2 * HABITAT_EMISSIVITY * STEFAN_BOLTZMANN * (
            self.temp_k ** 4 - external_temp_k ** 4
        )

        # Metabolic heat gain
        metabolic_w = CREW_SIZE * CREW_METABOLIC_W

        # Heater input
        heater_w = HEATER_POWER_KW * 1000.0 * heater_power_frac

        # Power from equipment (approximate as waste heat)
        equipment_w = 200.0  # computers, pumps, etc.

        net_power_w = metabolic_w + heater_w + equipment_w - conductive_loss_w - radiative_loss_w
        energy_j = net_power_w * DT_HOURS * 3600.0
        delta_t = energy_j / self.thermal_mass_j_k

        self.temp_k += delta_t
        self.temp_k = max(270.0, min(310.0, self.temp_k))

        heater_energy_kwh = heater_w / 1000.0 * DT_HOURS
        return {
            "heater_energy_consumed_kwh": heater_energy_kwh,
            "conductive_loss_w": conductive_loss_w,
            "radiative_loss_w": radiative_loss_w,
            "external_temp_k": external_temp_k,
            "temp_c": self.temp_k - 273.15,
        }

    def _external_temp(self, solar_hour_angle):
        """Simple diurnal temperature model."""
        norm_angle = (solar_hour_angle + math.pi) / (2 * math.pi)
        temp = MARS_TEMP_NIGHT_K + (MARS_TEMP_DAY_K - MARS_TEMP_NIGHT_K) * (
            0.5 + 0.5 * math.sin(solar_hour_angle - math.pi / 2)
        )
        return max(MARS_TEMP_NIGHT_K, min(MARS_TEMP_DAY_K, temp))

    def get_obs(self):
        return {"temp_c": self.temp_k - 273.15}
