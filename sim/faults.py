import random


FAULT_TYPES = [
    "oga_degraded",          # 50% O₂ output
    "sabatier_degraded",     # 50% water output
    "scrubber_stuck",        # sticks at current rate
    "heater_stuck",          # sticks at 50% power
    "isru_degraded",         # 50% water output
    "greenhouse_degraded",   # 50% food output
    "solar_string_fail",     # 30% less solar
    "battery_cell_fail",     # 30% less capacity
    "atmosphere_leak",       # 5× leak rate
    "water_contamination",   # 50% recovery rate
    "filter_clogged",        # scrubber rate capped at 30%
]

# How long each fault lasts (in steps) when triggered
FAULT_DURATION_STEPS = {
    "oga_degraded": (200, 800),
    "sabatier_degraded": (200, 800),
    "scrubber_stuck": (100, 400),
    "heater_stuck": (100, 400),
    "isru_degraded": (200, 800),
    "greenhouse_degraded": (200, 800),
    "solar_string_fail": (500, 2000),
    "battery_cell_fail": (500, 2000),
    "atmosphere_leak": (100, 500),
    "water_contamination": (300, 1200),
    "filter_clogged": (200, 600),
}

# Probability per step of triggering each fault
FAULT_TRIGGER_RATE = 0.0003  # ~1 fault per 11 sols per system


class FaultInjector:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.active = {}

    def step(self):
        new_faults = {}
        for fault in FAULT_TYPES:
            if fault in self.active:
                self.active[fault] -= 1
                if self.active[fault] > 0:
                    new_faults[fault] = self.active[fault]
            elif self.rng.random() < FAULT_TRIGGER_RATE:
                duration = self.rng.randint(*FAULT_DURATION_STEPS[fault])
                new_faults[fault] = duration

        self.active = new_faults
        return self.active

    def is_active(self, fault_name):
        return fault_name in self.active

    def get_active_faults(self):
        return list(self.active.keys())

    def get_fault_vector(self):
        return [1.0 if f in self.active else 0.0 for f in FAULT_TYPES]

    def reset(self):
        self.active = {}
