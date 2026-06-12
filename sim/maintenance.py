import numpy as np
import random
from config import DT_HOURS


class Maintenance:
    def __init__(self):
        self.equipment = {
            name: {"wear": 0.0, "failed": False}
            for name in ["oga", "sabatier", "scrubber", "isru", "filter", "greenhouse"]
        }
        self.WEAR_RATE = 1e-5  # per hour at full usage (ISS-level: MTBF ~3-5 years)

    def step(self, usage_profile):
        failures = []
        for name, info in self.equipment.items():
            if info["failed"]:
                continue
            usage = usage_profile.get(name, 0.0)
            info["wear"] = min(1.0, info["wear"] + self.WEAR_RATE * usage * DT_HOURS)
            risk = 1.0 / (1.0 + np.exp(-(info["wear"] - 0.7) * 10.0))
            fail_prob = risk * 0.05 * DT_HOURS
            if random.random() < fail_prob:
                info["failed"] = True
                failures.append(name)
        return failures

    def repair(self, name):
        if name not in self.equipment:
            return False
        info = self.equipment[name]
        info["wear"] = max(0.0, info["wear"] - 0.3)
        if info["wear"] < 0.15:
            info["failed"] = False
        return True

    def get_failed(self):
        return [n for n, v in self.equipment.items() if v["failed"]]

    def get_obs(self):
        return {f"{n}_wear": v["wear"] for n, v in self.equipment.items()}
