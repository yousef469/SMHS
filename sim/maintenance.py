import random
import numpy as np
from config import (
    WEAR_SIGMOID_MID, WEAR_SIGMOID_STEEPNESS, FAILURE_THRESHOLD,
    DT_HOURS,
)


def sigmoid_wear(wear):
    """Normalized failure probability as function of wear."""
    x = (wear - WEAR_SIGMOID_MID) * WEAR_SIGMOID_STEEPNESS
    return 1.0 / (1.0 + np.exp(-x))


class Maintenance:
    def __init__(self):
        self.equipment = {
            "oga": {"wear": 0.0, "failed": False},
            "sabatier": {"wear": 0.0, "failed": False},
            "scrubber": {"wear": 0.0, "failed": False},
            "isru": {"wear": 0.0, "failed": False},
            "filter": {"wear": 0.0, "failed": False},
        }

    def step(self, usage_profile):
        """usage_profile: dict of eq_name -> hours_used_this_step normalized."""
        failures = []

        for name, info in self.equipment.items():
            if info["failed"]:
                continue
            usage = usage_profile.get(name, 0.0)
            fail_prob = sigmoid_wear(info["wear"]) * DT_HOURS * 0.1
            if random.random() < fail_prob:
                info["failed"] = True
                failures.append(name)

        return failures

    def repair(self, name):
        if name in self.equipment:
            self.equipment[name]["wear"] = 0.0
            self.equipment[name]["failed"] = False
            return True
        return False

    def get_obs(self):
        return {
            f"{name}_wear": info["wear"]
            for name, info in self.equipment.items()
        }

    def get_failed(self):
        return [name for name, info in self.equipment.items() if info["failed"]]
