"""Monte Carlo stress test: deterministic controller + faults, N runs."""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from sim.environment import HabitatEnv
from config import MAX_EPISODE_SOLS


def run_trial(seed, mode="deterministic", max_steps=105120):
    env = HabitatEnv(seed=seed, mode=mode)
    env.reset()
    death_sol = MAX_EPISODE_SOLS
    death_cause = "survived"

    for step in range(max_steps):
        _, _, done, info = env.step(None)
        if done:
            death_sol = env.sol
            # Determine cause
            o2 = env.state.o2_mbar
            co2 = env.state.co2_mbar
            temp = env.state.temp_c
            food = env.state.food_kg
            water = env.state.water_tank_kg
            batt = env.power.battery_kwh

            if o2 < 60:
                death_cause = "o2"
            elif co2 > 15:
                death_cause = "co2"
            elif temp < -10 or temp > 45:
                death_cause = "temp"
            elif food <= 1e-6:
                death_cause = "food"
            elif water <= 0:
                death_cause = "water"
            elif batt <= 0:
                death_cause = "power"
            else:
                death_cause = "unknown"
            break

    return death_sol, death_cause


def run_stress_test(num_trials=200):
    results = []
    causes = {}

    for i in range(num_trials):
        seed = i * 7 + 42
        sol, cause = run_trial(seed)
        results.append(sol)
        causes[cause] = causes.get(cause, 0) + 1

    results = np.array(results)
    survived = np.sum(results >= MAX_EPISODE_SOLS)

    print(f"\n=== Stress Test: {num_trials} trials ===")
    print(f"Deterministic controller + fault injection")
    print(f"Max sols: {MAX_EPISODE_SOLS}")
    print(f"")
    print(f"Survived {MAX_EPISODE_SOLS}+ sols: {survived}/{num_trials} ({100*survived/num_trials:.1f}%)")
    print(f"Mean death sol: {results[results < MAX_EPISODE_SOLS].mean():.0f}" if np.any(results < MAX_EPISODE_SOLS) else "Mean death sol: N/A")
    print(f"Median survival: {np.median(results):.0f}")
    print(f"Min survival: {results.min()}")
    print(f"Q1: {np.percentile(results, 25):.0f}, Q3: {np.percentile(results, 75):.0f}")
    print(f"")
    print("Death causes:")
    for cause in sorted(causes, key=lambda c: causes[c], reverse=True):
        pct = 100 * causes[cause] / num_trials
        print(f"  {cause}: {causes[cause]} ({pct:.1f}%)")
    print(f"")

    # Histogram bins
    bins = [0, 30, 90, 180, 270, 365, MAX_EPISODE_SOLS+1]
    labels = ["0-30", "30-90", "90-180", "180-270", "270-365", "365+"]
    hist, _ = np.histogram(results, bins=bins)
    print("Survival distribution:")
    for label, count in zip(labels, hist):
        bar = "#" * count
        print(f"  {label:>8}: {count:>4} {bar}")

    return results, causes


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    run_stress_test(n)
