"""
Compare baseline and modified NMF under different
test conditions and save the results.
"""

import numpy as np
import csv
from time import perf_counter

from src.data import make_music
from src.baseline import estimate_activations
from src.modified import estimate_activations_smooth
from src.metrics import f1_score, normalized_kl, onset_error

W = np.load("dictionary.npy")

threshold = 0.7
lam = 1.0
steps = 100

# Test conditions
conditions = {
    "Normal": {},
    "Short": {
        "duration_range": (0.15, 0.30)
    },
    "Very short": {
        "duration_range": (0.05, 0.10)
    },
    "Changed harmonics": {
        "harmonic_decay": 2.0
    },
    "Coinciding notes": {
        "coincide": True
    }
}

results = []

# Warm up both methods before measuring runtime
V, active, freq, frames = make_music(seed=99)

estimate_activations(V, W, steps=steps, seed=0)

estimate_activations_smooth(
    V, W, lam=lam, steps=steps, seed=0
)

for condition, settings in conditions.items():

    print("Testing:", condition)

    for seed in range(100, 120):

        V, active, freq, frames = make_music(
            seed=seed, **settings
        )

        times_base = []
        times_smooth = []

        # Repeat runtime measurements three times
        for repeat in range(3):

            start = perf_counter()

            H_base, losses_base = estimate_activations(
                V, W, steps=steps, seed=0
            )

            times_base.append(perf_counter() - start)

            start = perf_counter()

            H_smooth, losses_smooth = estimate_activations_smooth(
                V, W, lam=lam, steps=steps, seed=0
            )

            times_smooth.append(perf_counter() - start)

        # Match components to the correct notes
        H_base = H_base[[2, 0, 1], :]
        H_smooth = H_smooth[[2, 0, 1], :]

        # Calculate the required metrics
        results.append({
            "Condition": condition,
            "Seed": seed,

            "Baseline F1": f1_score(
                H_base, active, threshold
            ),
            "Modified F1": f1_score(
                H_smooth, active, threshold
            ),

            "Baseline KL": normalized_kl(
                losses_base[-1], V
            ),
            "Modified KL": normalized_kl(
                losses_smooth[-1], V
            ),

            "Baseline onset error": onset_error(
                H_base, active, frames, threshold
            ),
            "Modified onset error": onset_error(
                H_smooth, active, frames, threshold
            ),

            "Baseline runtime": np.median(times_base),
            "Modified runtime": np.median(times_smooth)
        })

    print("Completed:", condition)

# Save the results
with open("results.csv", "w", newline="") as file:

    writer = csv.DictWriter(
        file, fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

print("Total paired cases:", len(results))
print("Results saved to results.csv")