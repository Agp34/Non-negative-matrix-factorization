"""
Check that disabling temporal smoothing gives
the same results as the baseline.
"""

import numpy as np

from src.data import make_music
from src.baseline import estimate_activations
from src.modified import estimate_activations_smooth

W = np.load("dictionary.npy")

conditions = {
    "Normal": (0.35, 0.65),
    "Short": (0.15, 0.30),
    "Very short": (0.05, 0.10)
}

for condition, duration_range in conditions.items():

    for seed in range(100, 120):

        V, active, freq, frames = make_music(
            seed=seed, duration_range=duration_range
        )

        H_base, losses_base = estimate_activations(
            V, W, steps=100, seed=0
        )

        H_zero, losses_zero = estimate_activations_smooth(
            V, W, lam=0, steps=100, seed=0
        )

        assert np.allclose(H_base, H_zero)
        assert np.allclose(losses_base, losses_zero)

    print(condition + ": Ablation passed")

print("All 60 ablation cases passed")