"""
Select the activation threshold and smoothing strength
using validation recordings.
"""

import numpy as np

from src.data import make_music
from src.baseline import estimate_activations
from src.modified import estimate_activations_smooth
from src.metrics import f1_score

W = np.load("dictionary.npy")

# Validation parameters
thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
lambdas = [0.1, 1.0, 10.0]

baseline_scores = np.zeros(len(thresholds))
modified_scores = np.zeros((len(lambdas), len(thresholds)))

# Use recordings that were not used to learn W
for seed in range(20, 30):

    V, active, freq, frames = make_music(seed=seed)

    H_base, _ = estimate_activations(V, W, steps=100, seed=0)
    H_base = H_base[[2, 0, 1], :]

    for j, threshold in enumerate(thresholds):
        baseline_scores[j] += f1_score(H_base, active, threshold)

    for i, lam in enumerate(lambdas):

        H_smooth, _ = estimate_activations_smooth(
            V, W, lam=lam, steps=100, seed=0
        )

        H_smooth = H_smooth[[2, 0, 1], :]

        for j, threshold in enumerate(thresholds):
            modified_scores[i, j] += f1_score(
                H_smooth, active, threshold
            )

# Calculate average F1 scores
baseline_scores /= 10
modified_scores /= 10

# Select the best baseline threshold
j = np.argmax(baseline_scores)

print("Best baseline threshold:", thresholds[j])
print("Baseline validation F1:", baseline_scores[j])

# Select the best modified parameters
i, j = np.unravel_index(
    np.argmax(modified_scores), modified_scores.shape
)

print("Best lambda:", lambdas[i])
print("Best modified threshold:", thresholds[j])
print("Modified validation F1:", modified_scores[i, j])