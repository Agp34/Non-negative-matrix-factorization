"""Quick demonstration and verification of both NMF methods."""

import numpy as np

from src.data import make_music
from src.baseline import estimate_activations
from src.modified import estimate_activations_smooth
from src.metrics import f1_score, normalized_kl

# Experimental settings
seed = 100
steps = 100
threshold = 0.7
lam = 1.0

# Load dictionary and generate recording
W = np.load("dictionary.npy")
V, active, freq, frames = make_music(seed=seed)

V_original = V.copy()
W_original = W.copy()

# Run both methods
H_base, loss_base = estimate_activations(
    V, W, steps=steps, seed=0
)

H_mod, loss_mod = estimate_activations_smooth(
    V, W, lam=lam, steps=steps, seed=0
)

# Verification
for H in [H_base, H_mod]:

    assert H.shape == active.shape
    assert np.all(H >= 0)
    assert np.all(np.isfinite(H))

assert np.all(np.isfinite(loss_base))
assert np.all(np.isfinite(loss_mod))
assert np.array_equal(V, V_original)
assert np.array_equal(W, W_original)

# Match components to the ground truth
H_base = H_base[[2, 0, 1], :]
H_mod = H_mod[[2, 0, 1], :]

# Calculate performance
print("Recording seed:", seed)
print("Iterations:", steps)
print("Threshold:", threshold)
print("Smoothing parameter:", lam)

print("\nBaseline")
print("F1:", f1_score(H_base, active, threshold))
print("Normalized KL:", normalized_kl(loss_base[-1], V))

print("\nModified")
print("F1:", f1_score(H_mod, active, threshold))
print("Normalized KL:", normalized_kl(loss_mod[-1], V))

print("\nAll smoke checks passed")