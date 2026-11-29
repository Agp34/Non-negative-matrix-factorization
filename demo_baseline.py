"""
Run the baseline NMF algorithm on synthetic music,
check the results and plot the learned components,
activations and reconstruction loss.
"""

import numpy as np
import matplotlib.pyplot as plt

from src.data import make_music
from src.baseline import nmf_baseline

# Generate synthetic music
V, active, freq, frames = make_music(seed=0)

# Keep a copy to check that V is not modified
V_original = V.copy()

# Run baseline NMF
W, H, losses = nmf_baseline(V, K=3, steps=500, seed=1)

# Reconstruct the spectrogram
Z = W @ H

# Print results
print("V shape:", V.shape)
print("W shape:", W.shape)
print("H shape:", H.shape)
print("Z shape:", Z.shape)

print(f"Initial KL loss: {losses[0]:.4f}")
print(f"Final KL loss: {losses[-1]:.4f}")

# Verify matrix dimensions
assert W.shape == (257, 3)
assert H.shape == (3, 372)
assert Z.shape == V.shape

# Verify non-negativity
assert np.all(W >= 0)
assert np.all(H >= 0)

# Check for invalid numerical values
assert np.all(np.isfinite(W))
assert np.all(np.isfinite(H))
assert np.all(np.isfinite(losses))

# Check that the input was not modified
assert np.array_equal(V, V_original)

# Check normalization of W
assert np.allclose(W.sum(axis=0), 1)

# Check that the KL loss does not increase
assert np.all(np.diff(losses) <= 1e-8)

print("All baseline checks passed.")

# Plot KL divergence against iteration number
plt.figure(figsize=(8, 5))
plt.semilogy(np.arange(len(losses)), losses)
plt.xlabel("Iteration")
plt.ylabel("KL divergence")
plt.title("Baseline NMF Convergence")
plt.grid(True)
plt.tight_layout()

# Use the same colour scale for both spectrograms
vmax = max(V.max(), Z.max())

# Original spectrogram
plt.figure(figsize=(10, 5))
plt.pcolormesh(frames, freq, V, shading="auto",
               vmin=0, vmax=vmax)
plt.colorbar(label="Magnitude")
plt.xlabel("Time (s)")
plt.ylabel("Frequency (Hz)")
plt.title("Original Magnitude Spectrogram")
plt.ylim(0, 2200)
plt.tight_layout()

# Reconstructed spectrogram
plt.figure(figsize=(10, 5))
plt.pcolormesh(frames, freq, Z, shading="auto",
               vmin=0, vmax=vmax)
plt.colorbar(label="Magnitude")
plt.xlabel("Time (s)")
plt.ylabel("Frequency (Hz)")
plt.title("Reconstructed Spectrogram - Baseline NMF")
plt.ylim(0, 2200)
plt.tight_layout()

# Plot the learned spectral templates
plt.figure(figsize=(10, 5))

for k in range(3):
    plt.plot(freq, W[:, k], label=f"Component {k+1}")

plt.xlabel("Frequency (Hz)")
plt.ylabel("Normalized magnitude")
plt.title("Learned Spectral Templates")
plt.xlim(0, 2200)
plt.legend()
plt.grid(True)
plt.tight_layout()

# Plot the learned note activations
plt.figure(figsize=(10, 5))

for k in range(3):
    plt.plot(frames, H[k, :], label=f"Component {k+1}")

plt.xlabel("Time (s)")
plt.ylabel("Activation")
plt.title("Learned Note Activations")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.show()