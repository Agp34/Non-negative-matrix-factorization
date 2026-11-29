"""
Learn spectral templates from multiple development recordings.
"""

import numpy as np
import matplotlib.pyplot as plt

from src.data import make_music
from src.baseline import nmf_baseline

# Generate development spectrograms
spectrograms = []

for seed in range(10):
    V, active, freq, frames = make_music(seed=seed)
    spectrograms.append(V)

# Concatenate along the time axis
V_dev = np.concatenate(spectrograms, axis=1)

# Apply baseline NMF
W, H, losses = nmf_baseline(V_dev, K=3, steps=100, seed=1)

print("V shape:", V_dev.shape)
print("W shape:", W.shape)
print("H shape:", H.shape)
print("Final KL loss:", losses[-1])

# Plot spectral templates
plt.figure()

for k in range(3):
    plt.plot(freq, W[:, k], label=f"Component {k+1}")

plt.xlabel("Frequency (Hz)")
plt.ylabel("Normalized magnitude")
plt.title("Learned Spectral Dictionary")
plt.xlim(0, 2200)
plt.legend()
plt.grid()
plt.tight_layout()

# Save the dictionary for later use
np.save("dictionary.npy", W)

plt.show()
np.save("dictionary.npy", W)
