"""
Estimate note activations in a new recording
using the learned spectral dictionary.
"""

import numpy as np
import matplotlib.pyplot as plt

from src.data import make_music
from src.baseline import estimate_activations

plt.close("all")

# Load the learned dictionary
W = np.load("dictionary.npy")

# Generate a new recording
V, active, freq, frames = make_music(seed=10)

# Estimate note activations
H, losses = estimate_activations(V, W)
H = H[[2, 0, 1], :]
notes = ["A3", "C#4", "E4"]
 

print("V shape:", V.shape)
print("W shape:", W.shape)
print("H shape:", H.shape)
print("Initial KL loss:", losses[0])
print("Final KL loss:", losses[-1])

# Plot estimated activations
plt.figure()

for k in range(3):
    plt.plot(frames, H[k, :], label=f"Component {k+1}")

plt.xlabel("Time (s)")
plt.ylabel("Activation")
plt.title("Estimated Note Activations")
plt.legend()
plt.grid()
plt.tight_layout()

# Plot ground truth
plt.figure()
for k in range(3):
   for k in range(3):
    plt.plot(frames, active[k, :], label=notes[k])

plt.xlabel("Time (s)")
plt.ylabel("Note activity")
plt.title("Ground Truth Note Activations")
plt.legend()
plt.grid()
plt.tight_layout()

plt.show()