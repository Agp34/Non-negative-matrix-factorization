import numpy as np
import matplotlib.pyplot as plt
from src.data import make_music

"""
Generate a synthetic music sample, check that the data
is valid and plot the magnitude spectrogram and the
ground-truth note activations.
"""

# Generate synthetic music
V, active, freq, frames = make_music(seed=0)

# Check the dimensions
print("Spectrogram shape:", V.shape)
print("Ground truth shape:", active.shape)
print("Frequency shape:", freq.shape)
print("Time shape:", frames.shape)

# Check that the spectrogram is valid
assert V.shape==(257, 372)
assert active.shape==(3, 372)
assert np.all(V >= 0)
assert np.all(np.isfinite(V))

print("All checks passed")

# Plot the magnitude spectrogram
plt.figure(figsize=(10, 5))
plt.pcolormesh(frames, freq, V, shading="auto")
plt.colorbar(label="Magnitude")
plt.xlabel("Time (s)")
plt.ylabel("Frequency (Hz)")
plt.title("Synthetic Music Spectrogram")
plt.ylim(0, 2200)
plt.tight_layout()

# Check the dominant frequency of each isolated note
pitches = [220.0, 277.18, 329.63]
note_names = ["A3", "C#4", "E4"]
check_times = [0.4, 1.2, 2.0]

for k in range(3):
    index = np.argmin(np.abs(frames - check_times[k]))

    peak = np.argmax(V[:, index])
    measured_freq = freq[peak]

    error = abs(measured_freq - pitches[k])

    print("Note:", note_names[k])
    print("Expected frequency:", pitches[k])
    print("Measured frequency:", measured_freq)
    print("Frequency error:", error)
    print()

# Plot the ground-truth note activations
plt.figure(figsize=(10, 3))
plt.pcolormesh(frames, np.arange(3),
               active.astype(int), shading="auto")
plt.yticks([0, 1, 2], ["A3", "C#4", "E4"])
plt.xlabel("Time (s)")
plt.ylabel("Musical note")
plt.title("Ground-Truth Note Activations")
plt.tight_layout()

plt.show()