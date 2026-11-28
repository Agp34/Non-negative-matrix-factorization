import numpy as np
from scipy.signal import stft


def make_music(seed, fs=8000, seconds=6):
    rng = np.random.default_rng(seed)
    time = np.arange(int(fs*seconds))/fs
    pitches = [220.0, 277.18, 329.63]
    audio = np.zeros_like(time)
    active = np.zeros((3, len(time)), dtype=bool)

    def make_music(seed, fs=8000, seconds=6):
        
        """
        Generates synthetic music using three notes and calculates
        the magnitude spectrogram.

        Inputs:
            seed: Random seed to reproduce the same results.
            fs: Sampling frequency in Hz.
            seconds: Length of the audio in seconds.

        Returns:
            V: Magnitude spectrogram (F x T).
            active: Shows when each note is playing (3 x T).
            freq: Frequency values in Hz (F,).
            frames: Time values in seconds (T,).

        F = number of frequency bins
        T = number of time frames
        """

    for k, f0 in enumerate(pitches):
        starts = [0.2+0.8*k, rng.uniform(3.0, 4.8)]

        for start in starts:
            duration = rng.uniform(0.35, 0.65)
            age = time-start
            on = (age >= 0) & (age < duration)
            envelope = np.zeros_like(time)

            envelope[on] = (
                (1-np.exp(-age[on]/0.02))
                * np.exp(-age[on]/0.5))

            tone = np.zeros_like(time)

            for harmonic in range(1, 7):
                frequency = harmonic*f0

                if frequency < fs/2:
                    phase = rng.uniform(0, 2*np.pi)
                    tone += np.sin(
                        2*np.pi*frequency*time+phase
                    ) / harmonic

            audio += envelope*tone
            active[k] |= on

    audio += 0.005*rng.normal(size=len(time))

    freq, frames, Z = stft(
        audio, fs=fs, window="hann", nperseg=512,
        noverlap=384, boundary=None, padded=False)

    indices = np.rint(frames*fs).astype(int)

    return np.abs(Z), active[:, indices], freq, frames