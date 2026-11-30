"""
Calculate the metrics used to compare both NMF methods.
"""

import numpy as np

def normalized_kl(loss, V):
    """Calculate the KL loss per spectrogram element."""

    return loss / V.size

def onset_error(H, active, frames, threshold):
    """Calculate the mean absolute onset timing error in seconds."""

    predicted = H > threshold
    errors = []

    for k in range(H.shape[0]):

        true_onsets = np.where(
            np.diff(active[k].astype(int), prepend=0) == 1
        )[0]

        predicted_onsets = np.where(
            np.diff(predicted[k].astype(int), prepend=0) == 1
        )[0]

        if len(predicted_onsets) == 0:
            continue

        for onset in true_onsets:

            error = np.min(
                np.abs(frames[predicted_onsets] - frames[onset])
            )

            errors.append(error)

    if len(errors) == 0:
        return np.nan

    return np.mean(errors)

def f1_score(H, active, threshold=0.5):
    """
    Calculate how accurately the estimated activations
    identify the notes that are playing.
    """

    predicted = H > threshold

    TP = np.sum(predicted & active)
    FP = np.sum(predicted & ~active)
    FN = np.sum(~predicted & active)

    denominator = 2 * TP + FP + FN

    if denominator == 0:
        return 0.0

    return 2 * TP / denominator