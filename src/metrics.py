"""
Calculate the metrics used to compare both NMF methods.
"""

import numpy as np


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