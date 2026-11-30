"""
Estimate note activations using NMF with temporal smoothing.

The smoothing penalty is based on Virtanen (2007).
"""

import numpy as np
from src.baseline import kl_divergence


def estimate_activations_smooth(V, W, lam=0.1, steps=100, seed=0):
    """
    Estimate note activations while reducing sudden changes
    between consecutive time frames.
    """

    rng = np.random.default_rng(seed)
    eps = 1e-10

    K = W.shape[1]
    T = V.shape[1]

    # Start with the same initialization as the baseline
    H = rng.random((K, T)) + eps

    losses = [kl_divergence(V, W @ H)]

    objectives = [
    losses[0] + lam * np.sum(np.diff(H, axis=1)**2)
]

    # Count the neighbouring frames
    neighbours = np.full(T, 2.0)
    neighbours[0] = 1
    neighbours[-1] = 1

    if T == 1:
        neighbours[0] = 0

    for iteration in range(steps):

        Q = V / np.maximum(W @ H, eps)

        # Add the activations from neighbouring frames
        H_neighbours = np.zeros_like(H)
        H_neighbours[:, 1:] += H[:, :-1]
        H_neighbours[:, :-1] += H[:, 1:]

        # Update H with the smoothing penalty
        numerator = W.T @ Q + 2 * lam * H_neighbours

        denominator = (
            W.sum(axis=0)[:, None]
            + 2 * lam * neighbours * H
        )

        H *= numerator / np.maximum(denominator, eps)

        losses.append(kl_divergence(V, W @ H))

        objectives.append(
        losses[-1] + lam * np.sum(np.diff(H, axis=1)**2)
        )


    print("Initial objective:", objectives[0])
    print("Final objective:", objectives[-1])

    print("Objective is non-increasing:",
    np.all(np.diff(objectives) <= 1e-8))
    return H, np.array(losses)