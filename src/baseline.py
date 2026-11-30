# Based on ResearchProjectTopics.pdf, Track A, page 2.
# Baseline NMF using KL divergence and multiplicative updates.

import numpy as np


def kl_divergence(V, Z, eps=1e-10):
    """
    Calculates the KL divergence between the original
    and reconstructed spectrograms.

    Inputs:
        V: Original spectrogram (F x T).
        Z: Reconstructed spectrogram (F x T).
        eps: Small value to avoid division by zero.

    Returns:
        KL divergence.
    """

    Z = np.maximum(Z, eps)

    positive = V > 0

    loss = np.sum(Z - V)
    loss += np.sum(
        V[positive] * np.log(V[positive] / Z[positive])
    )

    return loss

def estimate_activations(V, W, steps=100, seed=0):
    """
    Estimate note activations using an existing spectral dictionary
    without changing the dictionary itself.
    """

    rng = np.random.default_rng(seed)
    eps = 1e-10

    K = W.shape[1]
    T = V.shape[1]

    # Initialize H
    H = rng.random((K, T)) + eps

    losses = [kl_divergence(V, W @ H)]

    # Update H while keeping W constant
    for iteration in range(steps):

        Q = V / np.maximum(W @ H, eps)

        H *= (W.T @ Q) / np.maximum(
            W.sum(axis=0)[:, None], eps
        )

        losses.append(kl_divergence(V, W @ H))

    return H, np.array(losses)

def nmf_baseline(V, K=3, steps=100, seed=0):
    """
    Decomposes a spectrogram into spectral templates
    and note activations using KL-NMF.

    Inputs:
        V: Magnitude spectrogram (F x T).
        K: Number of components.
        steps: Number of iterations.
        seed: Random seed for reproducibility.

    Returns:
        W: Spectral templates (F x K).
        H: Note activations (K x T).
        losses: KL divergence at each iteration,
                including the initial value.
    """

    rng = np.random.default_rng(seed)

    F, T = V.shape
    eps = 1e-10

    # Initialize positive matrices
    W = rng.random((F, K)) + eps
    H = rng.random((K, T)) + eps

    # Store initial loss
    losses = [kl_divergence(V, W @ H)]

    # Multiplicative updates
    for iteration in range(steps):

        Q = V / np.maximum(W @ H, eps)

        H *= (W.T @ Q) / np.maximum(
            W.sum(axis=0)[:, None], eps)

        Q = V / np.maximum(W @ H, eps)

        W *= (Q @ H.T) / np.maximum(
            H.sum(axis=1)[None, :], eps)

        scale = np.maximum(W.sum(axis=0), eps)
        W /= scale[None, :]
        H *= scale[:, None]

        # Calculate reconstruction loss
        losses.append(kl_divergence(V, W @ H))

    return W, H, np.array(losses)