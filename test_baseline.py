"""
Verify the baseline NMF algorithm using a known
solution and a zero-input limiting case.
"""

import numpy as np
from src.baseline import nmf_baseline

# Test 1: Known mathematical solution
V = np.array([[2.0, 4.0],
              [3.0, 6.0]])

W, H, losses = nmf_baseline(V, K=1, steps=10, seed=0)

print("W:")
print(W)

print("H:")
print(H)

print("Reconstruction:")
print(W @ H)

print("Final KL loss:", losses[-1])

assert np.allclose(W @ H, V)
assert abs(losses[-1]) < 1e-8

print("Test 1 passed")

# Test 2: Zero input
V = np.zeros((2, 3))

W, H, losses = nmf_baseline(V, K=1, steps=10, seed=0)

assert np.allclose(W @ H, V)
assert np.all(np.isfinite(W))
assert np.all(np.isfinite(H))
assert np.all(np.isfinite(losses))

print("Test 2 passed")