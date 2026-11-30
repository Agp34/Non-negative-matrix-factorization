# Development Log

## 1. Project Setup

Created the GitHub repository, configured the Python virtual
environment and installed the required libraries.

## 2. Synthetic Data Generation

Implemented the synthetic music generator provided in the
mathematical guide. Verified the spectrogram dimensions and
the fundamental frequencies of the three musical notes.

## 3. Baseline NMF

Implemented NMF using generalized KL divergence and
multiplicative updates.

Verified the algorithm using analytical examples and
numerical checks.

The initial blind factorization combined A3 and E4 into
one component, while another component represented
broadband noise and transients.

Increasing the iteration count from 100 to 500 reduced
the KL loss from 63.9801 to 63.9652 but did not resolve
the separation problem.

## 4. Spectral Dictionary

Combined ten development recordings to learn a shared
spectral dictionary.

The initial factorization still struggled to separate
A3 and E4. Changing the initialization seed from 0 to 1
produced three distinguishable spectral templates.

The dictionary was saved and kept fixed for both methods.
Component ordering was established using development data.

## 5. Temporal Smoothing

Introduced a squared-difference penalty between consecutive
activation values, inspired by Virtanen (2007).

Tested smoothing parameters of 0.1, 1 and 10 on a
development recording.

Increasing the smoothing strength reduced temporal
roughness but increased reconstruction loss.

Verified that setting the smoothing parameter to zero
reproduced the baseline. The regularized objective was
also observed to decrease throughout the tested iterations.

## 6. Parameter Validation

Used ten independent validation recordings to select
the activation threshold and smoothing parameter.

The selected threshold was 0.7 for both methods,
and the selected smoothing parameter was 1.

The mean validation F1 scores were approximately 0.9943
for the baseline and 0.9950 for the modified method.

## 7. Final Experiments

Performed 100 paired experiments across five conditions:

- Normal notes
- Short notes
- Very short notes
- Changed harmonic profiles
- Coinciding notes

Recorded F1 score, normalized KL divergence, onset timing
error and runtime.

Calculated paired differences and 95% confidence intervals.

## 8. Ablation

Disabled the temporal smoothing penalty and compared
the results with the baseline across 60 recordings.

All 60 ablation cases passed.