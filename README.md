# Non-negative Matrix Factorization for Polyphonic Music Transcription

**EEP55C36 – Computational Methods and Algorithms**  
Trinity College Dublin

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Experiments](https://img.shields.io/badge/Paired%20experiments-100-green)

## Project Overview

This project investigates the effect of temporal smoothing on
non-negative matrix factorization (NMF) for polyphonic music
transcription.

The baseline algorithm is based on Smaragdis and Brown (2003)
and uses generalized Kullback–Leibler divergence with
multiplicative updates.

The modified algorithm introduces a temporal smoothness
penalty on note activations, inspired by Virtanen (2007).

## Methodology

Both algorithms use the same spectral dictionary, input
spectrograms and initial activation values.

The spectral dictionary is learned using development recordings
and kept fixed during validation and testing.

The algorithms are compared using:

- F1 score
- Normalized KL divergence
- Onset timing error
- Computational runtime

## Experimental Results

A total of 100 paired experiments were performed across five
different test conditions.

### Note Detection Performance

![F1 score comparison](F1_comparison.png)

### Reconstruction Quality

![KL divergence comparison](KL_comparison.png)

### Onset Timing Error

![Onset error comparison](onset_error_comparison.png)

### Computational Runtime

![Runtime comparison](runtime_comparison.png)

## Experimental Configuration

| Parameter | Value |
|---|---|
| Sampling frequency | 8000 Hz |
| Recording duration | 6 seconds |
| STFT window | Hann |
| Window length | 512 samples |
| Overlap | 384 samples |
| NMF components | 3 |
| Iterations | 100 |
| Activation threshold | 0.7 |
| Smoothing parameter | 1.0 |
| Development seeds | 0–10 |
| Validation seeds | 20–29 |
| Test seeds | 100–119 |
| Paired cases per condition | 20 |

## Computational Environment

All runtime measurements were performed on the same laptop
using the following hardware and software:

| Component | Specification |
|---|---|
| Processor | Intel Core Ultra 7 255H |
| RAM | 32 GB |
| Operating system | Windows 11 Pro (64-bit) |
| Python | 3.14.7 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| Matplotlib | 3.11.2 |

Runtime was measured using `perf_counter()` after an initial
warm-up. Each method was executed three times per recording,
and the median runtime was recorded.

Dictionary learning and synthetic audio generation were
excluded from the runtime measurements.

## Repository Structure

| File | Description |
|---|---|
| `src/data.py` | Synthetic music generation |
| `src/baseline.py` | Baseline NMF algorithm |
| `src/modified.py` | Temporally smoothed NMF |
| `src/metrics.py` | Evaluation metrics |
| `demo_data.py` | Synthetic music demonstration |
| `demo_baseline.py` | Blind NMF demonstration |
| `demo_dictionary.py` | Spectral dictionary learning |
| `demo_activations.py` | Fixed-dictionary activation estimation |
| `demo_modified` | Comparison of both methods |
| `test_baseline.py` | Baseline verification |
| `dictionary.npy` | Learned spectral dictionary |
| `validation.py` | Parameter selection |
| `run_experiments.py` | Comparative experiments |
| `analyse_results.py` | Statistical analysis and figures |
| `ablation.py` | Evaluation with smoothing disabled |
| `results.csv` | Experimental results |

## Installation

Clone the repository:

```bash
git clone https://github.com/Agp34/Non-negative-matrix-factorization.git
cd Non-negative-matrix-factorization
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Reproducing the Results

Run the following scripts from the repository directory:

```bash
python test_baseline.py
python demo_dictionary.py
python validation.py
python run_experiments.py
python analyse_results.py
python ablation.py
```

Close the figure windows before proceeding to the next script.

### Quick Smoke Test

To verify the installation and demonstrate both methods:

```bash
python smoke.py
```

This runs both algorithms on one synthetic recording,
reports F1 and normalized KL divergence, and checks
the validity of the numerical outputs.

### Full Experiment

```bash
python run_experiments.py
python analyse_results.py
```

The full experiment evaluates 100 paired recordings
and saves the results to `results.csv`.
The analysis script generates the four comparison figures.

## Project Deliverables

- [Technical Report](Docs/Computational_Methods_Mini_Project.pdf)
- [LaTeX Source](Docs/main.tex)
- [PowerPoint Presentation](Docs/MiniProject.pptx)

## Code Attribution and AI Assistance

The synthetic music generator was adapted from the EEP55C36
Final-project Mathematical Guide (Track A).

The baseline NMF implementation follows the mathematical
guide and the method described by Smaragdis and Brown (2003).

The temporal smoothing modification was inspired by
Virtanen (2007). The multiplicative update was adapted
for the fixed-dictionary formulation used in this project.

ChatGPT was used to assist with mathematical derivations,
Python implementation, debugging, experimental design,
statistical analysis and project documentation.

## References

1. Smaragdis, P. and Brown, J. C. (2003).
   Non-negative Matrix Factorization for Polyphonic Music
   Transcription.
   [DOI](https://doi.org/10.1109/ASPAA.2003.1285860)

2. Virtanen, T. (2007).
   Monaural Sound Source Separation by Nonnegative Matrix
   Factorization With Temporal Continuity and Sparseness Criteria.
   [DOI](https://doi.org/10.1109/TASL.2006.885253)

3. EEP55C36 Final-project Mathematical Guide, Track A,
   Trinity College Dublin (2026).