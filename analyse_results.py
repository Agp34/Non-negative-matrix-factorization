"""
Analyse the experimental results and compare both NMF methods.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t

# Load the experimental results
data = np.genfromtxt(
    "results.csv",
    delimiter=",",
    names=True,
    dtype=None,
    encoding="utf-8"
)

conditions = [
    "Normal",
    "Short",
    "Very short",
    "Changed harmonics",
    "Coinciding notes"
]

metrics = [
    "F1",
    "KL",
    "onset_error",
    "runtime"
]

# Calculate the statistics for each condition
for condition in conditions:

    selected = data[data["Condition"] == condition]

    print("\nCondition:", condition)

    for metric in metrics:

        baseline = selected["Baseline_" + metric]
        modified = selected["Modified_" + metric]

        differences = modified - baseline

        n = len(differences)
        mean_difference = np.mean(differences)
        std_difference = np.std(differences, ddof=1)

        # Calculate the 95% confidence interval
        margin = t.ppf(0.975, n-1) * std_difference / np.sqrt(n)

        print("\nMetric:", metric)
        print("Baseline mean:", np.mean(baseline))
        print("Modified mean:", np.mean(modified))
        print("Mean difference:", mean_difference)
        print("95% CI:", mean_difference-margin,
              mean_difference+margin)


# Plot the mean results for each metric
labels = [
    "Normal",
    "Short",
    "Very short",
    "Changed\nharmonics",
    "Coinciding\nnotes"
]

ylabels = [
    "F1 score",
    "Normalized KL divergence",
    "Mean onset error (ms)",
    "Runtime (ms)"
]

for metric, ylabel in zip(metrics, ylabels):

    baseline_means = []
    modified_means = []

    for condition in conditions:

        selected = data[data["Condition"] == condition]

        baseline_means.append(
            np.mean(selected["Baseline_" + metric])
        )

        modified_means.append(
            np.mean(selected["Modified_" + metric])
        )

    baseline_means = np.array(baseline_means)
    modified_means = np.array(modified_means)

    # Convert seconds to milliseconds
    if metric in ["onset_error", "runtime"]:
        baseline_means *= 1000
        modified_means *= 1000

    x = np.arange(len(conditions))
    width = 0.35

    plt.figure(figsize=(9, 5))

    plt.bar(x-width/2, baseline_means, width,
            label="Baseline")

    plt.bar(x+width/2, modified_means, width,
            label="Modified")

    plt.xticks(x, labels)
    plt.ylabel(ylabel)
    plt.title(ylabel + " comparison")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(metric + "_comparison.png", dpi=300)

plt.show()