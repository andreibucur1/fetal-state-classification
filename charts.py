import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde


def plot_scores(scores, y, path):
    centers = scores.groupby(y).mean()
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {1: "tab:blue", 2: "tab:orange", 3: "tab:red"}
    for k in sorted(y.unique()):
        pts = scores[y == k]
        ax.scatter(pts["Z1"], pts["Z2"], c=colors[k], label = f"class {k}")
        ax.scatter(centers.loc[k, "Z1"],centers.loc[k, "Z2"], s=200, c = "yellow", marker="X")

    ax.set_xlabel("Z1")
    ax.set_ylabel("Z2")
    ax.legend()
    ax.set_title("Instances and class centers on discriminant axes")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_distributions(scores, y, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = {1: "tab:blue", 2: "tab:orange", 3: "tab:red"}
    for ax, col in zip(axes, scores.columns):#one subplot for each discriminant axis
        grid = np.linspace(scores[col].min(), scores[col].max(), 500)
        for k in sorted(y.unique()):
            density = gaussian_kde(scores.loc[y == k, col])(grid)
            ax.plot(grid, density, c=colors[k], label=f"class {k}")
            ax.fill_between(grid, density, color=colors[k], alpha=0.2)
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.set_title(f"Distribution of {col} by class")
        ax.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
