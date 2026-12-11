"""
Plots for the final SA vs GA comparison 

Writes:
    results/exp_convergence.png   mean best-so-far vs objective evaluations 
    results/exp_boxplot.png       box plot of the 30 final best distances

"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("results")
ALGOS = ["sa", "ga"]
LABELS = {"sa": "Simulated Annealing", "ga": "Genetic Algorithm"}
COLORS = {"sa": "tab:blue", "ga": "tab:orange"}


def load_runs(algo):
    """Final best distances of all runs for one algorithm (None if file missing)."""
    path = RESULTS_DIR / f"final_runs_{algo}.csv"
    if not path.exists():
        return None
    with open(path) as f:
        return [float(r["best_distance"]) for r in csv.DictReader(f)]


def load_convergence(algo):
    """Checkpoints and a (runs x checkpoints) array of best-so-far distances."""
    path = RESULTS_DIR / f"final_convergence_{algo}.json"
    if not path.exists():
        return None, None
    with open(path) as f:
        data = json.load(f)
    checkpoints = np.array(data["checkpoints"])
    curves = np.array(
        [[np.nan if v is None else v for v in c] for c in data["curves"].values()],
        dtype=float,
    )
    return checkpoints, curves


def load_nn_length():
    for algo in ALGOS:
        path = RESULTS_DIR / f"final_params_{algo}.json"
        if path.exists():
            with open(path) as f:
                return json.load(f)["L_NN"]
    return None


def plot_convergence(save_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for algo in ALGOS:
        checkpoints, curves = load_convergence(algo)
        if curves is None:
            continue
        mean = np.nanmean(curves, axis=0)
        std = np.nanstd(curves, axis=0, ddof=1)
        ax.plot(checkpoints, mean, color=COLORS[algo],
                label=f"{LABELS[algo]} (mean of {len(curves)} runs)")
        ax.fill_between(checkpoints, mean - std, mean + std,
                        color=COLORS[algo], alpha=0.2)
        plotted = True

    nn = load_nn_length()
    if nn is not None:
        ax.axhline(nn, color="gray", linestyle="--", label=f"Nearest neighbor ({nn:.1f} km)")

    if not plotted:
        print("No convergence data found - run the final experiments first.")
        plt.close(fig)
        return
    ax.set_xlabel("Objective evaluations")
    ax.set_ylabel("Best-so-far tour distance (km)")
    ax.set_title("Convergence: best-so-far distance vs objective evaluations")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    print(f"Saved {save_path}")


def plot_boxplot(save_path):
    data, names = [], []
    for algo in ALGOS:
        runs = load_runs(algo)
        if runs:
            data.append(runs)
            names.append(f"{LABELS[algo]}\n(n={len(runs)})")
    if not data:
        print("No final-run CSV files found - run the final experiments first.")
        return

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.boxplot(data, showmeans=True)
    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels(names)
    nn = load_nn_length()
    if nn is not None:
        ax.axhline(nn, color="gray", linestyle="--", label=f"Nearest neighbor ({nn:.1f} km)")
        ax.legend()
    ax.set_ylabel("Final best-found distance (km)")
    ax.set_title("Distribution of final best-found distances")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    print(f"Saved {save_path}")


def main():
    plot_convergence(RESULTS_DIR / "exp_convergence.png")
    plot_boxplot(RESULTS_DIR / "exp_boxplot.png")


if __name__ == "__main__":
    main()
