#GRAPH


# Member 3: Genetic Algorithm Visualization

import csv
import matplotlib.pyplot as plt

from pathlib import Path

from src.data_utils import (
    load_cities,
    build_distance_matrix,
    rotate_to_start
)

from src.ga import run_ga
from src.plotting import plot_route


# 1. GA CONVERGENCE GRAPH
def plot_ga_convergence(history, save_path):

    # First (Prepare storage)
    evaluations = []
    best_distances = []
    mean_distances = []

    # Second (Extract recorded information)
    for record in history:

        evaluations.append(record["evaluations"])
        best_distances.append(record["best_distance"])
        mean_distances.append(record["mean_distance"])

    # Third (Create figure)
    plt.figure(figsize=(10, 6))

    # Fourth (Plot best-so-far distance)
    plt.plot(
        evaluations,
        best_distances,
        label="Best-so-far distance",
        color="green",
        linewidth=2
    )

    # Fifth (Plot mean population distance)
    plt.plot(
        evaluations,
        mean_distances,
        label="Mean population distance",
        color="blue",
        linewidth=1.5
    )

    # Sixth (Add graph information)
    plt.title("Genetic Algorithm Convergence")
    plt.xlabel("Objective Evaluations")
    plt.ylabel("Tour Distance (km)")

    plt.legend()
    plt.grid(alpha=0.3)

    # Seventh (Save graph)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)

    # Eighth (Close figure)
    plt.close()


# 2. SAVE CONVERGENCE HISTORY
def save_ga_history(history, save_path):

    with open(save_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)


# 3. GENERATE GA VISUALIZATIONS
def generate_ga_visualizations():

    # First (Load city dataset)
    cities = load_cities("data/tsp50_cities.csv")

    # Second (Build distance matrix)
    D = build_distance_matrix(cities)

    # Third (Run final GA configuration)
    result = run_ga(
        D,
        population_size=100,
        elite_size=2,
        tournament_size=3,
        mutation_rate=0.3,
        evaluation_budget=20000,
        seed=0
    )

    # Fourth (Prepare results folder)
    results_folder = Path("results")
    results_folder.mkdir(exist_ok=True)

    # Fifth (Generate convergence graph)
    plot_ga_convergence(
        result["history"],
        results_folder / "ga_convergence.png"
    )

    # Sixth (Prepare route starting from City 1)
    display_tour = rotate_to_start(
        result["best_tour"], start=0
    )

    # Seventh (Generate route map)
    plot_route(
        cities,
        display_tour,
        "Genetic Algorithm - Best-Found Route (Seed 0)",
        D,
        save=results_folder / "route_ga_seed0.png"
    )

    # Eighth (Save convergence history)
    save_ga_history(
        result["history"],
        results_folder / "ga_history_seed0.csv"
    )

    # Ninth (Display final information)
    print("\n===== GA VISUALIZATION RESULTS =====")

    print("Mutation rate:", result["mutation_rate"])
    print("Best distance:", result["best_distance"])
    print("Evaluations:", result["evaluations"])
    print("Generations:", result["generations"])

    print("\nFiles generated:")
    print("results/ga_convergence.png")
    print("results/route_ga_seed0.png")
    print("results/ga_history_seed0.csv")

if __name__ == "__main__":
    generate_ga_visualizations()
