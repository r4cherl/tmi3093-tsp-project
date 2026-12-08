
# Member 2: Simulated Annealing Visualisation

import ast
import csv
from pathlib import Path

import matplotlib.pyplot as plt

from src.data_utils import (
    load_cities,
    build_distance_matrix,
    tour_length,
    is_valid_tour
)

from src.plotting import plot_route


# --------------------------------------------------
# File paths and settings
# --------------------------------------------------

RESULTS_FOLDER = Path("results")
DATA_PATH = Path("data/tsp50_cities.csv")

HISTORY_PATH = RESULTS_FOLDER / "sa_final_history.csv"
RESULTS_PATH = RESULTS_FOLDER / "sa_final_results.csv"

BEST_SEED = 9


# --------------------------------------------------
# 1. Load SA history for one run
# --------------------------------------------------

def load_sa_history(seed):

    selected_history = []

    with open(HISTORY_PATH, "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if int(row["seed"]) == seed:
                selected_history.append(row)

    if not selected_history:
        raise ValueError(f"No SA history found for seed {seed}")

    return selected_history


# --------------------------------------------------
# 2. Plot convergence
# --------------------------------------------------

def plot_convergence(history, save_path):

    evaluations = [
        int(row["evaluations"]) for row in history
    ]

    current_distances = [
        float(row["current_distance"]) for row in history
    ]

    best_distances = [
        float(row["best_distance"]) for row in history
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        evaluations,
        current_distances,
        label="Current distance",
        alpha=0.6
    )

    ax.plot(
        evaluations,
        best_distances,
        label="Best-so-far distance",
        linewidth=2
    )

    ax.set_title("Simulated Annealing Convergence (Seed 0)")
    ax.set_xlabel("Objective Evaluations")
    ax.set_ylabel("Tour Distance (km)")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.savefig(save_path, dpi=200, bbox_inches="tight")

    print("Saved convergence plot:", save_path)

    return fig


# --------------------------------------------------
# 3. Plot temperature cooling schedule
# --------------------------------------------------

def plot_temperature(history, save_path):

    evaluations = [
        int(row["evaluations"]) for row in history
    ]

    temperatures = [
        float(row["temperature"]) for row in history
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(evaluations, temperatures)

    ax.set_title("Simulated Annealing Temperature Schedule (Seed 0)")
    ax.set_xlabel("Objective Evaluations")
    ax.set_ylabel("Temperature")

    ax.grid(alpha=0.3)

    fig.savefig(save_path, dpi=200, bbox_inches="tight")

    print("Saved temperature plot:", save_path)

    return fig


# --------------------------------------------------
# 4. Load best route from final results CSV
# --------------------------------------------------

def load_best_route(seed):

    with open(RESULTS_PATH, "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:

            if int(row["seed"]) == seed:

                route = ast.literal_eval(row["best_route"])
                distance = float(row["best_distance"])

                return route, distance

    raise ValueError(f"No result found for seed {seed}")


# --------------------------------------------------
# 5. Main visualisation program
# --------------------------------------------------

def main():

    RESULTS_FOLDER.mkdir(exist_ok=True)

    print("=" * 60)
    print("SIMULATED ANNEALING VISUALISATION")
    print("=" * 60)

    # Load city dataset and distance matrix
    cities = load_cities(DATA_PATH)
    D = build_distance_matrix(cities)

    # Load history for seed 0
    history = load_sa_history(seed=0)

    print("\nSeed 0 history loaded.")
    print("Number of history records:", len(history))

    # Generate convergence plot
    plot_convergence(
        history,
        RESULTS_FOLDER / "sa_convergence.png"
    )

    # Generate temperature plot
    plot_temperature(
        history,
        RESULTS_FOLDER / "sa_temperature.png"
    )

    # Load best route from seed 9
    best_route, saved_distance = load_best_route(BEST_SEED)

    calculated_distance = tour_length(best_route, D)

    print("\nBest final route:")
    print("Seed:", BEST_SEED)
    print("Saved distance:", round(saved_distance, 2), "km")
    print("Calculated distance:", round(calculated_distance, 2), "km")
    print("Route valid:", is_valid_tour(best_route, n=50))

    if not is_valid_tour(best_route, n=50):
        raise ValueError("Best route is invalid!")

    if abs(calculated_distance - saved_distance) > 1e-6:
        raise ValueError("Saved and calculated distances do not match!")

    # Generate best route plot
    fig = plot_route(
        cities,
        best_route,
        "Best Simulated Annealing Route (Seed 9)",
        D,
        save=RESULTS_FOLDER / "sa_best_route.png"
    )

    print("\nSaved best route plot: results/sa_best_route.png")

    print("\nAll SA visualisations completed successfully!")


if __name__ == "__main__":
    main()
