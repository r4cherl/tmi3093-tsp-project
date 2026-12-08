
# Member 2: Simulated Annealing Final Experiments

import csv
import statistics
import time
import json

from pathlib import Path

from src.data_utils import (
    load_cities,
    build_distance_matrix,
    is_valid_tour,
    tour_length
)

from src.sa import simulated_annealing


# 1. PREPARE THE FINAL EXPERIMENTS

def run_final_experiments():

    # Load the city dataset
    cities = load_cities("data/tsp50_cities.csv")

    # Build the distance matrix
    D = build_distance_matrix(cities)

    # Use the selected parameters from tuning
    initial_temperature = 100.0
    cooling_rate = 0.9990

    # Prepare final experiment settings
    seeds = list(range(30))
    evaluation_budget = 20000

    # Prepare storage
    all_results = []
    all_histories = []

    print("\n===== SA FINAL EXPERIMENTS =====")
    print("Initial temperature:", initial_temperature)
    print("Cooling rate:", cooling_rate)
    print("Evaluation budget:", evaluation_budget)
    print("Number of runs:", len(seeds))


    # 2. EXECUTE FINAL EXPERIMENTS

    for seed in seeds:

        print("\nRunning seed:", seed)

        # Start measuring runtime
        start_time = time.perf_counter()

        # Run Simulated Annealing
        best_route, best_distance, history = simulated_annealing(
            D,
            n=50,
            initial_temperature=initial_temperature,
            cooling_rate=cooling_rate,
            max_evaluations=evaluation_budget,
            seed=seed
        )

        # Stop measuring runtime
        end_time = time.perf_counter()

        runtime = end_time - start_time

        # Check evaluation budget
        evaluations = history[-1]["evaluations"]

        if evaluations != evaluation_budget:
            raise ValueError(
                f"Seed {seed}: incorrect evaluation count"
            )

        # Check route validity
        valid = is_valid_tour(best_route, n=50)

        if not valid:
            raise ValueError(
                f"Seed {seed}: invalid best route"
            )

        # Verify the returned distance
        calculated_distance = tour_length(best_route, D)

        if abs(calculated_distance - best_distance) > 1e-9:
            raise ValueError(
                f"Seed {seed}: best distance does not match route"
            )

        # Save individual result
        record = {
            "algorithm": "SA",
            "seed": seed,
            "initial_temperature": initial_temperature,
            "cooling_rate": cooling_rate,
            "evaluation_budget": evaluation_budget,
            "evaluations": evaluations,
            "best_distance": best_distance,
            "runtime_seconds": runtime,
            "valid_route": valid,
            "best_route": json.dumps(best_route)
        }

        all_results.append(record)

        # Save the convergence history for this run
        for item in history:

            history_record = {
                "seed": seed,
                **item
            }

            all_histories.append(history_record)

        print(
            f"Seed {seed} | "
            f"Best distance: {best_distance:.2f} km | "
            f"Evaluations: {evaluations} | "
            f"Valid: {valid}"
        )


    # 3. CALCULATE SUMMARY STATISTICS

    distances = [
        record["best_distance"]
        for record in all_results
    ]

    runtimes = [
        record["runtime_seconds"]
        for record in all_results
    ]

    summary = {
        "algorithm": "SA",
        "runs": len(all_results),
        "cooling_rate": cooling_rate,
        "initial_temperature": initial_temperature,
        "evaluation_budget": evaluation_budget,
        "best_distance": min(distances),
        "mean_distance": statistics.mean(distances),
        "median_distance": statistics.median(distances),
        "standard_deviation": statistics.stdev(distances),
        "mean_runtime": statistics.mean(runtimes)
    }


    # 4. SAVE FINAL EXPERIMENT RESULTS

    results_folder = Path("results")
    results_folder.mkdir(exist_ok=True)

    # Save the 30 individual run results
    with open(
        results_folder / "sa_final_results.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=all_results[0].keys()
        )

        writer.writeheader()
        writer.writerows(all_results)

    # Save all convergence histories
    with open(
        results_folder / "sa_final_history.csv",
        "w",
        newline=""
    ) as file:

        # Collect all fields from every history record
        history_fieldnames = list(dict.fromkeys(
            key
            for record in all_histories
            for key in record.keys()
        ))

        writer = csv.DictWriter(
            file,
            fieldnames=history_fieldnames
        )

        writer.writeheader()
        writer.writerows(all_histories)

    # Save summary statistics
    with open(
        results_folder / "sa_final_summary.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=summary.keys()
        )

        writer.writeheader()
        writer.writerow(summary)


    # 5. DISPLAY SUMMARY

    print("\n===== SA FINAL SUMMARY =====")

    print("Number of runs:", summary["runs"])
    print("Best distance:", round(summary["best_distance"], 2), "km")
    print("Mean distance:", round(summary["mean_distance"], 2), "km")
    print("Median distance:", round(summary["median_distance"], 2), "km")

    print(
        "Standard deviation:",
        round(summary["standard_deviation"], 2),
        "km"
    )

    print(
        "Mean runtime:",
        round(summary["mean_runtime"], 4),
        "seconds"
    )

    print("\nFiles saved:")
    print("results/sa_final_results.csv")
    print("results/sa_final_history.csv")
    print("results/sa_final_summary.csv")

    print("\nAll 30 SA experiments completed successfully!")


# 6. EXECUTE

if __name__ == "__main__":
    run_final_experiments()
