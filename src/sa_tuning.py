#Member 2 Simulated Annealing Parameter Tuning


import csv
import statistics
import time

from pathlib import Path

from src.data_utils import (
    load_cities,
    build_distance_matrix,
    is_valid_tour
)

from src.sa import simulated_annealing


# 1. PREPARE THE EXPERIMENT

def run_tuning():

    # Load the city dataset
    cities = load_cities("data/tsp50_cities.csv")

    # Build the distance matrix
    D = build_distance_matrix(cities)

    # Prepare two cooling-rate settings
    cooling_rates = [0.9990, 0.9995]

    # Prepare tuning seeds
    seeds = [100, 101, 102, 103, 104]

    # Keep other parameters fixed
    initial_temperature = 100.0
    evaluation_budget = 5000

    # Store all individual results
    all_results = []


    # 2. CONDUCT COOLING-RATE EXPERIMENTS

    for cooling_rate in cooling_rates:

        print("\nCooling rate:", cooling_rate)
        print("-" * 40)

        for seed in seeds:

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
                raise ValueError("Incorrect evaluation count")

            # Check route validity
            valid = is_valid_tour(best_route, n=50)

            if not valid:
                raise ValueError("SA produced an invalid route")

            # Store the experiment result
            record = {
                "algorithm": "SA",
                "cooling_rate": cooling_rate,
                "seed": seed,
                "initial_temperature": initial_temperature,
                "evaluation_budget": evaluation_budget,
                "evaluations": evaluations,
                "best_distance": best_distance,
                "runtime_seconds": runtime,
                "valid_route": valid
            }

            all_results.append(record)

            # Display individual result
            print(
                f"Seed {seed} | "
                f"Best distance: {best_distance:.2f} km | "
                f"Evaluations: {evaluations}"
            )


    # 3. CALCULATE SUMMARY STATISTICS

    summary_results = []

    for cooling_rate in cooling_rates:

        distances = []
        runtimes = []

        for record in all_results:

            if record["cooling_rate"] == cooling_rate:

                distances.append(record["best_distance"])
                runtimes.append(record["runtime_seconds"])

        summary = {
            "cooling_rate": cooling_rate,
            "runs": len(distances),
            "best_distance": min(distances),
            "mean_distance": statistics.mean(distances),
            "median_distance": statistics.median(distances),
            "standard_deviation": statistics.stdev(distances),
            "mean_runtime": statistics.mean(runtimes)
        }

        summary_results.append(summary)


    # 4. SELECT THE FINAL COOLING RATE

    selected = min(
        summary_results,
        key=lambda item: item["mean_distance"]
    )

    print("\n===== SA TUNING SUMMARY =====")

    for summary in summary_results:

        print("\nCooling rate:", summary["cooling_rate"])
        print("Best distance:", round(summary["best_distance"], 2))
        print("Mean distance:", round(summary["mean_distance"], 2))
        print("Median distance:", round(summary["median_distance"], 2))
        print("Standard deviation:", round(summary["standard_deviation"], 2))
        print("Mean runtime:", round(summary["mean_runtime"], 4))

    print("\nSelected cooling rate:", selected["cooling_rate"])


    # 5. SAVE INDIVIDUAL RESULTS

    results_folder = Path("results")
    results_folder.mkdir(exist_ok=True)

    with open(
        results_folder / "sa_tuning_results.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=all_results[0].keys()
        )

        writer.writeheader()
        writer.writerows(all_results)


    # 6. SAVE SUMMARY RESULTS

    with open(
        results_folder / "sa_tuning_summary.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=summary_results[0].keys()
        )

        writer.writeheader()
        writer.writerows(summary_results)

    print("\nSA tuning results saved successfully.")


# 7. EXECUTE

if __name__ == "__main__":
    run_tuning()
