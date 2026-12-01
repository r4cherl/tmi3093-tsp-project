#PARAMETER TUNING

import csv
import statistics
import time

from pathlib import Path

from src.data_utils import load_cities, build_distance_matrix
from src.ga import run_ga


# 1. PREPARE THE EXPERIMENT
def run_tuning():

    # First (Load the actual dataset)
    cities = load_cities("data/tsp50_cities.csv")

    # Second (Build distance matrix)
    D = build_distance_matrix(cities)

    # Third (Prepare mutation-rate settings)
    mutation_rates = [0.10, 0.30]

    # Fourth (Prepare tuning seeds)
    seeds = [100, 101, 102, 103, 104]

    # Fifth (Prepare fixed parameters)
    population_size = 100
    elite_size = 2
    tournament_size = 3
    evaluation_budget = 5000

    # Sixth (Prepare storage)
    all_results = []


    # 2. CONDUCT MUTATION RATE EXPERIEMNT

    for mutation_rate in mutation_rates:

        print("\nMutation rate:", mutation_rate)
        print("-" * 40)

        for seed in seeds:

            # Start measuring runtime
            start_time = time.perf_counter()

            # Run the Genetic Algorithm
            result = run_ga(
                D,
                population_size=population_size,
                elite_size=elite_size,
                tournament_size=tournament_size,
                mutation_rate=mutation_rate,
                evaluation_budget=evaluation_budget,
                seed=seed
            )

            # Stop measuring runtime
            end_time = time.perf_counter()

            runtime = end_time - start_time

            # Verify evaluation budget
            if result["evaluations"] != evaluation_budget:
                raise ValueError("Incorrect evaluation count")

            # Prepare individual run record
            record = {
                "mutation_rate": mutation_rate,
                "seed": seed,
                "population_size": population_size,
                "elite_size": elite_size,
                "tournament_size": tournament_size,
                "evaluation_budget": evaluation_budget,
                "evaluations": result["evaluations"],
                "generations": result["generations"],
                "best_distance": result["best_distance"],
                "runtime_seconds": runtime
            }

            # Store experiment result
            all_results.append(record)

            # Display individual result
            print(
                f"Seed {seed} | "
                f"Best distance: "
                f"{result['best_distance']:.2f} km | "
                f"Evaluations: {result['evaluations']}"
            )


    # 3. CALCULATE SUMMARY

    summary_results = []

    for mutation_rate in mutation_rates:

        distances = []
        runtimes = []

        # Collect results for this configuration
        for record in all_results:

            if record["mutation_rate"] == mutation_rate:

                distances.append(record["best_distance"])

                runtimes.append(record["runtime_seconds"])

        # Calculate performance statistics
        summary = {
            "mutation_rate": mutation_rate,
            "runs": len(distances),
            "best_distance": min(distances),
            "mean_distance": statistics.mean(distances),
            "median_distance": statistics.median(distances),
            "standard_deviation": statistics.stdev(distances),
            "mean_runtime": statistics.mean(runtimes)
        }

        summary_results.append(summary)


    # 4. SELECT THE FINAL MUTATION RATE

    # Choose the configuration with the lowest mean distance
    selected = min(
        summary_results,
        key=lambda item: item["mean_distance"]
    )

    # Display summary
    print("\n===== TUNING SUMMARY =====")

    for summary in summary_results:

        print("\nMutation rate:", summary["mutation_rate"])

        print(
            "Best distance:",
            round(summary["best_distance"], 2)
        )

        print(
            "Mean distance:",
            round(summary["mean_distance"], 2)
        )

        print(
            "Median distance:",
            round(summary["median_distance"], 2)
        )

        print(
            "Standard deviation:",
            round(summary["standard_deviation"], 2)
        )

        print(
            "Mean runtime:",
            round(summary["mean_runtime"], 4)
        )

    print("\nSelected mutation rate:",
          selected["mutation_rate"])


    # 5. INDIVIDUAL EXPERIMENT SAVE

    results_folder = Path("results")
    results_folder.mkdir(exist_ok=True)

    with open(
        results_folder / "ga_tuning_results.csv",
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
        results_folder / "ga_tuning_summary.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=summary_results[0].keys()
        )

        writer.writeheader()
        writer.writerows(summary_results)

    print("\nTuning results saved successfully.")


# 7. EXECUTE
if __name__ == "__main__":
    run_tuning()
