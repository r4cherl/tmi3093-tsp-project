
# Member 2: Simulated Annealing Demonstration
# Demonstrates an accepted worsening move in SA.

from src.data_utils import (
    load_cities,
    build_distance_matrix,
    tour_length,
    is_valid_tour
)

from src.sa import simulated_annealing


def main():

    print("=" * 60)
    print("SIMULATED ANNEALING DEMONSTRATION")
    print("=" * 60)

    # Load the 50-city dataset
    cities = load_cities("data/tsp50_cities.csv")
    D = build_distance_matrix(cities)

    # Run Simulated Annealing
    best_route, best_distance, history = simulated_annealing(
        D,
        n=50,
        initial_temperature=100.0,
        cooling_rate=0.999,
        max_evaluations=20000,
        seed=42
    )

    print("\nSA execution completed.")
    print("Number of evaluations:", len(history))
    print("Best distance found:", round(best_distance, 2), "km")
    print("Best route is valid:", is_valid_tour(best_route, n=50))

    # Find an accepted worsening move
    print("\n" + "=" * 60)
    print("SEARCHING FOR AN ACCEPTED WORSENING MOVE")
    print("=" * 60)

    found = False

    for i in range(1, len(history)):

        record = history[i]

        if record["accepted"] and record["delta"] > 0:

            previous_distance = history[i - 1]["current_distance"]

            candidate_distance = record["candidate_distance"]
            temperature = record["temperature"]
            probability = record["acceptance_probability"]
            random_draw = record["random_draw"]

            print("\nAccepted worsening move found!")

            print("Evaluation:", record["evaluations"])
            print("Previous current distance:",
                  round(previous_distance, 2), "km")

            print("Candidate distance:",
                  round(candidate_distance, 2), "km")

            print("Distance increase:",
                  round(record["delta"], 2), "km")

            print("Temperature:",
                  round(temperature, 4))

            print("Acceptance probability:",
                  round(probability, 6))

            print("Random number:",
                  round(random_draw, 6))

            print("Accepted:", record["accepted"])

            print("\nExplanation:")
            print(
                "The candidate route was worse than the current route, "
                "but SA accepted it because the random number was "
                "smaller than the acceptance probability."
            )

            found = True
            break

    if not found:
        print("\nNo accepted worsening move was found in this run.")
        print("Try another random seed.")

    print("\n" + "=" * 60)
    print("DEMONSTRATION FINISHED")
    print("=" * 60)


if __name__ == "__main__":
    main()
