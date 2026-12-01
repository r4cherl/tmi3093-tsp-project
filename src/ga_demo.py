#GA Operator Demonstration

import random

from pathlib import Path

from src.data_utils import (
    load_cities,
    build_distance_matrix,
    is_valid_tour
)

from src.ga import (
    initialize_population,
    evaluate_population,
    tournament_selection,
    order_crossover,
    swap_mutation,
    evaluate_offspring
)


# 1. Convert Python indices into actual city IDs
def display_city_ids(tour):

    city_ids = []

    for city in tour:
        city_ids.append(city + 1)

    return city_ids


# 2. Generate operator evidence
def generate_operator_example():

    # First (Prepare dataset)
    cities = load_cities("data/tsp50_cities.csv")
    D = build_distance_matrix(cities)

    n = len(D)

    # Second (Prepare final GA settings)
    seed = 0
    population_size = 100
    tournament_size = 3
    elite_size = 2
    mutation_rate = 0.3

    rng = random.Random(seed)

    # Third (Initialize and evaluate population)
    population = initialize_population(
        n, population_size, rng
    )

    distances = evaluate_population(population, D)

    # Fourth (Reproduce the first generation)
    for offspring_number in range(
        1, population_size - elite_size + 1
    ):

        # Select parents
        parent1 = tournament_selection(
            population, distances, tournament_size, rng
        )

        parent2 = tournament_selection(
            population, distances, tournament_size, rng
        )

        # Inspect the upcoming crossover positions
        preview_rng = random.Random()
        preview_rng.setstate(rng.getstate())

        start, end = sorted(
            preview_rng.sample(range(n), 2)
        )

        # Perform actual crossover
        offspring = order_crossover(
            parent1, parent2, rng
        )

        # Inspect the upcoming mutation decision
        preview_rng.setstate(rng.getstate())

        probability = preview_rng.random()

        # Determine mutation positions if applicable
        if probability < mutation_rate:

            position1, position2 = preview_rng.sample(
                range(n), 2
            )

        # Perform actual mutation
        mutated = swap_mutation(
            offspring, mutation_rate, rng
        )

        # Evaluate the resulting offspring
        final_distance = evaluate_offspring(mutated, D)

        # Find an offspring where mutation occurred
        if probability < mutation_rate:
            break

    else:
        raise ValueError(
            "No mutation occurred in the first generation"
        )


    # 3. Prepare crossover evidence

    inherited_segment = parent1[start:end + 1]

    parent2_order = (
        parent2[end + 1:] + parent2[:end + 1]
    )

    remaining_cities = []

    for city in parent2_order:

        if city not in inherited_segment:
            remaining_cities.append(city)


    # 4. Prepare mutation evidence

    city1 = offspring[position1]
    city2 = offspring[position2]

    before_distance = evaluate_offspring(offspring, D)


    # 5. Create demonstration report

    lines = [
        "===== GENETIC ALGORITHM OPERATOR EXAMPLE =====",
        f"Seed: {seed}",
        "Generation: 1",
        f"Offspring number: {offspring_number}",
        f"Population size: {population_size}",
        "",
        "===== ORDER CROSSOVER =====",
        f"Parent 1: {display_city_ids(parent1)}",
        f"Parent 2: {display_city_ids(parent2)}",
        f"Crossover positions (0-based): {start}, {end}",
        f"Inherited segment: {display_city_ids(inherited_segment)}",
        f"Remaining cities: {display_city_ids(remaining_cities)}",
        f"Offspring: {display_city_ids(offspring)}",
        f"Valid offspring: {is_valid_tour(offspring, n)}",
        "",
        "===== SWAP MUTATION =====",
        f"Mutation rate: {mutation_rate}",
        f"Random probability: {probability:.6f}",
        "Mutation applied: True",
        f"Swap positions (0-based): {position1}, {position2}",
        f"Cities exchanged: {city1 + 1}, {city2 + 1}",
        f"Before mutation: {display_city_ids(offspring)}",
        f"After mutation: {display_city_ids(mutated)}",
        f"Valid mutated route: {is_valid_tour(mutated, n)}",
        f"Distance before mutation: {before_distance:.2f} km",
        f"Distance after mutation: {final_distance:.2f} km",
        f"Distance change: {final_distance - before_distance:.2f} km"
    ]

    report = "\n".join(lines)


    # 6. Save evidence

    results_folder = Path("results")
    results_folder.mkdir(exist_ok=True)

    output_path = (
        results_folder / "ga_operator_example.txt"
    )

    output_path.write_text(report, encoding="utf-8")

    print(report)

    print("\nEvidence saved:", output_path)


# 7. Execute demonstration
if __name__ == "__main__":
    generate_operator_example()
