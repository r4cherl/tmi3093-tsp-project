# GENETIC ALGORITHM TESTS

import random
import numpy as np
import pytest

import src.ga as ga

from src.data_utils import tour_length, is_valid_tour

# Prepare a small distance matrix for testing
D = np.array([
    [0, 4, 5, 3],
    [4, 0, 3, 5],
    [5, 3, 0, 4],
    [3, 5, 4, 0]
], dtype=float)

# 1. TEST POPULATION INITIALIZATION
def test_population_initialization():

    rng = random.Random(0)
    population = ga.initialize_population(50, 10, rng)

    assert len(population) == 10

    for tour in population:
        assert is_valid_tour(tour, 50)


# 2. TEST FITNESS EVALUATION
def test_fitness_evaluation():

    population = [
        [0, 1, 2, 3],
        [0, 2, 1, 3]
    ]

    distances = ga.evaluate_population(population, D)

    assert distances == [14, 16]


 # 3. TEST TOURNAMENT SELECTION
def test_tournament_selection():

    rng = random.Random(0)

    population = [
        [0, 2, 1, 3],
        [0, 1, 2, 3],
        [0, 3, 1, 2]
    ]

    distances = [16, 14, 16]

    winner = ga.tournament_selection(
        population, distances, 3, rng
    )

    assert winner == [0, 1, 2, 3]


# 4. TEST ORDER CROSSOVER
def test_order_crossover():

    rng = random.Random(0)

    parent1 = list(range(50))
    parent2 = parent1.copy()

    rng.shuffle(parent2)

    # Test multiple crossover operations
    for _ in range(100):

        offspring = ga.order_crossover(
            parent1, parent2, rng
        )

        assert is_valid_tour(offspring, 50)


# 5. TEST FORCED MUTATION
def test_mutation_enabled():

    rng = random.Random(0)

    offspring = [0, 1, 2, 3]
    original = offspring.copy()

    mutated = ga.swap_mutation(
        offspring, 1.0, rng
    )

    assert mutated != original
    assert offspring == original
    assert is_valid_tour(mutated, 4)

    changed_positions = 0

    for i in range(len(original)):
        if original[i] != mutated[i]:
            changed_positions += 1

    assert changed_positions == 2


# 6. TEST DISABLED MUTATION
def test_mutation_disabled():

    rng = random.Random(0)
    offspring = [0, 1, 2, 3]

    mutated = ga.swap_mutation(
        offspring, 0.0, rng
    )

    assert mutated == offspring


# 7. TEST OFFSPRING MUTATION
def test_offspring_evaluation():

    offspring = [0, 1, 2, 3]

    distance = ga.evaluate_offspring(offspring, D)

    assert distance == 14


# 8. TEST ELITISM
def test_elitism():

    population = [
        [0, 2, 1, 3],
        [0, 1, 2, 3],
        [0, 3, 1, 2],
        [0, 3, 2, 1]
    ]

    distances = [16, 14, 16, 14]

    elites, scores = ga.select_elites(
        population, distances, 2
    )

    assert len(elites) == 2
    assert scores == [14, 14]

    assert elites == [
        [0, 1, 2, 3],
        [0, 3, 2, 1]
    ]


# 9. TEST POPULATION REPLACMENT
def test_population_replacement():

    rng = random.Random(0)

    population = ga.initialize_population(4, 10, rng)
    distances = ga.evaluate_population(population, D)

    new_population, new_distances = (
        ga.create_next_generation(
            population, distances, D,
            2, 3, 0.2, rng
        )
    )

    assert len(new_population) == 10
    assert len(new_distances) == 10
    assert min(new_distances) <= min(distances)

    for tour in new_population:
        assert is_valid_tour(tour, 4)


# 10. TEST BEST FOUND ROUTE TRACKING
def test_best_route_tracking():

    population = [[0, 1, 2, 3], [0, 2, 1, 3]]
    distances = [14, 16]

    best_tour, best_distance = ga.update_best_route(
        population, distances,
        [0, 2, 1, 3], 16
    )

    assert best_tour == [0, 1, 2, 3]
    assert best_distance == 14

    # Check that a worse population cannot overwrite the record
    best_tour, best_distance = ga.update_best_route(
        [[0, 2, 1, 3]], [16],
        best_tour, best_distance
    )

    assert best_distance == 14


# 11. TEST MEAN PDISTANCE
def test_mean_distance():

    distances = [800, 1200, 1500, 1400, 1100]

    assert ga.calculate_mean_distance(distances) == 1200


# 12. TEST EVALUATION BUDGET CONTROL
def test_offspring_limit():

    assert ga.calculate_offspring_limit(
        10, 2, 10, 30
    ) == 8

    assert ga.calculate_offspring_limit(
        10, 2, 26, 30
    ) == 4

    assert ga.calculate_offspring_limit(
        10, 2, 30, 30
    ) == 0


# 13. TEST PARTIAL FINAL GENERATION
def test_partial_generation():

    rng = random.Random(0)

    population = ga.initialize_population(4, 10, rng)
    distances = ga.evaluate_population(population, D)

    new_population, new_distances = (
        ga.create_next_generation(
            population, distances, D,
            2, 3, 0.2, rng, 4
        )
    )

    assert len(new_population) == 6
    assert len(new_distances) == 6

    for tour in new_population:
        assert is_valid_tour(tour, 4)


# 14. TEST CONVERGENCE HISTORY
def test_convergence_history():

    history = []

    ga.record_history(
        history, 0, 4, 800,
        [800, 1000, 1200, 1400]
    )

    ga.record_history(
        history, 1, 7, 750,
        [750, 800, 900, 950]
    )

    assert len(history) == 2
    assert history[0]["mean_distance"] == 1100
    assert history[1]["mean_distance"] == 850
    assert history[1]["evaluations"] == 7
    assert history[1]["best_distance"] == 750
    assert history[1]["generation"] == 1


# 15. TEST RANDOM SEED REPRODUCIBILITY
def test_reproducibility():

    result1 = ga.run_ga(
        D, population_size=10,
        evaluation_budget=100, seed=0
    )

    result2 = ga.run_ga(
        D, population_size=10,
        evaluation_budget=100, seed=0
    )

    assert result1["best_tour"] == result2["best_tour"]
    assert result1["best_distance"] == result2["best_distance"]
    assert result1["history"] == result2["history"]


# 16. TEST EVALUATION BUDGET COUNTING
def test_evaluation_budget(monkeypatch):

    actual_evaluations = 0
    original_tour_length = ga.tour_length

    # Count every actual distance calculation
    def counted_tour_length(tour, matrix):

        nonlocal actual_evaluations
        actual_evaluations += 1

        return original_tour_length(tour, matrix)

    monkeypatch.setattr(
        ga, "tour_length", counted_tour_length
    )

    result = ga.run_ga(
        D, population_size=10,
        elite_size=2,
        evaluation_budget=100, seed=0
    )

    assert result["evaluations"] == 100
    assert actual_evaluations == 100
    assert result["generations"] == 12
    assert result["history"][-1]["population_size"] == 4


# 17. TEST BEST DITANCE HISTORY
def test_best_distance_history():

    result = ga.run_ga(
        D, population_size=10,
        evaluation_budget=100, seed=0
    )

    history = result["history"]

    for i in range(1, len(history)):

        previous = history[i - 1]["best_distance"]
        current = history[i]["best_distance"]

        assert current <= previous

    assert history[-1]["evaluations"] == 100


# 18. TEST FINAL ROUTE
def test_final_route():

    result = ga.run_ga(
        D, population_size=10,
        evaluation_budget=100, seed=0
    )

    best_tour = result["best_tour"]
    best_distance = result["best_distance"]

    assert is_valid_tour(best_tour, 4)

    calculated_distance = tour_length(best_tour, D)

    assert best_distance == pytest.approx(
        calculated_distance
    )  


    #SETTTTTTTTTTTTTTEEEEEEELLLLLLLLLLLLEEEEEEEEEEEE 