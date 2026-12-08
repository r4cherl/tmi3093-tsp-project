
import random
import numpy as np

from src.sa import (
    random_initial_tour,
    generate_neighbour,
    accept_candidate,
    cool_temperature,
    simulated_annealing,
)

from src.data_utils import is_valid_tour


# --------------------------------------------------
# 1. Test random initial tour
# --------------------------------------------------

def test_random_initial_tour_is_valid():
    tour = random_initial_tour(n=50, seed=42)

    assert is_valid_tour(tour, n=50)


def test_random_initial_tour_is_reproducible():
    tour1 = random_initial_tour(n=50, seed=42)
    tour2 = random_initial_tour(n=50, seed=42)

    assert tour1 == tour2


# --------------------------------------------------
# 2. Test neighbourhood generation
# --------------------------------------------------

def test_generate_neighbour_is_valid():
    tour = random_initial_tour(n=50, seed=42)
    rng = random.Random(100)

    neighbour = generate_neighbour(tour, rng)

    assert is_valid_tour(neighbour, n=50)


def test_generate_neighbour_changes_tour():
    tour = random_initial_tour(n=50, seed=42)
    rng = random.Random(100)

    neighbour = generate_neighbour(tour, rng)

    assert neighbour != tour


# --------------------------------------------------
# 3. Test acceptance rule
# --------------------------------------------------

def test_accept_better_candidate():
    rng = random.Random(42)

    accepted, probability, draw = accept_candidate(
        delta=-10,
        temperature=100,
        rng=rng
    )

    assert accepted is True
    assert probability == 1.0
    assert draw is None


def test_accept_equal_candidate():
    rng = random.Random(42)

    accepted, probability, draw = accept_candidate(
        delta=0,
        temperature=100,
        rng=rng
    )

    assert accepted is True
    assert probability == 1.0
    assert draw is None


# --------------------------------------------------
# 4. Test cooling schedule
# --------------------------------------------------

def test_cooling_reduces_temperature():
    temperature = cool_temperature(100, 0.999)

    assert temperature == 99.9
    assert temperature < 100


# --------------------------------------------------
# 5. Helper function for SA algorithm tests
# --------------------------------------------------

def create_test_distance_matrix():
    """Create a symmetric distance matrix for 50 cities."""

    rng = np.random.default_rng(42)
    coordinates = rng.random((50, 2)) * 100

    differences = coordinates[:, None, :] - coordinates[None, :, :]
    D = np.sqrt((differences ** 2).sum(axis=2))

    return D


# --------------------------------------------------
# 6. Test complete SA algorithm
# --------------------------------------------------

def test_sa_returns_valid_best_route():
    D = create_test_distance_matrix()

    best_route, best_distance, history = simulated_annealing(
        D,
        n=50,
        initial_temperature=100,
        cooling_rate=0.999,
        max_evaluations=100,
        seed=42
    )

    assert is_valid_tour(best_route, n=50)
    assert best_distance > 0


def test_sa_respects_evaluation_budget():
    D = create_test_distance_matrix()
    budget = 100

    best_route, best_distance, history = simulated_annealing(
        D,
        n=50,
        initial_temperature=100,
        cooling_rate=0.999,
        max_evaluations=budget,
        seed=42
    )

    assert len(history) == budget
    assert history[-1]["evaluations"] == budget


def test_sa_is_reproducible():
    D = create_test_distance_matrix()

    result1 = simulated_annealing(
        D,
        n=50,
        initial_temperature=100,
        cooling_rate=0.999,
        max_evaluations=100,
        seed=42
    )

    result2 = simulated_annealing(
        D,
        n=50,
        initial_temperature=100,
        cooling_rate=0.999,
        max_evaluations=100,
        seed=42
    )

    assert result1[0] == result2[0]
    assert result1[1] == result2[1]


def test_sa_best_distance_never_increases():
    D = create_test_distance_matrix()

    best_route, best_distance, history = simulated_annealing(
        D,
        n=50,
        initial_temperature=100,
        cooling_rate=0.999,
        max_evaluations=100,
        seed=42
    )

    best_distances = [
        record["best_distance"] for record in history
    ]

    for i in range(1, len(best_distances)):
        assert best_distances[i] <= best_distances[i - 1]
