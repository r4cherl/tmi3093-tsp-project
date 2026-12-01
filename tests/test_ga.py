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