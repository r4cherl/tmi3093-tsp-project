# Member 2: Simulated Annealing

import random
import math

from src.data_utils import (
    is_valid_tour, 
    load_cities, 
    build_distance_matrix, 
    tour_length
)


def random_initial_tour(n=50, seed=None):

    rng = random.Random(seed)
    tour = list(range(n))
    rng.shuffle(tour)

    return tour


def generate_neighbour(tour, rng):
    candidate = tour.copy()

    i, j = sorted(rng.sample(range(len(tour)), 2))

    candidate[i:j+1] = reversed(candidate[i:j+1])

    return candidate


def accept_candidate(delta, temperature, rng):

    if delta <= 0:
        return True, 1.0, None

    if temperature <=0:
        raise ValueError("Temperature must be greater than zero")

    probability = math.exp(-delta/temperature)

    random_draw = rng.random()

    accepted = random_draw < probability

    return accepted, probability, random_draw


def cool_temperature(temperature, alpha):

    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero")

    if not 0 < alpha < 1:
        raise ValueError("Cooling rate must be between 0 and 1")

    new_temperature = temperature * alpha

    return new_temperature


def simulated_annealing(
    D,
    n=50,
    initial_temperature=100.0,
    cooling_rate=0.9995,
    max_evaluations=5000,
    seed=None
):

    if initial_temperature <= 0:
        raise ValueError("Initial temperature must be positive")

    if not 0 < cooling_rate < 1:
        raise ValueError("Cooling rate must be between 0 and 1")

    if max_evaluations < 1:
        raise ValueError("Evaluation budget must be at least 1")

    current_route = random_initial_tour(n=n, seed=seed)

    move_seed = None if seed is None else seed + 1
    rng = random.Random(move_seed)

    current_distance = tour_length(current_route, D)

    best_route = current_route.copy()
    best_distance = current_distance

    evaluations = 1

    temperature = initial_temperature

    history = [{
        "evaluations": evaluations,
        "current_distance": current_distance,
        "best_distance": best_distance,
        "temperature": temperature,
        "delta": 0,
        "accepted": True,
        "acceptance_probability": 1.0,
        "random_draw": None
    }]

#Simulated Annealing Loop

    while evaluations < max_evaluations:

        candidate = generate_neighbour(current_route, rng)

        candidate_distance = tour_length(candidate, D)

        evaluations += 1

        delta = candidate_distance - current_distance

        accepted, probability, random_draw = accept_candidate(
        delta, temperature, rng
    )

        if accepted:
            current_route = candidate
            current_distance = candidate_distance

        if candidate_distance < best_distance:
            best_route = candidate.copy()
            best_distance = candidate_distance

        history.append({
        "evaluations": evaluations,
        "candidate_distance": candidate_distance,
        "current_distance": current_distance,
        "best_distance": best_distance,
        "temperature": temperature,
        "delta": delta,
        "accepted": accepted,
        "acceptance_probability": probability,
        "random_draw": random_draw
    })

        temperature = cool_temperature(temperature, cooling_rate)

    return best_route, best_distance, history

if __name__=="__main__":

    route = random_initial_tour(n=50, seed=42)

    rng = random.Random(42)

    neighbour = generate_neighbour(route, rng)

    print("Original route:")
    print(route)
    print("Number of cities:", len(route))
    print("Is the route valid?", is_valid_tour(route))

    cities = load_cities("data/tsp50_cities.csv")
    D = build_distance_matrix(cities)

    print("\nNeighbour route:")
    print(neighbour)
    print("Is neighbour valid?", is_valid_tour(neighbour))

    original_distance = tour_length(route, D)
    neighbour_distance = tour_length(neighbour, D)

    print("\nOriginal route distance:", original_distance)
    print("Neighbour route distance:", neighbour_distance)

    print("\nTesting acceptance rule:")

    test_rng = random.Random(7)

    accepted, probability, random_draw = accept_candidate(
        delta=20,
        temperature=100,
        rng=test_rng
    )

    print("Distance increase:", 20)
    print("Temperature:", 100)
    print("Acceptance probability:", probability)
    print("Random number:", random_draw)
    print("Accepted:", accepted)
    
    print("\nTesting cooling schedule:")

    temperature = 100
    alpha =0.9

    for iteration in range(5):
        print("Iteration:", iteration, "Temperature:", temperature)
        temperature = cool_temperature(temperature, alpha)

    print("\nTesting Complete Simulated Annealing:")

    best_route, best_distance, history = simulated_annealing(

        D,
        n=50,
        initial_temperature=100.0,
        cooling_rate=0.9995,
        max_evaluations=20000,
        seed=42
    )

    print("Best route:", best_route)
    print("Best distance:", best_distance)
    print("Is best route valid?", is_valid_tour(best_route))
    print("Number of history records:", len(history))
    print("Final evaluation count:", history[-1]["evaluations"])






