# Member 3: Genetic Algorithm
import random

from src.data_utils import tour_length, is_valid_tour


# 1. POPULATION INITIALIZION (DIFF PART) not connected
def initialize_population(n, population_size, rng):
    population = []

    for _ in range(population_size):
        tour = list(range(n))
        rng.shuffle(tour)
        population.append(tour)

    return population



# 2. FITNESS EVALUATION (DIFF PART) not connected
def evaluate_population(population, D):
    distances = []

    for tour in population:
        distance = tour_length(tour, D)
        distances.append(distance)

    return distances  # result first test [2657.6107246122915, 2731.6221721607967, 2634.1867934527672, 2642.2235636876676]



# 3. TOURNAMENT SELECTION
def tournament_selection(population, distances, tournament_size, rng):

    # First step (Selecting random participants)
    participants =  rng.sample(
        range(len(population)), tournament_size
    )

    # Second (Set first participant as winner or parent)
    winner = participants[0]

    # Third (Compare participants)
    for participant in participants:
        if distances[participant] < distances[winner]:
            winner = participant

    # Fourth (Return a copy of the winning route)
    return population[winner].copy()



# 4. ORDER CROSSOVER
def order_crossover(parent1, parent2, rng):

    # First (Get number of cities)
    n = len(parent1)

    # Second (Random choose two crossover positions)
    start, end = sorted(rng.sample(range(n),2))

    # Third : Create an empty offspring
    offspring = [None] * n

    # Fourth : Copy segment Parent 1
    offspring[start:end + 1] =  parent1[start:end + 1]

    # Fifth : Check the reading order Parent 2
    parent2_order = parent2[end + 1:] + parent2[:end + 1]

    # Sixth : Collect cities that si not in offspring
    remaining_cities = []

    for city in parent2_order:
        if city not in offspring:
            remaining_cities.append(city)  

    # Seventh : Determine the next available position
    position = (end + 1) % n

    # Eight = Fill remains position at offspring
    for city in remaining_cities:
        offspring[position] = city
        position = (position + 1) % n

    # Nineth : Validate
    if not is_valid_tour(offspring,n):
        raise ValueError("Crossover produced and invalid tour")

    return offspring #DONE



# 5. SWAP MUTATION
def swap_mutation(offspring, mutation_rate, rng):

    # First (Create copy of offspring)
    mutated_tour = offspring.copy()

    # Second (Get number of cities)
    n = len(mutated_tour)

    # Third (Generate random probabi)
    probability = rng.random()

    # Fourth (Decide to apply mutation or nah)
    if probability < mutation_rate:

        # Fifth (Random select two positions)
        position1, position2 = rng.sample(range(n),2)

        # Sixth (Swap cities)
        temporary_city = mutated_tour[position1]
        mutated_tour[position1] = mutated_tour[position2]
        mutated_tour[position2] = temporary_city

    # Seventh (Validate the resulting route)
    if not is_valid_tour(mutated_tour, n):
        raise ValueError("Mutation produced an invalid tour")

    return mutated_tour #SETTLE



# 6. OFFSPRING EVALUATION
def evaluate_offspring(offspring, D):

    # First ( Get cities number)
    n = len(D)

    # Second (Validate offspring)
    if not is_valid_tour(offspring, n):
        raise ValueError("Cannot evaluate an invalid offspring")

    # Third (Calculate offspring distance)
    distance = tour_length(offspring, D)

    return distance #BOOM



# 7. ELITISM
def select_elites(population, distances, elite_size):

    # First (create list of route indices)
    indices = list(range(len(population)))

    # Second (Rank routes depending on distances)
    ranked_indices = sorted(
        indices, key=lambda i: distances[i]
    )

    # Third (Create storage for elite routes)
    elite_population = []
    elite_distances = []

    # Fourth (Select the best individuals)
    for i in range(elite_size):
        elite_index = ranked_indices[i]

        #Fifth (Preserve the route)
        elite_population.append(
            population[elite_index].copy()
        )

        # Sixth (Preserve the calculated disstance)
        elite_distances.append(
            distances[elite_index]
        )

    return elite_population, elite_distances



# 8. POPULATION REPLACEMENT (UPATED AFTER OFFSPRING)
def create_next_generation(population, distances, D, elite_size, tournament_size, mutation_rate, rng, offspring_limit=None):

    # First (Get the current population size)
    population_size = len(population)

    # Second (Preserve elite individuals)
    offspring_needed = population_size - elite_size

    # Third (Determine allowed offspring)
    if offspring_limit is None:
        offspring_limit = offspring_needed

    # Fourth (Validate offspring allowance)
    if offspring_limit < 0 or offspring_limit > offspring_needed:
        raise ValueError("Invalid offspring limit")

    # Fifth (Preserve elite individuals)
    new_population, new_distances = select_elites(
        population, distances, elite_size
    )

    # Sixth (Prepare offspring counter)
    offspring_created = 0

    # Seventh (Generate allowed offspring)
    while offspring_created < offspring_limit:

        # Select first parent
        parent1 = tournament_selection(
            population, distances, tournament_size, rng
        )

        # Second parent
        parent2 = tournament_selection(
            population, distances, tournament_size, rng
        )

        # Perform crossover
        offspring = order_crossover(parent1, parent2, rng)

        # Apply mutation
        offspring = swap_mutation(
            offspring, mutation_rate, rng
        )

        # Evaluate offspring
        offspring_distance = evaluate_offspring(offspring, D)

        # Store offspring
        new_population.append(offspring)

        # Store offspring distance
        new_distances.append(offspring_distance)

        # Update offspring counter
        offspring_created += 1

    return new_population, new_distances




# 9. BEST FOUND ROUTE TRACKING
def update_best_route(population, distances, best_tour, best_distance):

    # First (Find the shortest distance)
    current_best_distance = min(distances)

    # Second (Find the corresponding route index)
    current_best_index = distances.index(
        current_best_distance
    )

    # Third (Retrieve the corresponding route)
    current_best_tour = population[current_best_index]

    # Fourth (Compare the previous best)
    if current_best_distance < best_distance:

        # Fifth (Update the best record)
        best_tour = current_best_tour.copy()
        best_distance = current_best_distance

    return best_tour, best_distance



# 10. MEAN POPULATION DISTANCE
def calculate_mean_distance(distances):

    # First (Prepare for total distance)
    total_distance = 0

    # Second (Add all route distances)
    for distance in distances:
        total_distance += distance

    # Third (Get population size)
    population_size = len(distances)

    # Fourth (Calculate mean distance)
    mean_distance = total_distance / population_size

    return mean_distance



# 11. EVALUATION BUDGET CONTROL
def calculate_offspring_limit(population_size, elite_size, evaluations_used, evaluation_budget):

    # First (Calculate remaining evaluations)
    remaining_evaluations = evaluation_budget - evaluations_used

    # Second (Calculate offspring needed)
    offspring_needed = population_size - elite_size

    # Third (Check if the budget exceed or no)
    if remaining_evaluations <= 0:
        return 0 

    # Fourth (Determine how many offspring can be created)
    offspring_limit = min(offspring_needed, remaining_evaluations)

    return offspring_limit



# 13. CONVERGENCE HISTORY
def record_history(history, generation, evaluations_used, best_distance, distances):

    # First (Calculate the mean population distance)
    mean_distance = calculate_mean_distance(distances)

    # Second (Get current population size)
    population_size = len(distances)

    # Third (Prepare the generation record)
    record = {
        "generation": generation,
        "evaluations": evaluations_used,
        "best_distance": best_distance,
        "mean_distance": mean_distance,
        "population_size": population_size
    }

    # Fourth (Store the record in history)
    history.append(record)

    return history



# 14 . Genetic Algorithm Search Loop
def run_ga(D, population_size=100, elite_size=2, tournament_size=3, mutation_rate=0.2, evaluation_budget=20000, seed=0):

    # First (Get the number of cities)
    n = len(D)

    # Second (Validate algorithm settings)
    if n < 2:
        raise ValueError("At least two cities are required")
    if population_size < 2:
        raise ValueError("Population size must be at least 2")
    if not 1 <= elite_size < population_size:
        raise ValueError("Invalid elite size")
    if not 1 <= tournament_size <= population_size:
        raise ValueError("Invalid tournament size")
    if not 0 <= mutation_rate <= 1:
        raise ValueError("Invalid mutation rate")
    if evaluation_budget < population_size:
        raise ValueError("Budget is too small for initial population")

    # Third (Create seeded random generator)
    rng = random.Random(seed)

    # Fourth (Initialize the population)
    population = initialize_population(
        n, population_size, rng
    )

    # Fifth (Evaluate the initial population)
    distances = evaluate_population(population, D)

    # Sixth (Initialize counters)
    evaluations_used = len(population)
    generation = 0

    # Seventh (Prepare the best found record)
    best_tour = None
    best_distance = float("inf")

    # Eighth (Find the initial best route)
    best_tour, best_distance = update_best_route(
        population, distances, best_tour, best_distance
    )

    #Nineth (Prepare convergence history)
    history = []

    #Tenth (Record the initial population)
    record_history(
        history, generation, evaluations_used, best_distance, distances
    )

    # Elevent (Main search loop)
    while evaluations_used < evaluation_budget:

        # Calclutae the allowed number offspring
        offspring_limit = calculate_offspring_limit(
            population_size, elite_size, evaluations_used, evaluation_budget
        )

        # Stop if no evaluations are avaialble
        if offspring_limit == 0:
            break

        # Create next generation
        population, distances = create_next_generation(
            population, distances, D, elite_size, tournament_size, mutation_rate, rng, offspring_limit
        )

        # Update objective-evaluation counter
        evaluations_used += offspring_limit

        # Update generation counter
        generation += 1

        # Update the best found route
        best_tour, best_distance = update_best_route(
            population, distances, best_tour, best_distance
        )

        # Record the latest search
        record_history(
            history, generation, evaluations_used, best_distance, distances
        )

    # Twelfth (Validate final best route)
    if not is_valid_tour(best_tour, n):
        raise ValueError("GA returned an invalid best route")

    #Thirteenth (Prepare the final results)
    results = {
        "best_tour": best_tour,
        "best_distance": best_distance,
        "evaluations": evaluations_used,
        "generations": generation,
        "history":history,
        "seed": seed,
        "population_size": population_size,
        "elite_size": elite_size,
        "tournament_size": tournament_size,
        "mutation_rate": mutation_rate,
        "evaluation_budget": evaluation_budget
    }

    return results




