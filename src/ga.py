# Member 3: Genetic Algorithm
import random

from src.data_utils import tour_length, is_valid_tour


# 1. Population Initialization (DIFF PART) not connected
def initialize_population(n, population_size, rng):
    population = []

    for _ in range(population_size):
        tour = list(range(n))
        rng.shuffle(tour)
        population.append(tour)

    return population



# 2. Fitness Evaluation (DIFF PART) not connected
def evaluate_population(population, D):
    distances = []

    for tour in population:
        distance = tour_length(tour, D)
        distances.append(distance)

    return distances  # result first test [2657.6107246122915, 2731.6221721607967, 2634.1867934527672, 2642.2235636876676]



# 3. Tournament Selection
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



# 4. Order Crossover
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



# 5. Swap Muutation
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



# 7. Elitism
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



# 8. POPULATION REPLACEMENT
def create_next_generation(population, distances, D, elite_size, tournament_size, mutation_rate, rng):

    # First (Get the current population size)
    population_size = len(population)

    # Second (Preserve elite individuals)
    new_population, new_distances = select_elites(
        population, distances, elite_size
    )

    # Third (Generate offspring until population full)
    while len(new_population) < population_size:

        # Fourth (Select the first parent)
        parent1 = tournament_selection(
            population, distances, tournament_size, rng
        )

        # Fifth (Select the second parent)
        parent2 = tournament_selection(
            population, distances, tournament_size, rng
        )

        # Sixth (Perform order corssover)
        offspring = order_crossover(parent1, parent2, rng)

        # Seventh (Apply mutation)
        offspring = swap_mutation(
            offspring, mutation_rate, rng
        )

        # Eight (Evaluate the new offspring)
        offspring_distance = evaluate_offspring(offspring, D)

        # Nineth (Add offspring to new application)
        new_population.append(offspring)

        # Tenth (Store offspring distance)
        new_distances.append(offspring_distance)

    return new_population, new_distances

