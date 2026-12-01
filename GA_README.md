
# GENETIC ALGORITHM - MEMBER 3

## 1. OVERVIEW

The Genetic Algorithm solves the 50-city Travelling
Salesperson Problem by searching for a shorter closed
tour using evolutionary search.

All core GA operators are implemented from scratch.

The algorithm reuses the shared distance calculation
and route validation functions from data_utils.py.

## 2. IMPLEMENTATION FILES

- src/ga.py
  Main Genetic Algorithm implementation.

- tests/test_ga.py
  Automated tests for the Genetic Algorithm.

- src/ga_tuning.py
  Mutation-rate parameter tuning.

- src/ga_visualization.py
  Route and convergence graph generation.

- src/ga_demo.py
  Worked crossover and mutation examples.

## 3. FINAL CONFIGURATION

| Parameter | Value |
|---|---|
| Population size | 100 |
| Elite size | 2 |
| Tournament size | 3 |
| Mutation rate | 0.30 |
| Crossover | Order crossover |
| Mutation | Swap mutation |
| Evaluation budget | 20000 |
| Final seeds | 0-29 |

## 4. HOW TO USE GA

Import the run_ga function from src.ga.

Example:

```python
from src.data_utils import load_cities, build_distance_matrix
from src.ga import run_ga

cities = load_cities("data/tsp50_cities.csv")
D = build_distance_matrix(cities)

result = run_ga(
    D,
    population_size=100,
    elite_size=2,
    tournament_size=3,
    mutation_rate=0.3,
    evaluation_budget=20000,
    seed=0
)

print(result["best_distance"])
```

## 5. RETURN VALUES

The run_ga function returns a dictionary containing:

- best_tour
- best_distance
- evaluations
- generations
- history
- seed
- population_size
- elite_size
- tournament_size
- mutation_rate
- evaluation_budget

The history contains:

- generation
- evaluations
- best_distance
- mean_distance
- population_size

History is recorded at initialization and after each
generation, including the final partial generation.

## 6. EVALUATION COUNTING

Every newly calculated tour distance consumes one
objective evaluation.

Initial population evaluations are included.

Stored elite distances are reused without consuming
additional evaluations.

Partial final generations are supported to ensure
the evaluation budget is not exceeded.

## 7. PARAMETER TUNING RESULTS

Two mutation rates were investigated using five
runs each and 5000 evaluations per run.

Tuning seeds: 100, 101, 102, 103, 104.

| Statistic | Rate 0.10 | Rate 0.30 |
|---|---:|---:|
| Best distance | 1177.95 | 1120.14 |
| Mean distance | 1228.45 | 1198.91 |
| Median distance | 1232.01 | 1175.66 |
| Standard deviation | 50.28 | 77.52 |
| Mean runtime (s) | 0.1951 | 0.1680 |

Mutation rate 0.30 was selected because it achieved
the lowest mean distance across the five tuning runs.

The 0.10 setting was more consistent but produced
a higher mean distance.

## 8. RUNNING COMMANDS

Run these commands from the main project directory.

Automated testing:

    python -m pytest tests/test_ga.py -v

All project tests:

    python -m pytest -q

Mutation-rate tuning:

    python -m src.ga_tuning

GA visualization:

    python -m src.ga_visualization

Operator demonstration:

    python -m src.ga_demo

## 9. GENERATED OUTPUTS

- results/ga_tuning_results.csv
- results/ga_tuning_summary.csv
- results/ga_convergence.png
- results/ga_history_seed0.csv
- results/route_ga_seed0.png
- results/ga_operator_example.txt

## 10. INTEGRATION NOTES

Routes use zero-based city indices from 0 to 49.

Displayed routes should be rotated to start at
index 0, representing City 1 (Central Depot).

The final experiments should use seeds 0-29 with
20000 objective evaluations per run.

Dataset loading, distance matrix construction and
plotting should be excluded from algorithm runtime.

The GA visualization uses seed 0 as a demonstration.
It is not necessarily the best route across all
30 final experimental runs.

For comparative convergence graphs, align GA and SA
using objective-evaluation checkpoints. GA history
currently records generation-level checkpoints.

## 11. LIMITATIONS

The Genetic Algorithm does not guarantee discovery
of the global optimal solution.

Performance depends on population diversity,
algorithm parameters and the evaluation budget.

Results should therefore be described as best-found
solutions rather than proven optimal solutions.
