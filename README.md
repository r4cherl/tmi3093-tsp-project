# TMI3093 Group Project (Group 13): 50-City TSP with SA and GA 
**Repository Link :** https://github.com/r4cherl/tmi3093-tsp-project

A symmetric 50-city Travelling Salesperson Problem (TSP) solved with two algorithms implemented from scratch in Python:

1. Simulated Annealing (SA)
2. Evolutionary search, implemented as a Genetic Algorithm (GA)

SDG 9: Industry, Innovation and Infrastructure.

The objective is to find a short tour that visits every city exactly once and returns to the starting city. Results are reported as **best-found routes**. No global optimum has been proven.

## Requirements

Python 3.10 or newer. Only the libraries permitted by the brief are used: NumPy, pandas, Matplotlib and pytest.

    pip install -r requirements.txt

## Project structure

    data/tsp50_cities.csv        supplied 50-city dataset (unchanged)
    src/
      data_utils.py              CSV loading, distance matrix, tour length, route validation
      baselines.py               random tour (seeded) and nearest-neighbor tour
      plotting.py                city map and route plots
      sa.py                      Simulated Annealing
      sa_demo.py                 accepted worsening-move example
      sa_visualisation.py        SA route, convergence and temperature plots
      ga.py                      Genetic Algorithm
      ga_tuning.py               GA mutation-rate tuning
      ga_visualization.py        GA route and convergence plots
      ga_demo.py                 worked crossover and mutation example
      experiments.py             tuning, final runs and summary statistics
      experiment_plots.py        comparative convergence plot and box plot
    tests/
      test_data.py               12 tests: data, validation, baselines
      test_sa.py                 11 tests: Simulated Annealing
      test_ga.py                 18 tests: Genetic Algorithm
    results/                     plots, CSV results, saved tours, convergence histories
    make_plots.py                city map and baseline route plots
    GA_README.md                 detailed notes on the GA implementation
    requirements.txt             dependency list

## Conventions

- A tour is a list of **0-based city indices (0 to 49)**. City ID = index + 1, used only for display.
- Tour length **includes the closing edge** from the last city back to the first.
- Distances keep full floating-point precision. Rounding is for display only.
- Distances are compared with a tolerance, never with `==`.
- A tour may be rotated to start at City 1 for display without changing its length.
- Every random process uses an explicit seed. Tuning seeds are 100 to 104. Final-experiment seeds are 0 to 29.

## How to run

### 1. Tests

    python -m pytest -v

41 tests (12 data, 11 SA, 18 GA) should pass.

### 2. Data checks and baselines

    python make_plots.py

### 3. Simulated Annealing

    python -m src.sa_demo              # accepted worsening-move example
    python -m src.sa_visualisation     # SA best route, convergence and temperature plots

### 4. Genetic Algorithm

    python -m src.ga_tuning            # mutation-rate tuning
    python -m src.ga_visualization     # GA route and convergence plots
    python -m src.ga_demo              # worked crossover and mutation example


### 5. Experiments and comparison

Run these in order.

    python -m src.experiments tune ga --values 0.1 0.3
    python -m src.experiments tune sa --param cooling_rate --values 0.999 0.9995
    python -m src.experiments final ga
    python -m src.experiments final sa
    python -m src.experiments summary
    python -m src.experiment_plots

## Experimental setup

| Item | Setting |
|---|---|
| Tuning | 2 settings per algorithm, 5 runs each, 5,000 evaluations per run, seeds 100 to 104 |
| Final experiments | 30 independent runs per algorithm, 20,000 evaluations per run, seeds 0 to 29 |
| Initialization | Random, for both algorithms |
| Evaluation counting | Every newly calculated tour distance counts, including the SA initial tour and the GA initial population. Reused stored fitness values do not count. A final GA generation may be partial so the budget is never exceeded. |
| Timing | Starts just before algorithm initialization and stops when it returns. Data loading, matrix construction and plotting are excluded. |
| Convergence | Compared against objective evaluations, not SA iterations versus GA generations |

### Final configurations

| Algorithm | Parameters |
|---|---|
| SA | Initial temperature 100, cooling rate 0.999, segment-reversal neighborhood, 20,000 evaluations |
| GA | Population 100, elite size 2, tournament size 3, order crossover, swap mutation, mutation rate 0.30, 20,000 evaluations |

### Tuning results (5 runs each, 5,000 evaluations)

| Algorithm | Setting | Mean best distance (km) |
|---|---|---:|
| SA | cooling rate 0.999 (selected) | 777.81 |
| SA | cooling rate 0.9995 | 1096.02 |
| GA | mutation rate 0.10 | 1228.45 |
| GA | mutation rate 0.30 (selected) | 1198.91 |

## Results

Baselines:

| Baseline | Distance |
|---|---:|
| Random tour (seed 0) | 2657.61 km |
| Nearest neighbor from City 1 (ties to the smaller city ID) | 865.57 km |

Final 30-run comparison (`results/final_summary.csv`):

| | SA | GA |
|---|---:|---:|
| Best found (km) | 697.91 | 772.96 |
| Mean (km) | 732.83 | 841.56 |
| Median (km) | 731.24 | 827.27 |
| Standard deviation, sample (km) | 19.98 | 49.11 |
| Mean runtime (s) | 0.23 | 0.76 |
| Evaluations per run | 20,000 | 20,000 |
| Mean improvement over nearest neighbor | 15.34% | 2.77% |

Improvement (%) = (L_NN - L_best) / L_NN x 100, with L_NN = 865.57 km. 

## Limitations

- Only one 50-city dataset was used, which means only one parameter per algorithm was tuned, and no significance test was carried out
- The tuning used 5000 evaluations, but the final runs used 20,000. Thus, with the chosen cooling rate, about 65% of the final budget was spent at temperatures below 0.1
- The GA used basic operators without the local search, and its population size, elite size, and tournament size were not tuned. 


