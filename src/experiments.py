# Experiment runner (Member 4).

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from src.data_utils import (
    load_cities,
    build_distance_matrix,
    tour_length,
    is_valid_tour,
)
from src.baselines import nearest_neighbor_tour


# Experiment settings

DATA_PATH = "data/tsp50_cities.csv"
RESULTS_DIR = Path("results")

TUNING_SEEDS = [100, 101, 102, 103, 104]
TUNING_BUDGET = 5000
FINAL_SEEDS = list(range(30))  # 0-29
FINAL_BUDGET = 20000

# Final parameter settings. GA_README.md
GA_FINAL_PARAMS = {
    "population_size": 100,
    "elite_size": 2,
    "tournament_size": 3,
    "mutation_rate": 0.30,
}

# SA values
SA_FINAL_PARAMS = {
    "initial_temperature": 100.0,
    "cooling_rate": 0.999,
}

# Common evaluation checkpoints used for convergence curves
CHECKPOINT_STEP = 100


# Adapters
def ga_adapter(D, seed, budget, params):
    from src.ga import run_ga

    return run_ga(D, evaluation_budget=budget, seed=seed, **params)


def sa_adapter(D, seed, budget, params):
    from src.sa import simulated_annealing

    best_route, best_distance, history = simulated_annealing(
        D, n=len(D), max_evaluations=budget, seed=seed, **params
    )
    return {
        "best_tour": best_route,
        "best_distance": best_distance,
        "evaluations": history[-1]["evaluations"],
        "history": history,
    }


ADAPTERS = {"ga": ga_adapter, "sa": sa_adapter}


# Helpers
def load_problem():
    cities = load_cities(DATA_PATH)
    D = build_distance_matrix(cities)
    nn = nearest_neighbor_tour(D, 0)
    if isinstance(nn, tuple):  # in case the function returns (tour, length)
        nn = nn[0]
    return D, float(tour_length(nn, D))


def history_to_checkpoints(history, budget, step=CHECKPOINT_STEP):
    points = []
    for h in history:
        if isinstance(h, dict):
            points.append((int(h["evaluations"]), float(h["best_distance"])))
        else:
            points.append((int(h[0]), float(h[1])))
    points.sort()

    curve, idx, last = [], 0, None
    for cp in range(step, budget + 1, step):
        while idx < len(points) and points[idx][0] <= cp:
            last = points[idx][1]
            idx += 1
        curve.append(last)  # None if nothing recorded yet
    return curve


def run_one(algo, D, L_nn, seed, budget, params):
    fn = ADAPTERS[algo]

    start = time.perf_counter()  # timing starts right before the algorithm
    result = fn(D, seed, budget, params)
    runtime = time.perf_counter() - start  # and stops when it returns

    evals = int(result["evaluations"])
    best_tour = list(result["best_tour"])
    best_dist = float(result["best_distance"])

    assert evals <= budget, f"{algo} seed {seed}: used {evals} > budget {budget}"
    assert is_valid_tour(best_tour), f"{algo} seed {seed}: invalid tour returned"
    recomputed = float(tour_length(best_tour, D))
    assert abs(recomputed - best_dist) < 1e-6, (
        f"{algo} seed {seed}: reported {best_dist} but recomputed {recomputed}"
    )

    improvement = (L_nn - best_dist) / L_nn * 100.0
    row = {
        "algorithm": algo,
        "seed": seed,
        "best_distance": best_dist,
        "evals_used": evals,
        "runtime_sec": runtime,
        "improvement_pct": improvement,
    }
    return row, best_tour, history_to_checkpoints(result["history"], budget)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    """Summary statistics. Standard deviation is the SAMPLE std (n-1)."""
    return {
        "best": min(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


# Tuning (E1)
def run_tuning(algo, param_name, values, fixed_params):
    D, L_nn = load_problem()
    all_rows, summary_rows = [], []

    for value in values:
        params = dict(fixed_params)
        params[param_name] = value
        rows = []
        for seed in TUNING_SEEDS:
            row, _, _ = run_one(algo, D, L_nn, seed, TUNING_BUDGET, params)
            row[param_name] = value
            rows.append(row)
        all_rows.extend(rows)

        d = stats([r["best_distance"] for r in rows])
        summary_rows.append({
            param_name: value,
            "runs": len(rows),
            "budget": TUNING_BUDGET,
            "best": d["best"],
            "mean": d["mean"],
            "median": d["median"],
            "std": d["std"],
            "mean_runtime_sec": statistics.mean(r["runtime_sec"] for r in rows),
        })
        print(f"{algo} {param_name}={value}: mean={d['mean']:.2f} "
              f"median={d['median']:.2f} std={d['std']:.2f}")

    write_csv(RESULTS_DIR / f"exp_tuning_{algo}_runs.csv", all_rows)
    write_csv(RESULTS_DIR / f"exp_tuning_{algo}_summary.csv", summary_rows)


# Final experiments (E2)
def run_final(algo, params):
    if not params:
        raise SystemExit(f"No final parameters set for {algo}. Edit the constants "
                         f"at the top of experiments.py first.")
    D, L_nn = load_problem()
    rows, tours, histories = [], {}, {}

    for seed in FINAL_SEEDS:
        row, tour, hist = run_one(algo, D, L_nn, seed, FINAL_BUDGET, params)
        rows.append(row)
        tours[seed] = tour
        histories[seed] = hist
        print(f"{algo} seed {seed:2d}: {row['best_distance']:.2f} km "
              f"({row['improvement_pct']:+.1f}% vs NN) {row['runtime_sec']:.2f}s")

    write_csv(RESULTS_DIR / f"final_runs_{algo}.csv", rows)
    with open(RESULTS_DIR / f"final_tours_{algo}.json", "w") as f:
        json.dump({str(k): v for k, v in tours.items()}, f)
    with open(RESULTS_DIR / f"final_convergence_{algo}.json", "w") as f:
        json.dump({
            "checkpoints": list(range(CHECKPOINT_STEP, FINAL_BUDGET + 1, CHECKPOINT_STEP)),
            "curves": {str(k): v for k, v in histories.items()},
        }, f)
    with open(RESULTS_DIR / f"final_params_{algo}.json", "w") as f:
        json.dump({"params": params, "seeds": FINAL_SEEDS,
                   "budget": FINAL_BUDGET, "L_NN": L_nn}, f, indent=2)
    print(f"Saved final results for {algo} to {RESULTS_DIR}/")


# Summary statistics (E3)
def run_summary():
    summary = []
    for algo in ("sa", "ga"):
        path = RESULTS_DIR / f"final_runs_{algo}.csv"
        if not path.exists():
            print(f"Skipping {algo}: {path} not found")
            continue
        with open(path) as f:
            rows = list(csv.DictReader(f))
        dist = [float(r["best_distance"]) for r in rows]
        d = stats(dist)
        summary.append({
            "algorithm": algo.upper(),
            "runs": len(rows),
            "best_found": d["best"],
            "mean_best": d["mean"],
            "median_best": d["median"],
            "std_dev_sample": d["std"],
            "mean_runtime_sec": statistics.mean(float(r["runtime_sec"]) for r in rows),
            "evaluations_per_run": max(int(r["evals_used"]) for r in rows),
            "mean_improvement_vs_NN_pct": statistics.mean(
                float(r["improvement_pct"]) for r in rows),
        })
    if summary:
        write_csv(RESULTS_DIR / "final_summary.csv", summary)
        for s in summary:
            print(s)


# Command line
def main():
    parser = argparse.ArgumentParser(description="Experiment runner")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("tune")
    t.add_argument("algo", choices=["sa", "ga"])
    t.add_argument("--param", default=None, help="parameter name to vary")
    t.add_argument("--values", nargs=2, type=float, required=True)

    f = sub.add_parser("final")
    f.add_argument("algo", choices=["sa", "ga"])

    sub.add_parser("summary")

    args = parser.parse_args()

    if args.command == "tune":
        if args.algo == "ga":
            param = args.param or "mutation_rate"
            fixed = {k: v for k, v in GA_FINAL_PARAMS.items() if k != param}
        else:
            param = args.param
            if not param:
                raise SystemExit("For SA, give --param (e.g. cooling_rate)")
            fixed = {k: v for k, v in SA_FINAL_PARAMS.items() if k != param}
        run_tuning(args.algo, param, args.values, fixed)
    elif args.command == "final":
        params = GA_FINAL_PARAMS if args.algo == "ga" else SA_FINAL_PARAMS
        run_final(args.algo, params)
    else:
        run_summary()


if __name__ == "__main__":
    main()
