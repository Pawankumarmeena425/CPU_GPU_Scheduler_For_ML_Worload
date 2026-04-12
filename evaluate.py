"""
evaluate.py — Experimental evaluation framework with statistical analysis.
"""

from typing import Dict, List

import numpy as np
from scipy.stats import t

from metrics import SchedulerMetrics
from simulator import run_comparative_experiment, run_simulation
from workload_gen import (
    DEFAULT_ARRIVAL_RATE,
    generate_poisson_workload,
    generate_steady_workload,
    get_job_type_proportions,
)


NUM_SEEDS = 10
NUM_JOBS = 300
NUM_GPUS = 4
NUM_CPUS = 16


def compute_confidence_intervals(values: List[float], confidence: float = 0.95) -> Dict[str, float]:
    """Return mean, std, and t-based confidence interval bounds."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr)) if n else 0.0
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n <= 1:
        return {"mean": mean, "std": std, "ci_low": mean, "ci_high": mean}

    sem = std / np.sqrt(n)
    ci_low, ci_high = t.interval(confidence, n - 1, loc=mean, scale=sem)
    return {
        "mean": mean,
        "std": std,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
    }


def _aggregate(results: List[SchedulerMetrics], name: str) -> Dict[str, float]:
    metrics_map = {
        "avg_weighted_completion": [r.avg_weighted_completion for r in results],
        "avg_turnaround_time": [r.avg_turnaround_time for r in results],
        "avg_waiting_time": [r.avg_waiting_time for r in results],
        "gpu_utilization": [r.gpu_utilization for r in results],
        "cpu_utilization": [r.cpu_utilization for r in results],
        "jains_fairness_index": [r.jains_fairness_index for r in results],
        "gpu_assignment_rate": [r.gpu_assignment_rate for r in results],
    }

    agg = {"scheduler": name}
    for metric, values in metrics_map.items():
        stats = compute_confidence_intervals(values)
        agg[f"{metric}_mean"] = stats["mean"]
        agg[f"{metric}_std"] = stats["std"]
        agg[f"{metric}_ci_low"] = stats["ci_low"]
        agg[f"{metric}_ci_high"] = stats["ci_high"]
    return agg


def run_repeated_experiment(
    workload_type: str,
    num_jobs: int,
    num_gpus: int,
    num_cpus: int,
    alpha_0: float = 2.0,
    kappa: float = 1.5,
    seeds: List[int] = None,
) -> Dict[str, Dict[str, float]]:
    """Run FCFS/SJF/Smart over multiple seeds and return mean±std plus 95% CI."""
    if seeds is None:
        seeds = list(range(NUM_SEEDS))

    fcfs_results = []
    sjf_results = []
    smart_results = []

    for seed in seeds:
        if workload_type == "bursty":
            jobs = generate_poisson_workload(
                num_jobs,
                base_arrival_rate=DEFAULT_ARRIVAL_RATE,
                seed=seed,
            )
        else:
            jobs = generate_steady_workload(
                num_jobs,
                arrival_rate=DEFAULT_ARRIVAL_RATE,
                seed=seed,
            )

        fcfs_m, sjf_m, smart_m = run_comparative_experiment(
            jobs, num_gpus, num_cpus, alpha_0=alpha_0, kappa=kappa
        )
        fcfs_results.append(fcfs_m)
        sjf_results.append(sjf_m)
        smart_results.append(smart_m)

    return {
        "fcfs": _aggregate(fcfs_results, "FCFS"),
        "sjf": _aggregate(sjf_results, "SJF"),
        "smart": _aggregate(smart_results, "SMART"),
    }


def vary_preprocessing_fraction(
    preprocessing_fractions: List[float] = None,
    num_jobs: int = NUM_JOBS,
    num_gpus: int = NUM_GPUS,
    num_cpus: int = NUM_CPUS,
    seeds: List[int] = None,
) -> List[Dict[str, float]]:
    """Mechanism validation: improvement trend vs preprocessing workload fraction."""
    if preprocessing_fractions is None:
        preprocessing_fractions = [0.10, 0.20, 0.30, 0.40, 0.50]
    if seeds is None:
        seeds = list(range(NUM_SEEDS))

    results = []
    for frac in preprocessing_fractions:
        fcfs_completion = []
        smart_completion = []

        proportions = get_job_type_proportions(preprocessing_fraction=frac)
        for seed in seeds:
            jobs = generate_poisson_workload(
                num_jobs,
                base_arrival_rate=DEFAULT_ARRIVAL_RATE,
                seed=seed,
                job_type_proportions=proportions,
            )

            fcfs_m, _ = run_simulation(jobs, num_gpus, num_cpus, scheduler_type="fcfs")
            smart_m, _ = run_simulation(jobs, num_gpus, num_cpus, scheduler_type="smart")
            fcfs_completion.append(fcfs_m.avg_weighted_completion)
            smart_completion.append(smart_m.avg_weighted_completion)

        fcfs_stats = compute_confidence_intervals(fcfs_completion)
        smart_stats = compute_confidence_intervals(smart_completion)
        mean_improvement = 0.0
        if fcfs_stats["mean"] > 0:
            mean_improvement = (fcfs_stats["mean"] - smart_stats["mean"]) / fcfs_stats["mean"] * 100.0

        results.append(
            {
                "preprocessing_fraction": frac,
                "fcfs_completion_mean": fcfs_stats["mean"],
                "fcfs_completion_std": fcfs_stats["std"],
                "smart_completion_mean": smart_stats["mean"],
                "smart_completion_std": smart_stats["std"],
                "improvement_pct": mean_improvement,
            }
        )

    return results


def sensitivity_analysis_alpha(seeds=None):
    if seeds is None:
        seeds = list(range(3))

    alpha_values = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    results = []

    for alpha in alpha_values:
        wc_vals, gpu_vals, fair_vals = [], [], []
        for seed in seeds:
            jobs = generate_poisson_workload(
                NUM_JOBS,
                base_arrival_rate=DEFAULT_ARRIVAL_RATE,
                seed=seed,
            )
            m, _ = run_simulation(jobs, NUM_GPUS, NUM_CPUS, "smart", alpha_0=alpha, kappa=1.5)
            wc_vals.append(m.avg_weighted_completion)
            gpu_vals.append(m.gpu_utilization)
            fair_vals.append(m.jains_fairness_index)

        results.append(
            {
                "alpha_0": alpha,
                "avg_weighted_completion_mean": float(np.mean(wc_vals)),
                "gpu_utilization_mean": float(np.mean(gpu_vals)),
                "jains_fairness_mean": float(np.mean(fair_vals)),
            }
        )

    return results


if __name__ == "__main__":
    summary = run_repeated_experiment("bursty", NUM_JOBS, NUM_GPUS, NUM_CPUS)
    for name in ["fcfs", "sjf", "smart"]:
        item = summary[name]
        print(
            f"{item['scheduler']}: "
            f"completion={item['avg_weighted_completion_mean']:.1f}±{item['avg_weighted_completion_std']:.1f}, "
            f"JFI={item['jains_fairness_index_mean']:.3f}±{item['jains_fairness_index_std']:.3f}"
        )
