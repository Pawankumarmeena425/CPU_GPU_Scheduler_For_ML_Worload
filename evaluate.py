"""
evaluate.py — Full experimental evaluation framework.

Runs four experiment types:
  1. Steady workload comparison (FCFS vs Smart)
  2. Bursty workload comparison (FCFS vs Smart)
  3. Sensitivity analysis: varying alpha_0 and kappa
  4. Scalability analysis: varying number of GPUs

Each experiment is repeated across multiple random seeds to ensure
statistical robustness. Results are reported as mean ± std.
"""

import numpy as np
from typing import List, Dict
from workload_gen import DEFAULT_ARRIVAL_RATE, generate_poisson_workload, generate_steady_workload
from simulator import run_comparative_experiment, run_simulation
from metrics import SchedulerMetrics


NUM_SEEDS = 5
NUM_JOBS = 300
NUM_GPUS = 4
NUM_CPUS = 16


def run_repeated_experiment(
    workload_type: str,
    num_jobs: int,
    num_gpus: int,
    num_cpus: int,
    alpha_0: float = 2.0,
    kappa: float = 1.5,
    seeds: List[int] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Run both schedulers over multiple seeds and return mean ± std of all metrics.
    """
    if seeds is None:
        seeds = list(range(NUM_SEEDS))

    fcfs_results = []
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

        fcfs_m, smart_m = run_comparative_experiment(
            jobs, num_gpus, num_cpus, alpha_0=alpha_0, kappa=kappa
        )
        fcfs_results.append(fcfs_m)
        smart_results.append(smart_m)

    def aggregate(results: List[SchedulerMetrics], name: str) -> Dict[str, float]:
        metrics_map = {
            "avg_weighted_completion": [r.avg_weighted_completion for r in results],
            "avg_turnaround_time":     [r.avg_turnaround_time for r in results],
            "avg_waiting_time":        [r.avg_waiting_time for r in results],
            "gpu_utilization":         [r.gpu_utilization for r in results],
            "cpu_utilization":         [r.cpu_utilization for r in results],
            "jains_fairness_index":    [r.jains_fairness_index for r in results],
        }
        agg = {"scheduler": name}
        for metric, vals in metrics_map.items():
            agg[f"{metric}_mean"] = float(np.mean(vals))
            agg[f"{metric}_std"]  = float(np.std(vals))
        return agg

    return {
        "fcfs":  aggregate(fcfs_results, "FCFS"),
        "smart": aggregate(smart_results, "SMART"),
    }


def sensitivity_analysis_alpha(seeds=None):
    """
    Vary alpha_0 from 1.0 to 5.0 and measure smart scheduler performance.
    Helps identify the optimal base threshold for GPU assignment.
    """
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

        results.append({
            "alpha_0": alpha,
            "avg_weighted_completion_mean": np.mean(wc_vals),
            "gpu_utilization_mean": np.mean(gpu_vals),
            "jains_fairness_mean": np.mean(fair_vals),
        })
        print(f"  alpha_0={alpha:.1f}: T̄={np.mean(wc_vals):.1f}s, "
              f"GPU={np.mean(gpu_vals)*100:.1f}%, J={np.mean(fair_vals):.4f}")

    return results


def sensitivity_analysis_gpus(seeds=None):
    """
    Vary number of GPUs (1 to 8) and compare FCFS vs Smart.
    Shows how the advantage of intelligent scheduling scales with GPU count.
    """
    if seeds is None:
        seeds = list(range(3))

    gpu_counts = [1, 2, 4, 6, 8]
    results = []

    for g in gpu_counts:
        fcfs_wc, smart_wc, fcfs_util, smart_util = [], [], [], []
        for seed in seeds:
            jobs = generate_poisson_workload(
                NUM_JOBS,
                base_arrival_rate=DEFAULT_ARRIVAL_RATE,
                seed=seed,
            )
            fcfs_m, _ = run_simulation(jobs, g, NUM_CPUS, "fcfs")
            smart_m, _ = run_simulation(jobs, g, NUM_CPUS, "smart")
            fcfs_wc.append(fcfs_m.avg_weighted_completion)
            smart_wc.append(smart_m.avg_weighted_completion)
            fcfs_util.append(fcfs_m.gpu_utilization)
            smart_util.append(smart_m.gpu_utilization)

        results.append({
            "num_gpus": g,
            "fcfs_completion": np.mean(fcfs_wc),
            "smart_completion": np.mean(smart_wc),
            "fcfs_gpu_util": np.mean(fcfs_util),
            "smart_gpu_util": np.mean(smart_util),
            "improvement_pct": (np.mean(fcfs_wc) - np.mean(smart_wc)) / np.mean(fcfs_wc) * 100
        })
        print(f"  GPUs={g}: FCFS T̄={np.mean(fcfs_wc):.0f}s, "
              f"Smart T̄={np.mean(smart_wc):.0f}s, "
              f"Improvement={results[-1]['improvement_pct']:.1f}%")

    return results


if __name__ == "__main__":
    print("\n" + "="*60)
    print("  EXPERIMENT 1: Steady Workload")
    print("="*60)
    steady = run_repeated_experiment("steady", NUM_JOBS, NUM_GPUS, NUM_CPUS)
    for sched, res in steady.items():
        print(f"\n  {res['scheduler']}:")
        print(f"    Weighted completion : {res['avg_weighted_completion_mean']:.1f} ± {res['avg_weighted_completion_std']:.1f}s")
        print(f"    GPU utilization     : {res['gpu_utilization_mean']*100:.1f} ± {res['gpu_utilization_std']*100:.1f}%")
        print(f"    Jain's fairness     : {res['jains_fairness_index_mean']:.4f} ± {res['jains_fairness_index_std']:.4f}")

    print("\n" + "="*60)
    print("  EXPERIMENT 2: Bursty Workload")
    print("="*60)
    bursty = run_repeated_experiment("bursty", NUM_JOBS, NUM_GPUS, NUM_CPUS)
    for sched, res in bursty.items():
        print(f"\n  {res['scheduler']}:")
        print(f"    Weighted completion : {res['avg_weighted_completion_mean']:.1f} ± {res['avg_weighted_completion_std']:.1f}s")
        print(f"    GPU utilization     : {res['gpu_utilization_mean']*100:.1f} ± {res['gpu_utilization_std']*100:.1f}%")
        print(f"    Jain's fairness     : {res['jains_fairness_index_mean']:.4f} ± {res['jains_fairness_index_std']:.4f}")

    print("\n" + "="*60)
    print("  EXPERIMENT 3: Sensitivity Analysis — alpha_0")
    print("="*60)
    sensitivity_analysis_alpha()

    print("\n" + "="*60)
    print("  EXPERIMENT 4: Scalability — Number of GPUs")
    print("="*60)
    sensitivity_analysis_gpus()
