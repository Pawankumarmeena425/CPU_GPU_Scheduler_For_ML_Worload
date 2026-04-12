"""
main.py — End-to-end execution for scheduler experiments and plotting.
"""

from pathlib import Path

from evaluate import run_repeated_experiment, vary_preprocessing_fraction
from job import JobType
from plots import generate_all_plots
from simulator import run_comparative_experiment, run_simulation
from workload_gen import (
    DEFAULT_ARRIVAL_RATE,
    generate_poisson_workload,
    load_benchmark_profiles,
    print_profile_summary,
)


def check_profiler_data() -> bool:
    return Path("benchmark_results.json").exists()


def _print_improvements(fcfs, sjf, smart):
    fcfs_completion = fcfs.avg_weighted_completion
    sjf_completion = sjf.avg_weighted_completion
    smart_completion = smart.avg_weighted_completion

    if fcfs_completion > 0:
        sjf_vs_fcfs = (fcfs_completion - sjf_completion) / fcfs_completion * 100
        smart_vs_fcfs = (fcfs_completion - smart_completion) / fcfs_completion * 100
        print(f"SJF vs FCFS completion improvement   : {sjf_vs_fcfs:.2f}%")
        print(f"Smart vs FCFS completion improvement : {smart_vs_fcfs:.2f}%")

    if sjf_completion > 0:
        smart_vs_sjf = (sjf_completion - smart_completion) / sjf_completion * 100
        print(f"Smart vs SJF completion improvement  : {smart_vs_sjf:.2f}%")


def _print_summary_table(fcfs, sjf, smart):
    print("\nSummary Table (single-seed run)")
    print("=" * 102)
    print(
        f"{'Metric':<34} {'FCFS':>20} {'SJF':>20} {'Smart':>20}"
    )
    print("-" * 102)

    rows = [
        ("Avg weighted completion (s)", fcfs.avg_weighted_completion, sjf.avg_weighted_completion, smart.avg_weighted_completion),
        ("Avg turnaround (s)", fcfs.avg_turnaround_time, sjf.avg_turnaround_time, smart.avg_turnaround_time),
        ("Avg waiting (s)", fcfs.avg_waiting_time, sjf.avg_waiting_time, smart.avg_waiting_time),
        ("GPU utilization (%)", fcfs.gpu_utilization * 100, sjf.gpu_utilization * 100, smart.gpu_utilization * 100),
        ("CPU utilization (%)", fcfs.cpu_utilization * 100, sjf.cpu_utilization * 100, smart.cpu_utilization * 100),
        ("Jain fairness", fcfs.jains_fairness_index, sjf.jains_fairness_index, smart.jains_fairness_index),
        ("GPU assignment rate (%)", fcfs.gpu_assignment_rate * 100, sjf.gpu_assignment_rate * 100, smart.gpu_assignment_rate * 100),
    ]

    for metric, v1, v2, v3 in rows:
        print(f"{metric:<34} {v1:>20.3f} {v2:>20.3f} {v3:>20.3f}")

    print("=" * 102)


def main():
    print("=" * 68)
    print("Intelligent GPU/CPU Scheduler — Full Evaluation")
    print("=" * 68)

    has_profile_data = check_profiler_data()
    if not has_profile_data:
        print("WARNING: benchmark_results.json not found; fallback profiles will be used.")

    print("\n[1/6] Loading workload profiles")
    profiles = load_benchmark_profiles()
    print_profile_summary()

    num_jobs = 300
    num_gpus = 4
    num_cpus = 16
    seed = 42

    print("\n[2/6] Generating workload")
    jobs = generate_poisson_workload(
        num_jobs=num_jobs,
        base_arrival_rate=DEFAULT_ARRIVAL_RATE,
        seed=seed,
        profiles=profiles,
    )
    for jt in JobType:
        count = sum(1 for j in jobs if j.job_type == jt)
        print(f"{jt.value:<15}: {count:>4} jobs ({100.0 * count / len(jobs):.1f}%)")

    print("\n[3/6] Running FCFS, SJF, Smart on identical jobs")
    fcfs_m, sjf_m, smart_m = run_comparative_experiment(
        jobs,
        num_gpus=num_gpus,
        num_cpus=num_cpus,
        alpha_0=2.0,
        kappa=1.5,
    )

    print(fcfs_m.summary())
    print(sjf_m.summary())
    print(smart_m.summary())
    _print_improvements(fcfs_m, sjf_m, smart_m)

    print("\n[4/6] Running 10-seed statistical evaluation")
    repeated = run_repeated_experiment(
        workload_type="bursty",
        num_jobs=num_jobs,
        num_gpus=num_gpus,
        num_cpus=num_cpus,
        seeds=list(range(10)),
    )
    for key in ["fcfs", "sjf", "smart"]:
        r = repeated[key]
        print(
            f"{r['scheduler']}: completion={r['avg_weighted_completion_mean']:.1f} +/- {r['avg_weighted_completion_std']:.1f}, "
            f"JFI={r['jains_fairness_index_mean']:.3f} +/- {r['jains_fairness_index_std']:.3f}"
        )

    print("\n[5/6] Running preprocessing-fraction mechanism validation")
    mechanism = vary_preprocessing_fraction(
        preprocessing_fractions=[0.10, 0.20, 0.30, 0.40, 0.50],
        num_jobs=num_jobs,
        num_gpus=num_gpus,
        num_cpus=num_cpus,
        seeds=list(range(10)),
    )

    # Run once with trace to visualize dynamic threshold alpha(t).
    _, _, trace = run_simulation(
        jobs,
        num_gpus=num_gpus,
        num_cpus=num_cpus,
        scheduler_type="smart",
        return_trace=True,
    )

    print("\n[6/6] Generating plots")
    generate_all_plots(
        repeated_results=repeated,
        mechanism_results=mechanism,
        jobs=jobs,
        fcfs_metrics=fcfs_m,
        sjf_metrics=sjf_m,
        smart_metrics=smart_m,
        threshold_history=trace.get("threshold_history", []),
    )

    _print_summary_table(fcfs_m, sjf_m, smart_m)
    print("\nCompleted. Plots saved to plots/.")


if __name__ == "__main__":
    main()
