"""
main.py — Entry point for the Intelligent GPU/CPU Scheduler project.

Pipeline:
  1. Check if benchmark_results.json exists (from profiler.py)
  2. If not, warn and use fallback estimates
  3. Load workload profiles from real measurements
  4. Run FCFS and Smart schedulers on identical workloads
  5. Run sensitivity analysis
  6. Generate all comparison plots
  7. Print final report

Usage:
    python profiler.py   <-- run this FIRST (20-40 min, one time only)
    python main.py       <-- run this for results
"""

from pathlib import Path
from workload_gen import (
    DEFAULT_ARRIVAL_RATE,
    generate_poisson_workload,
    load_benchmark_profiles,
    print_profile_summary,
)
from simulator import run_comparative_experiment
from plots import generate_all_plots
from evaluate import sensitivity_analysis_alpha
from job import JobType


def check_profiler():
    if not Path("benchmark_results.json").exists():
        print("\n" + "!" * 60)
        print("  WARNING: benchmark_results.json not found.")
        print("  Using fallback estimates instead of real measurements.")
        print("  For full marks, run:  python profiler.py  first.")
        print("!" * 60 + "\n")
        return False
    return True


def main():
    print("=" * 60)
    print("  Intelligent GPU/CPU Scheduler — Full Evaluation")
    print("=" * 60)

    has_real_data = check_profiler()

    print("\n[1/4] Loading workload profiles...")
    profiles = load_benchmark_profiles()
    print_profile_summary()

    NUM_JOBS = 300
    NUM_GPUS = 4
    NUM_CPUS = 16
    SEED     = 42

    print(f"\n[2/4] Generating bursty workload ({NUM_JOBS} jobs)...")
    bursty_jobs = generate_poisson_workload(
        NUM_JOBS,
        base_arrival_rate=DEFAULT_ARRIVAL_RATE,
        seed=SEED,
        profiles=profiles,
    )
    print(f"      Generated {len(bursty_jobs)} jobs")
    for jt in JobType:
        count = sum(1 for j in bursty_jobs if j.job_type == jt)
        print(f"      {jt.value:<15}: {count} jobs ({count/NUM_JOBS*100:.1f}%)")

    print("\n[3/4] Running scheduler comparison...")
    fcfs_m, smart_m = run_comparative_experiment(
        bursty_jobs, num_gpus=NUM_GPUS, num_cpus=NUM_CPUS
    )

    print(fcfs_m.summary())
    print(smart_m.summary())

    print("\n  KEY RESULTS:")
    if fcfs_m.avg_weighted_completion > 0:
        ct_imp = ((fcfs_m.avg_weighted_completion - smart_m.avg_weighted_completion)
                  / fcfs_m.avg_weighted_completion * 100)
        print(f"  Completion time improvement : {ct_imp:.1f}%  (target: 15-25%)")
    if fcfs_m.gpu_utilization > 0:
        gpu_imp = ((smart_m.gpu_utilization - fcfs_m.gpu_utilization)
                   / fcfs_m.gpu_utilization * 100)
        print(f"  GPU utilization change      : {gpu_imp:+.1f}%")
    j_delta = smart_m.jains_fairness_index - fcfs_m.jains_fairness_index
    print(f"  Jain's fairness improvement : {j_delta:+.4f}  (positive = fairer)")
    if fcfs_m.avg_waiting_time > 0:
        wt_imp = ((fcfs_m.avg_waiting_time - smart_m.avg_waiting_time)
                  / fcfs_m.avg_waiting_time * 100)
        print(f"  Queue wait time improvement : {wt_imp:.1f}%")

    print("\n[4/4] Running sensitivity analysis on alpha_0...")
    sensitivity_results = sensitivity_analysis_alpha(seeds=[42, 43, 44])

    generate_all_plots(fcfs_m, smart_m, bursty_jobs, sensitivity_results)

    src = ("REAL hardware measurements (Quadro P2000)"
           if has_real_data else "fallback estimates (run profiler.py for real data)")
    print(f"\n  Data source: {src}")
    print("\n✓ Done. Check ./plots/ for all figures.")


if __name__ == "__main__":
    main()
