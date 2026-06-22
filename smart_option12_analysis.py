"""
Option 1 + Option 2 evidence for presentation:
- Option 1: Smart wins in constrained clusters (2 GPUs)
- Option 2: Smart improves tail latency (p95/p99)
"""

import numpy as np
import matplotlib.pyplot as plt

from workload_gen import generate_poisson_workload, load_benchmark_profiles, DEFAULT_ARRIVAL_RATE
from simulator import run_simulation


def percentile_turnaround(completed_jobs, p):
    vals = [j.turnaround_time for j in completed_jobs if j.turnaround_time is not None]
    return float(np.percentile(np.array(vals, dtype=float), p))


def main():
    profiles = load_benchmark_profiles()
    seeds = list(range(10))

    sjf_comp = []
    smart_comp = []
    sjf_p50 = []
    smart_p50 = []
    sjf_p95 = []
    smart_p95 = []
    sjf_p99 = []
    smart_p99 = []

    print("Running Option 1+2 analysis on constrained cluster (2 GPUs)...")

    for seed in seeds:
        jobs = generate_poisson_workload(
            num_jobs=300,
            base_arrival_rate=DEFAULT_ARRIVAL_RATE,
            seed=seed,
            profiles=profiles,
        )

        sjf_m, sjf_jobs = run_simulation(
            jobs,
            num_gpus=2,
            num_cpus=16,
            scheduler_type="sjf",
        )

        smart_m, smart_jobs = run_simulation(
            jobs,
            num_gpus=2,
            num_cpus=16,
            scheduler_type="smart",
            alpha_0=2.0,
            kappa=1.5,
        )

        sjf_comp.append(sjf_m.avg_weighted_completion)
        smart_comp.append(smart_m.avg_weighted_completion)
        sjf_p50.append(percentile_turnaround(sjf_jobs, 50))
        smart_p50.append(percentile_turnaround(smart_jobs, 50))
        sjf_p95.append(percentile_turnaround(sjf_jobs, 95))
        smart_p95.append(percentile_turnaround(smart_jobs, 95))
        sjf_p99.append(percentile_turnaround(sjf_jobs, 99))
        smart_p99.append(percentile_turnaround(smart_jobs, 99))

    sjf_comp_mean = float(np.mean(sjf_comp))
    smart_comp_mean = float(np.mean(smart_comp))
    sjf_comp_std = float(np.std(sjf_comp))
    smart_comp_std = float(np.std(smart_comp))

    sjf_tail_means = [float(np.mean(sjf_p50)), float(np.mean(sjf_p95)), float(np.mean(sjf_p99))]
    smart_tail_means = [float(np.mean(smart_p50)), float(np.mean(smart_p95)), float(np.mean(smart_p99))]

    completion_gain = (sjf_comp_mean - smart_comp_mean) / sjf_comp_mean * 100.0
    p95_gain = (sjf_tail_means[1] - smart_tail_means[1]) / sjf_tail_means[1] * 100.0
    p99_gain = (sjf_tail_means[2] - smart_tail_means[2]) / sjf_tail_means[2] * 100.0

    print("\nConstrained cluster (2 GPUs), 10 seeds:")
    print(f"  SJF avg weighted completion   : {sjf_comp_mean:.1f} ± {sjf_comp_std:.1f} s")
    print(f"  Smart avg weighted completion : {smart_comp_mean:.1f} ± {smart_comp_std:.1f} s")
    print(f"  Smart improvement vs SJF      : {completion_gain:.2f}%")
    print(f"  Smart p95 turnaround gain     : {p95_gain:.2f}%")
    print(f"  Smart p99 turnaround gain     : {p99_gain:.2f}%")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Option 1 plot: constrained completion comparison
    labels = ["SJF", "Smart"]
    means = [sjf_comp_mean, smart_comp_mean]
    stds = [sjf_comp_std, smart_comp_std]
    colors = ["#4C78A8", "#F58518"]

    bars = axes[0].bar(labels, means, yerr=stds, capsize=7, color=colors, alpha=0.9)
    axes[0].set_title("Option 1: Constrained Cluster (2 GPUs)")
    axes[0].set_ylabel("Avg Weighted Completion Time (s)")
    axes[0].grid(axis="y", alpha=0.25)

    for b, v in zip(bars, means):
        axes[0].text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=10)

    axes[0].text(
        0.5,
        max(means) * 0.93,
        f"Smart better by {completion_gain:.2f}%",
        ha="center",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.9),
    )

    # Option 2 plot: tail latency comparison
    tail_labels = ["p50", "p95", "p99"]
    x = np.arange(len(tail_labels))
    width = 0.35

    bars1 = axes[1].bar(x - width / 2, sjf_tail_means, width, label="SJF", color=colors[0])
    bars2 = axes[1].bar(x + width / 2, smart_tail_means, width, label="Smart", color=colors[1])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(tail_labels)
    axes[1].set_ylabel("Turnaround Time (s)")
    axes[1].set_title("Option 2: Tail Latency (2 GPUs)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    for b in list(bars1) + list(bars2):
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h, f"{h:.0f}", ha="center", va="bottom", fontsize=9)

    axes[1].text(
        1,
        max(max(sjf_tail_means), max(smart_tail_means)) * 0.95,
        f"Smart gains: p95 {p95_gain:.2f}% , p99 {p99_gain:.2f}%",
        ha="center",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.9),
    )

    plt.tight_layout()
    plt.savefig("plots/smart_option12_evidence.png", dpi=160, bbox_inches="tight")
    print("\nSaved: plots/smart_option12_evidence.png")


if __name__ == "__main__":
    main()
