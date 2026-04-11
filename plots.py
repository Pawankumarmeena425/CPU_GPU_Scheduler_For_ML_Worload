"""
plots.py — Visualization suite for scheduler comparison.

Generates all plots needed for the final report:
  1. Weighted completion time comparison (FCFS vs Smart, steady vs bursty)
  2. GPU/CPU utilization over time
  3. Dynamic threshold α(t) evolution
  4. Speedup ratio distribution by job type
  5. Jain's fairness index comparison
  6. Sensitivity analysis plots (alpha_0 sweep)
  7. Per-job-type performance breakdown
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import List, Dict, Optional
from job import Job, JobType
from metrics import SchedulerMetrics

# Color palette — clean academic style
COLORS = {
    "fcfs":          "#E74C3C",
    "smart":         "#2ECC71",
    "training":      "#3498DB",
    "inference":     "#9B59B6",
    "preprocessing": "#E67E22",
    "hpo":           "#1ABC9C",
    "threshold":     "#F39C12",
    "neutral":       "#95A5A6",
}

plt.rcParams.update({
    "font.family":     "DejaVu Sans",
    "font.size":       11,
    "axes.titlesize":  13,
    "axes.labelsize":  11,
    "axes.grid":       True,
    "grid.alpha":      0.3,
    "figure.dpi":      120,
})


def plot_completion_time_comparison(
    fcfs_metrics: SchedulerMetrics,
    smart_metrics: SchedulerMetrics,
    save_path: str = "plots/completion_comparison.png"
):
    """Bar chart comparing key metrics between FCFS and Smart scheduler."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("Scheduler Performance Comparison", fontsize=14, fontweight="bold", y=1.02)

    metrics_to_plot = [
        ("avg_weighted_completion", "Avg Weighted\nCompletion Time (s)", 1.0),
        ("avg_waiting_time",        "Mean Queue\nWaiting Time (s)",      1.0),
        ("avg_turnaround_time",     "Mean Turnaround\nTime (s)",          1.0),
    ]

    for ax, (attr, label, scale) in zip(axes, metrics_to_plot):
        fcfs_val  = getattr(fcfs_metrics, attr) * scale
        smart_val = getattr(smart_metrics, attr) * scale
        bars = ax.bar(
            ["FCFS", "Smart"],
            [fcfs_val, smart_val],
            color=[COLORS["fcfs"], COLORS["smart"]],
            edgecolor="black", linewidth=0.8, width=0.5
        )
        ax.set_title(label)
        ax.set_ylabel("Seconds")
        for bar, val in zip(bars, [fcfs_val, smart_val]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.01,
                    f"{val:.0f}s", ha="center", va="bottom", fontsize=10)
        improvement = (fcfs_val - smart_val) / fcfs_val * 100 if fcfs_val > 0 else 0
        ax.set_title(f"{label}\n(↓{improvement:.1f}% improvement)", fontsize=10)

    plt.tight_layout()
    import os; os.makedirs("plots", exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_utilization_comparison(
    fcfs_metrics: SchedulerMetrics,
    smart_metrics: SchedulerMetrics,
    save_path: str = "plots/utilization_comparison.png"
):
    """Grouped bar chart of GPU and CPU utilization."""
    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(2)
    width = 0.3
    fcfs_vals  = [fcfs_metrics.gpu_utilization * 100,  fcfs_metrics.cpu_utilization * 100]
    smart_vals = [smart_metrics.gpu_utilization * 100, smart_metrics.cpu_utilization * 100]

    bars1 = ax.bar(x - width/2, fcfs_vals,  width, label="FCFS",  color=COLORS["fcfs"],  alpha=0.85, edgecolor="black")
    bars2 = ax.bar(x + width/2, smart_vals, width, label="Smart", color=COLORS["smart"], alpha=0.85, edgecolor="black")

    ax.set_xticks(x)
    ax.set_xticklabels(["GPU Utilization", "CPU Utilization"])
    ax.set_ylabel("Utilization (%)")
    ax.set_title("Resource Utilization: FCFS vs Smart Scheduler", fontweight="bold")
    ax.set_ylim(0, 110)
    ax.legend()
    ax.axhline(y=100, color="red", linestyle="--", alpha=0.4, label="Max capacity")

    for bar in list(bars1) + list(bars2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    import os; os.makedirs("plots", exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_speedup_distribution(jobs: List[Job], save_path: str = "plots/speedup_distribution.png"):
    """Histogram of speedup ratios by job type — motivates GPU assignment policy."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("GPU Speedup Ratio Distribution by Job Type\n(motivates threshold-based GPU assignment)",
                 fontsize=13, fontweight="bold")

    job_types = list(JobType)
    for ax, jt in zip(axes.flatten(), job_types):
        type_jobs = [j for j in jobs if j.job_type == jt]
        speedups = [j.speedup_ratio for j in type_jobs]
        if speedups:
            ax.hist(speedups, bins=30, color=COLORS[jt.value], edgecolor="black",
                    alpha=0.8, linewidth=0.5)
            ax.axvline(x=2.0, color="red", linestyle="--", linewidth=1.5, label="α₀ = 2.0")
            ax.set_title(f"{jt.value.capitalize()} (n={len(speedups)})")
            ax.set_xlabel("Speedup Ratio S_i = t_cpu / t_gpu")
            ax.set_ylabel("Frequency")
            ax.legend(fontsize=9)

    plt.tight_layout()
    import os; os.makedirs("plots", exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_fairness_comparison(
    fcfs_metrics: SchedulerMetrics,
    smart_metrics: SchedulerMetrics,
    save_path: str = "plots/fairness_comparison.png"
):
    """Bar chart comparing Jain's Fairness Index."""
    fig, ax = plt.subplots(figsize=(6, 5))
    vals = [fcfs_metrics.jains_fairness_index, smart_metrics.jains_fairness_index]
    bars = ax.bar(["FCFS", "Smart"], vals,
                  color=[COLORS["fcfs"], COLORS["smart"]],
                  edgecolor="black", linewidth=0.8, width=0.4)
    ax.set_ylim(0, 1.1)
    ax.axhline(y=1.0, color="green", linestyle="--", alpha=0.6, label="Perfect fairness (J=1)")
    ax.set_ylabel("Jain's Fairness Index")
    ax.set_title("Scheduling Fairness\n(higher = more fair)", fontweight="bold")
    ax.legend()
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    plt.tight_layout()
    import os; os.makedirs("plots", exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_sensitivity_alpha(sensitivity_results: List[Dict], save_path: str = "plots/sensitivity_alpha.png"):
    """Line plot of smart scheduler metrics vs alpha_0."""
    alphas = [r["alpha_0"] for r in sensitivity_results]
    completions = [r["avg_weighted_completion_mean"] for r in sensitivity_results]
    gpu_utils   = [r["gpu_utilization_mean"] * 100 for r in sensitivity_results]
    fairness    = [r["jains_fairness_mean"] for r in sensitivity_results]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("Sensitivity Analysis: Effect of Base Threshold α₀", fontweight="bold")

    for ax, vals, label, color in zip(
        axes,
        [completions, gpu_utils, fairness],
        ["Avg Weighted Completion Time (s)", "GPU Utilization (%)", "Jain's Fairness Index"],
        [COLORS["smart"], COLORS["training"], COLORS["threshold"]]
    ):
        ax.plot(alphas, vals, "o-", color=color, linewidth=2, markersize=7)
        ax.set_xlabel("α₀ (base threshold)")
        ax.set_ylabel(label)
        ax.set_title(label)

    plt.tight_layout()
    import os; os.makedirs("plots", exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_per_type_breakdown(
    fcfs_metrics: SchedulerMetrics,
    smart_metrics: SchedulerMetrics,
    save_path: str = "plots/per_type_breakdown.png"
):
    """Per-job-type turnaround time comparison."""
    if not fcfs_metrics.per_type_avg_turnaround or not smart_metrics.per_type_avg_turnaround:
        return

    job_types = list(fcfs_metrics.per_type_avg_turnaround.keys())
    fcfs_vals  = [fcfs_metrics.per_type_avg_turnaround.get(jt, 0) for jt in job_types]
    smart_vals = [smart_metrics.per_type_avg_turnaround.get(jt, 0) for jt in job_types]

    x = np.arange(len(job_types))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width/2, fcfs_vals,  width, label="FCFS",  color=COLORS["fcfs"],  alpha=0.85, edgecolor="black")
    ax.bar(x + width/2, smart_vals, width, label="Smart", color=COLORS["smart"], alpha=0.85, edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels([jt.capitalize() for jt in job_types])
    ax.set_ylabel("Mean Turnaround Time (s)")
    ax.set_title("Per-Job-Type Average Turnaround Time", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    import os; os.makedirs("plots", exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def generate_all_plots(
    fcfs_metrics: SchedulerMetrics,
    smart_metrics: SchedulerMetrics,
    jobs: List[Job],
    sensitivity_results: Optional[List[Dict]] = None,
):
    """Generate the complete visualization suite."""
    print("\nGenerating plots...")
    plot_completion_time_comparison(fcfs_metrics, smart_metrics)
    plot_utilization_comparison(fcfs_metrics, smart_metrics)
    plot_speedup_distribution(jobs)
    plot_fairness_comparison(fcfs_metrics, smart_metrics)
    plot_per_type_breakdown(fcfs_metrics, smart_metrics)
    if sensitivity_results:
        plot_sensitivity_alpha(sensitivity_results)
    print("All plots saved to ./plots/")
