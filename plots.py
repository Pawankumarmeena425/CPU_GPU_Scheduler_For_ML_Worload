"""
plots.py — Visualization suite for scheduler comparison and mechanism validation.
"""

import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

from job import Job, JobType
from metrics import SchedulerMetrics


COLORS = {
    "fcfs": "#D94F4F",
    "sjf": "#3C78D8",
    "smart": "#2E9F6E",
    "training": "#4E79A7",
    "inference": "#F28E2B",
    "preprocessing": "#E15759",
    "hpo": "#76B7B2",
    "threshold": "#9C755F",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "axes.grid": False,
        "figure.dpi": 150,
    }
)


def _ensure_plot_dir():
    os.makedirs("plots", exist_ok=True)


def _metric_extract(results: Dict[str, Dict[str, float]], metric: str):
    sched_order = ["fcfs", "sjf", "smart"]
    means = [results[s][f"{metric}_mean"] for s in sched_order]
    stds = [results[s][f"{metric}_std"] for s in sched_order]
    return sched_order, means, stds


def plot_metric_bars_with_error(
    repeated_results: Dict[str, Dict[str, float]],
    metric: str,
    ylabel: str,
    title: str,
    save_path: str,
):
    sched_order, means, stds = _metric_extract(repeated_results, metric)
    labels = [s.upper() for s in sched_order]
    colors = [COLORS[s] for s in sched_order]

    fig, ax = plt.subplots(figsize=(7.5, 5))
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, edgecolor="black", linewidth=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01, f"{val:.2f}", ha="center", va="bottom")

    plt.tight_layout()
    _ensure_plot_dir()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_completion_time_comparison(repeated_results: Dict[str, Dict[str, float]]):
    plot_metric_bars_with_error(
        repeated_results,
        metric="avg_weighted_completion",
        ylabel="Average Weighted Completion Time (s)",
        title="Completion Time Comparison Across Schedulers",
        save_path="plots/completion_comparison.png",
    )


def plot_waiting_time_comparison(repeated_results: Dict[str, Dict[str, float]]):
    plot_metric_bars_with_error(
        repeated_results,
        metric="avg_waiting_time",
        ylabel="Average Waiting Time (s)",
        title="Queue Waiting Time Comparison",
        save_path="plots/waiting_time_comparison.png",
    )


def plot_utilization_comparison(repeated_results: Dict[str, Dict[str, float]]):
    sched_order, gpu_means, gpu_stds = _metric_extract(repeated_results, "gpu_utilization")
    _, cpu_means, cpu_stds = _metric_extract(repeated_results, "cpu_utilization")

    labels = [s.upper() for s in sched_order]
    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.bar(
        x - width / 2,
        np.array(gpu_means) * 100,
        width,
        yerr=np.array(gpu_stds) * 100,
        capsize=4,
        color="#5D9CEC",
        edgecolor="black",
        label="GPU",
    )
    ax.bar(
        x + width / 2,
        np.array(cpu_means) * 100,
        width,
        yerr=np.array(cpu_stds) * 100,
        capsize=4,
        color="#F4A261",
        edgecolor="black",
        label="CPU",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Utilization (%)", fontsize=12)
    ax.set_title("Resource Utilization with Error Bars", fontsize=14, fontweight="bold")
    ax.legend(frameon=False)

    plt.tight_layout()
    _ensure_plot_dir()
    plt.savefig("plots/utilization_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_fairness_comparison(repeated_results: Dict[str, Dict[str, float]]):
    plot_metric_bars_with_error(
        repeated_results,
        metric="jains_fairness_index",
        ylabel="Jain's Fairness Index",
        title="Fairness Comparison Across Schedulers",
        save_path="plots/fairness_comparison.png",
    )


def plot_speedup_distribution(jobs: List[Job], save_path: str = "plots/speedup_distribution.png"):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.suptitle("GPU Speedup Ratio Distribution by Job Type", fontsize=14, fontweight="bold")

    for ax, jt in zip(axes.flatten(), list(JobType)):
        values = [j.speedup_ratio for j in jobs if j.job_type == jt]
        if not values:
            continue
        ax.hist(values, bins=25, color=COLORS[jt.value], edgecolor="black", linewidth=0.6)
        ax.axvline(2.0, color="black", linestyle="--", linewidth=1.2)
        ax.set_title(jt.value.capitalize())
        ax.set_xlabel("Speedup S_i")
        ax.set_ylabel("Count")

    plt.tight_layout()
    _ensure_plot_dir()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_improvement_vs_preprocessing_fraction(
    mechanism_results: List[Dict[str, float]],
    save_path: str = "plots/improvement_vs_preprocessing_fraction.png",
):
    x = [r["preprocessing_fraction"] * 100 for r in mechanism_results]
    y = [r["improvement_pct"] for r in mechanism_results]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, y, marker="o", linewidth=2, color=COLORS["smart"])
    ax.set_xlabel("Preprocessing Fraction (%)", fontsize=12)
    ax.set_ylabel("Completion Time Improvement over FCFS (%)", fontsize=12)
    ax.set_title("Mechanism Validation: Improvement vs Preprocessing Mix", fontsize=14, fontweight="bold")

    plt.tight_layout()
    _ensure_plot_dir()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_threshold_evolution(
    threshold_history: List[tuple],
    save_path: str = "plots/threshold_evolution.png",
):
    if not threshold_history:
        return

    t_vals = [p[0] for p in threshold_history]
    a_vals = [p[1] for p in threshold_history]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(t_vals, a_vals, color=COLORS["threshold"], linewidth=1.8)
    ax.set_xlabel("Simulation Time (s)", fontsize=12)
    ax.set_ylabel("Dynamic Threshold alpha(t)", fontsize=12)
    ax.set_title("Adaptive Threshold Evolution Over Time", fontsize=14, fontweight="bold")

    plt.tight_layout()
    _ensure_plot_dir()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_per_type_breakdown(
    fcfs_metrics: SchedulerMetrics,
    sjf_metrics: SchedulerMetrics,
    smart_metrics: SchedulerMetrics,
    save_path: str = "plots/per_type_breakdown.png",
):
    job_types = [jt.value for jt in JobType]
    fcfs_vals = [fcfs_metrics.per_type_avg_turnaround.get(jt, 0.0) for jt in job_types]
    sjf_vals = [sjf_metrics.per_type_avg_turnaround.get(jt, 0.0) for jt in job_types]
    smart_vals = [smart_metrics.per_type_avg_turnaround.get(jt, 0.0) for jt in job_types]

    x = np.arange(len(job_types))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, fcfs_vals, width, label="FCFS", color=COLORS["fcfs"], edgecolor="black")
    ax.bar(x, sjf_vals, width, label="SJF", color=COLORS["sjf"], edgecolor="black")
    ax.bar(x + width, smart_vals, width, label="SMART", color=COLORS["smart"], edgecolor="black")

    ax.set_xticks(x)
    ax.set_xticklabels([j.capitalize() for j in job_types])
    ax.set_ylabel("Average Turnaround Time (s)", fontsize=12)
    ax.set_title("Per-Job-Type Turnaround Comparison", fontsize=14, fontweight="bold")
    ax.legend(frameon=False)

    plt.tight_layout()
    _ensure_plot_dir()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def generate_all_plots(
    repeated_results: Dict[str, Dict[str, float]],
    mechanism_results: List[Dict[str, float]],
    jobs: List[Job],
    fcfs_metrics: SchedulerMetrics,
    sjf_metrics: SchedulerMetrics,
    smart_metrics: SchedulerMetrics,
    threshold_history: Optional[List[tuple]] = None,
):
    plot_completion_time_comparison(repeated_results)
    plot_waiting_time_comparison(repeated_results)
    plot_utilization_comparison(repeated_results)
    plot_fairness_comparison(repeated_results)
    plot_speedup_distribution(jobs)
    plot_per_type_breakdown(fcfs_metrics, sjf_metrics, smart_metrics)
    plot_improvement_vs_preprocessing_fraction(mechanism_results)
    plot_threshold_evolution(threshold_history or [])
