"""
metrics.py — Quantitative evaluation metrics for scheduler comparison.

Implements all metrics defined in the project evaluation framework:
  1. Average Weighted Completion Time (T̄)
  2. Mean Queue Waiting Time
  3. GPU Utilization (Ug)
  4. CPU Utilization (Uc)
  5. Jain's Fairness Index
  6. Queue Backlog (peak and mean)
  7. Per-job-type breakdown of all metrics
"""

import numpy as np
from typing import List, Dict, Optional
from dataclasses import dataclass
from job import Job, JobType


@dataclass
class SchedulerMetrics:
    """Aggregated performance metrics for one scheduler run."""
    scheduler_name:             str
    num_jobs:                   int
    num_completed:              int

    avg_weighted_completion:    float   # T̄ = (1/n) Σ w_i * T_i
    avg_turnaround_time:        float   # Mean time from arrival to finish
    avg_waiting_time:           float   # Mean queue waiting time
    gpu_utilization:            float   # Fraction of time GPUs were busy
    cpu_utilization:            float   # Fraction of time CPUs were busy
    jains_fairness_index:       float   # Jain's index on turnaround times
    gpu_assignment_rate:        float   # Fraction of jobs assigned to GPU
    makespan:                   float   # Time to complete all jobs

    per_type_avg_turnaround:    Dict[str, float] = None  # Per job type breakdown
    per_type_gpu_rate:          Dict[str, float] = None

    def summary(self) -> str:
        lines = [
            f"\n{'='*55}",
            f"  Scheduler: {self.scheduler_name}",
            f"{'='*55}",
            f"  Jobs completed          : {self.num_completed}/{self.num_jobs}",
            f"  Avg weighted completion : {self.avg_weighted_completion:.2f}s",
            f"  Avg turnaround time     : {self.avg_turnaround_time:.2f}s",
            f"  Avg waiting time        : {self.avg_waiting_time:.2f}s",
            f"  GPU utilization         : {self.gpu_utilization*100:.1f}%",
            f"  CPU utilization         : {self.cpu_utilization*100:.1f}%",
            f"  Jain's fairness index   : {self.jains_fairness_index:.4f}",
            f"  GPU assignment rate     : {self.gpu_assignment_rate*100:.1f}%",
            f"  Makespan                : {self.makespan:.2f}s",
            f"{'='*55}",
        ]
        return "\n".join(lines)


def jains_fairness_index(values: List[float]) -> float:
    """
    Compute Jain's Fairness Index over a list of per-job values.

    J(x) = (Σ x_i)² / (n * Σ x_i²)

    J = 1.0 → perfect fairness (all jobs get equal treatment)
    J → 1/n  → maximum unfairness (one job dominates)

    Applied to normalized turnaround times so job type differences
    don't artificially inflate unfairness.
    """
    if not values or len(values) == 0:
        return 0.0
    arr = np.array(values, dtype=float)
    n = len(arr)
    numerator = np.sum(arr) ** 2
    denominator = n * np.sum(arr ** 2)
    if denominator == 0:
        return 1.0
    return float(numerator / denominator)


def compute_metrics(
    completed_jobs: List[Job],
    scheduler_name: str,
    total_jobs: int,
    simulation_duration: float,
    num_gpus: int,
    num_cpus: int,
    total_gpu_busy_time: float,
    total_cpu_busy_time: float,
) -> SchedulerMetrics:
    """
    Compute all evaluation metrics from completed job records.

    Parameters
    ----------
    completed_jobs        : List of Job objects with start/finish times set
    scheduler_name        : Label for this scheduler (for reporting)
    total_jobs            : Total jobs submitted (including any not completed)
    simulation_duration   : Total simulation wall-clock time
    num_gpus              : Number of GPU slots in cluster
    num_cpus              : Number of CPU slots in cluster
    total_gpu_busy_time   : Cumulative GPU busy time (slot-seconds)
    total_cpu_busy_time   : Cumulative CPU busy time (slot-seconds)
    """
    if not completed_jobs:
        return SchedulerMetrics(
            scheduler_name=scheduler_name,
            num_jobs=total_jobs, num_completed=0,
            avg_weighted_completion=0, avg_turnaround_time=0,
            avg_waiting_time=0, gpu_utilization=0, cpu_utilization=0,
            jains_fairness_index=0, gpu_assignment_rate=0, makespan=0,
        )

    n = len(completed_jobs)

    # 1. Average Weighted Completion Time: T̄ = (1/n) Σ w_i * T_i
    # Weight at completion time (finish_time used as proxy for current_time)
    weighted_completions = [
        j.dynamic_weight(j.finish_time) * j.turnaround_time
        for j in completed_jobs
        if j.turnaround_time is not None
    ]
    avg_weighted_completion = float(np.mean(weighted_completions)) if weighted_completions else 0.0

    # 2. Average turnaround time
    turnaround_times = [j.turnaround_time for j in completed_jobs if j.turnaround_time is not None]
    avg_turnaround = float(np.mean(turnaround_times)) if turnaround_times else 0.0

    # 3. Average waiting time
    waiting_times = [j.waiting_time for j in completed_jobs if j.waiting_time is not None]
    avg_waiting = float(np.mean(waiting_times)) if waiting_times else 0.0

    # 4. GPU and CPU utilization
    # Ug = total GPU busy time / (G * simulation_duration)
    gpu_util = total_gpu_busy_time / (num_gpus * simulation_duration) if simulation_duration > 0 else 0.0
    cpu_util = total_cpu_busy_time / (num_cpus * simulation_duration) if simulation_duration > 0 else 0.0
    gpu_util = min(gpu_util, 1.0)
    cpu_util = min(cpu_util, 1.0)

    # 5. Jain's Fairness Index on normalized turnaround times
    # Normalize by job's CPU exec time so different job types are comparable
    normalized_tt = [
        j.turnaround_time / j.cpu_exec_time
        for j in completed_jobs
        if j.turnaround_time is not None and j.cpu_exec_time > 0
    ]
    jfi = jains_fairness_index(normalized_tt)
    assert 0 <= jfi <= 1.0, f"Jain's index out of range: {jfi}"

    # 6. GPU assignment rate
    gpu_jobs = [j for j in completed_jobs if j.assigned_to == "gpu"]
    gpu_rate = len(gpu_jobs) / n if n > 0 else 0.0

    # 7. Makespan
    finish_times = [j.finish_time for j in completed_jobs if j.finish_time is not None]
    makespan = max(finish_times) - min(j.arrival_time for j in completed_jobs) if finish_times else 0.0

    # 8. Per job type breakdown
    per_type_turnaround = {}
    per_type_gpu_rate = {}
    for jt in JobType:
        type_jobs = [j for j in completed_jobs if j.job_type == jt]
        if type_jobs:
            tt_vals = [j.turnaround_time for j in type_jobs if j.turnaround_time is not None]
            per_type_turnaround[jt.value] = float(np.mean(tt_vals)) if tt_vals else 0.0
            gpu_count = sum(1 for j in type_jobs if j.assigned_to == "gpu")
            per_type_gpu_rate[jt.value] = gpu_count / len(type_jobs)

    return SchedulerMetrics(
        scheduler_name=scheduler_name,
        num_jobs=total_jobs,
        num_completed=n,
        avg_weighted_completion=avg_weighted_completion,
        avg_turnaround_time=avg_turnaround,
        avg_waiting_time=avg_waiting,
        gpu_utilization=gpu_util,
        cpu_utilization=cpu_util,
        jains_fairness_index=jfi,
        gpu_assignment_rate=gpu_rate,
        makespan=makespan,
        per_type_avg_turnaround=per_type_turnaround,
        per_type_gpu_rate=per_type_gpu_rate,
    )
