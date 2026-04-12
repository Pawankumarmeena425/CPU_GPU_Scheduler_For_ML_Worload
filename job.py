"""
job.py — Defines the Job abstraction for ML workloads.

A "job" in this context is a self-contained unit of machine learning computation
submitted by a user to the shared cluster. Each job belongs to one of four categories:
  - TRAINING     : Full model training (e.g., ResNet, BERT). GPU-heavy.
  - INFERENCE    : Batch prediction serving. Moderate GPU benefit.
  - PREPROCESSING: Data cleaning, tokenization, feature extraction. CPU-heavy.
  - HPO          : Hyperparameter optimization trial. Mixed resource usage.

Execution times are NOT assumed equal across resources. They are modeled using
realistic speedup distributions derived from empirical ML benchmarks.

Priority weights w_i are NOT static. They incorporate:
  - Base priority class (1=low, 2=medium, 3=high)
  - Job type urgency multiplier
  - Aging factor: weight increases linearly with waiting time to prevent starvation
"""

import enum
import uuid
from dataclasses import dataclass, field
from typing import Optional


class JobType(enum.Enum):
    TRAINING = "training"
    INFERENCE = "inference"
    PREPROCESSING = "preprocessing"
    HPO = "hpo"


class PriorityClass(enum.Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3


# GPU speedup multipliers per job type (mean, std) — LogNormal distribution params
# Based on empirical observations from MLCommons and Alibaba cluster traces
JOB_TYPE_SPEEDUP_PARAMS = {
    JobType.TRAINING:      {"mean_speedup": 12.0, "std_speedup": 4.0},   # Very GPU-hungry
    JobType.INFERENCE:     {"mean_speedup": 6.0,  "std_speedup": 2.0},   # Moderate GPU benefit
    JobType.PREPROCESSING: {"mean_speedup": 1.5,  "std_speedup": 0.5},   # Barely benefits from GPU
    JobType.HPO:           {"mean_speedup": 8.0,  "std_speedup": 3.0},   # Many small GPU trials
}

# Base urgency multiplier per job type for weight calculation
JOB_TYPE_URGENCY = {
    JobType.TRAINING:      1.5,
    JobType.INFERENCE:     2.0,   # Inference often latency-sensitive
    JobType.PREPROCESSING: 1.0,
    JobType.HPO:           1.2,
}

# Aging rate: weight increases by this amount per unit time waiting
AGING_RATE = 0.01


@dataclass
class Job:
    """
    Represents a single ML workload unit submitted to the scheduler.

    Attributes
    ----------
    job_id        : Unique identifier
    job_type      : Category of ML workload (training/inference/preprocessing/hpo)
    priority_class: User-specified priority (LOW/MEDIUM/HIGH)
    cpu_exec_time : Estimated execution time on a single CPU slot (seconds)
    gpu_exec_time : Estimated execution time on a single GPU slot (seconds)
    gpu_memory_gb : GPU memory required in GB (0 if job cannot use GPU)
    num_gpus      : Number of GPU slots required (1 for most jobs)
    num_gpus_required: Number of GPU slots required for gang scheduling
    arrival_time  : Simulation time at which job arrives
    start_time    : Time job begins execution (set by scheduler)
    finish_time   : Time job completes execution (set by scheduler)
    assigned_to   : 'gpu' or 'cpu' (set by scheduler)
    remaining_time: Remaining GPU time after preemption
    """
    job_type:       JobType
    priority_class: PriorityClass
    cpu_exec_time:  float           # seconds
    gpu_exec_time:  float           # seconds
    gpu_memory_gb:  float           # GB required
    num_gpus:       int = 1
    num_gpus_required: int = 1
    arrival_time:   float = 0.0
    start_time:     Optional[float] = field(default=None, repr=False)
    finish_time:    Optional[float] = field(default=None, repr=False)
    assigned_to:    Optional[str]   = field(default=None, repr=False)
    remaining_time: Optional[float] = field(default=None, repr=False)
    job_id:         str             = field(default_factory=lambda: str(uuid.uuid4())[:8])

    @property
    def speedup_ratio(self) -> float:
        """
        S_i = cpu_exec_time / gpu_exec_time

        Measures how much faster the job runs on GPU vs CPU.
        Higher ratio → stronger candidate for GPU assignment.
        """
        if self.gpu_exec_time <= 0:
            return 0.0
        return self.cpu_exec_time / self.gpu_exec_time

    def dynamic_weight(self, current_time: float) -> float:
        """
        Compute the time-varying priority weight w_i(t).

        w_i(t) = base_priority * urgency_multiplier + aging_rate * waiting_time

        This prevents starvation: jobs waiting longer gain higher weight,
        ensuring they eventually get scheduled regardless of priority class.

        Parameters
        ----------
        current_time : Current simulation time

        Returns
        -------
        float : Priority weight at time t
        """
        base = self.priority_class.value  # 1, 2, or 3
        urgency = JOB_TYPE_URGENCY[self.job_type]
        waiting_time = max(0.0, current_time - self.arrival_time)
        aging = AGING_RATE * waiting_time
        return base * urgency + aging

    @property
    def completion_time(self) -> Optional[float]:
        """Actual execution duration once the job has finished."""
        if self.finish_time is not None and self.start_time is not None:
            return self.finish_time - self.start_time
        return None

    @property
    def turnaround_time(self) -> Optional[float]:
        """Total time from arrival to completion."""
        if self.finish_time is not None:
            return self.finish_time - self.arrival_time
        return None

    @property
    def waiting_time(self) -> Optional[float]:
        """Time spent waiting in queue before execution started."""
        if self.start_time is not None:
            return self.start_time - self.arrival_time
        return None

    def __repr__(self):
        return (f"Job(id={self.job_id}, type={self.job_type.value}, "
                f"priority={self.priority_class.name}, "
                f"speedup={self.speedup_ratio:.2f}x, "
                f"gpu_mem={self.gpu_memory_gb}GB)")
