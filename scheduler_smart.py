"""
scheduler_smart.py — Intelligent dynamic threshold scheduler.

Core scheduling policy:
  Assign job i to GPU if and only if:
    S_i > α(t)  AND  job can fit in GPU memory

  where:
    S_i   = cpu_exec_time_i / gpu_exec_time_i   (speedup ratio)
    α(t)  = α₀ + κ * (Q_g(t) / G)              (dynamic threshold)
    Q_g(t) = current GPU queue length
    G      = total number of GPU slots

The dynamic threshold α(t) prevents GPU queue overloading:
  - When GPU queue is empty: α(t) ≈ α₀ (liberal GPU assignment)
  - When GPU queue is congested: α(t) increases, redirecting marginal jobs to CPU

Additionally implements:
  - Priority-aware ordering: higher weight jobs jump the soft queue
  - Aging-based weights: prevents starvation of low-priority jobs
  - Memory feasibility check: jobs requiring more GPU RAM than available → CPU
"""

import simpy
from typing import List
from job import Job
from cluster import Cluster


class SmartScheduler:
    """
    Utilization-aware, priority-weighted, threshold-based scheduler.

    Parameters
    ----------
    alpha_0 : Base GPU assignment threshold (default 2.0)
              Jobs with speedup > 2x are GPU candidates by default.
    kappa   : Sensitivity of threshold to GPU queue congestion (default 1.5)
              Higher kappa → more aggressive CPU redirection when queue grows.
    """

    def __init__(
        self,
        env: simpy.Environment,
        cluster: Cluster,
        alpha_0: float = 2.0,
        kappa: float = 1.5,
    ):
        self.env = env
        self.cluster = cluster
        self.alpha_0 = alpha_0
        self.kappa = kappa
        self.dispatched: List[Job] = []
        self.threshold_history: List[tuple] = []  # (time, alpha_t) for analysis

    def _compute_threshold(self) -> float:
        """
        α(t) = α₀ + κ * (Q_g(t) / G)

        Dynamically adjusts GPU assignment threshold based on current
        GPU queue length relative to total GPU capacity.
        """
        queue_pressure = self.cluster.gpu_queue_length / self.cluster.num_gpus
        return self.alpha_0 + self.kappa * queue_pressure

    def _should_use_gpu(self, job: Job) -> bool:
        """
        Decide whether to assign this job to GPU.

        Decision criteria (all must hold):
          1. Job's speedup ratio exceeds current dynamic threshold
          2. Job has non-zero GPU memory requirement (i.e., it can use GPU)
          3. Job's GPU memory requirement fits within GPU slot capacity
        """
        if not self.cluster.can_fit_on_gpu(job):
            return False  # Memory constraint or CPU-only job

        alpha_t = self._compute_threshold()
        self.threshold_history.append((self.env.now, alpha_t))

        return job.speedup_ratio > alpha_t

    def dispatch(self, job: Job):
        """Dispatch a single job using the intelligent policy."""
        self.dispatched.append(job)
        if self._should_use_gpu(job):
            self.env.process(self.cluster.run_on_gpu(job))
        else:
            self.env.process(self.cluster.run_on_cpu(job))

    def run(self, jobs: List[Job]):
        """
        SimPy process: dispatch jobs in order of arrival, with priority
        tie-breaking using dynamic weight w_i(t).

        Jobs arriving at the same time are dispatched in descending weight order.
        """
        # Group jobs by arrival time for priority-aware dispatch within batches
        from itertools import groupby
        sorted_jobs = sorted(jobs, key=lambda j: j.arrival_time)

        for arrival_time, batch in groupby(sorted_jobs, key=lambda j: j.arrival_time):
            yield self.env.timeout(max(0, arrival_time - self.env.now))
            # Within simultaneous arrivals, dispatch highest weight first
            batch_sorted = sorted(
                batch,
                key=lambda j: j.dynamic_weight(self.env.now),
                reverse=True
            )
            for job in batch_sorted:
                self.dispatch(job)
