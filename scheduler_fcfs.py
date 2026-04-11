"""
scheduler_fcfs.py — First-Come-First-Serve baseline scheduler.

Jobs are dispatched in order of arrival. GPU is preferred if available
and the job can benefit from it (gpu_memory_gb > 0). No intelligence
about speedup ratios or queue state.

This serves as the reference baseline against which the intelligent
scheduler is evaluated.
"""

import simpy
from typing import List
from job import Job
from cluster import Cluster


class FCFSScheduler:
    """
    First-Come-First-Serve scheduler.

    Assignment rule:
      - If GPU slot is available AND job can use GPU → assign GPU
      - Otherwise → assign CPU
    No consideration of speedup ratio, queue length, or priority.
    """

    def __init__(self, env: simpy.Environment, cluster: Cluster):
        self.env = env
        self.cluster = cluster
        self.dispatched: List[Job] = []

    def dispatch(self, job: Job):
        """Dispatch a single job using FCFS policy."""
        self.dispatched.append(job)
        # Naive GPU assignment: if job can use GPU, try GPU first
        if self.cluster.can_fit_on_gpu(job):
            self.env.process(self.cluster.run_on_gpu(job))
        else:
            self.env.process(self.cluster.run_on_cpu(job))

    def run(self, jobs: List[Job]):
        """SimPy process: feed jobs into the cluster as they arrive."""
        for job in sorted(jobs, key=lambda j: j.arrival_time):
            yield self.env.timeout(max(0, job.arrival_time - self.env.now))
            self.dispatch(job)
