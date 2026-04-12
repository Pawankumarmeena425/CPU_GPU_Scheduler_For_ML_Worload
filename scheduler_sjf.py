"""
scheduler_sjf.py — Shortest-Job-First baseline scheduler.
"""

import heapq
import itertools
import simpy
from typing import List

from cluster import Cluster
from job import Job


class SJFScheduler:
    """Non-preemptive SJF scheduler using estimated runtime as priority."""

    def __init__(self, env: simpy.Environment, cluster: Cluster):
        self.env = env
        self.cluster = cluster
        self.dispatched: List[Job] = []

        self._waiting_heap = []
        self._counter = itertools.count()
        self._running = 0
        self._all_arrivals_seen = False
        self._wakeup = env.event()

    def _notify(self):
        if not self._wakeup.triggered:
            self._wakeup.succeed()

    def _estimated_length(self, job: Job) -> float:
        return min(job.cpu_exec_time, job.gpu_exec_time)

    def dispatch(self, job: Job):
        self.dispatched.append(job)
        heapq.heappush(self._waiting_heap, (self._estimated_length(job), next(self._counter), job))
        self._notify()

    def _run_job(self, job: Job, use_gpu: bool):
        try:
            if use_gpu:
                yield self.env.process(self.cluster.run_on_gpu(job))
            else:
                yield self.env.process(self.cluster.run_on_cpu(job))
        finally:
            self._running -= 1
            self._notify()

    def _can_start_gpu(self, job: Job) -> bool:
        required = max(1, getattr(job, "num_gpus_required", 1))
        return (
            self.cluster.can_fit_on_gpu_multi(job)
            and self.cluster.available_gpu_slots() >= required
        )

    def _can_start_cpu(self) -> bool:
        return self.cluster.cpu_pool.count < self.cluster.num_cpus

    def _try_dispatch_available(self):
        blocked = []

        while self._waiting_heap:
            _, _, job = heapq.heappop(self._waiting_heap)

            gpu_faster = job.gpu_exec_time <= job.cpu_exec_time
            can_gpu = self._can_start_gpu(job)
            can_cpu = self._can_start_cpu()

            if gpu_faster and can_gpu:
                self._running += 1
                self.env.process(self._run_job(job, use_gpu=True))
                continue

            if can_cpu:
                self._running += 1
                self.env.process(self._run_job(job, use_gpu=False))
                continue

            if can_gpu:
                self._running += 1
                self.env.process(self._run_job(job, use_gpu=True))
                continue

            blocked.append(job)
            break

        for job in blocked:
            heapq.heappush(self._waiting_heap, (self._estimated_length(job), next(self._counter), job))

    def _ingest_arrivals(self, jobs: List[Job]):
        for job in sorted(jobs, key=lambda j: j.arrival_time):
            yield self.env.timeout(max(0.0, job.arrival_time - self.env.now))
            self.dispatch(job)
        self._all_arrivals_seen = True
        self._notify()

    def run(self, jobs: List[Job]):
        self.env.process(self._ingest_arrivals(jobs))

        while not (self._all_arrivals_seen and not self._waiting_heap and self._running == 0):
            yield self._wakeup
            self._wakeup = self.env.event()
            self._try_dispatch_available()
