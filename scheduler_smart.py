"""
scheduler_smart.py — Intelligent dynamic threshold scheduler.

Policy:
  Assign job i to GPU if and only if:
    S_i > alpha(t) and job can fit in GPU memory and gang slots are available.

  alpha(t) = alpha_0 + kappa * (Q_g(t) / G)
"""

import heapq
import itertools
import simpy
from typing import Dict, List, Optional

from cluster import Cluster
from job import Job, PriorityClass


class SmartScheduler:
    """Utilization-aware threshold scheduler with optional preemption."""

    def __init__(
        self,
        env: simpy.Environment,
        cluster: Cluster,
        alpha_0: float = 2.0,
        kappa: float = 1.5,
        enable_preemption: bool = True,
    ):
        self.env = env
        self.cluster = cluster
        self.alpha_0 = alpha_0
        self.kappa = kappa
        self.enable_preemption = enable_preemption

        self.dispatched: List[Job] = []
        self.threshold_history: List[tuple] = []

        self._waiting_heap: List[tuple] = []
        self._counter = itertools.count()
        self._running = 0
        self._all_arrivals_seen = False
        self._wakeup = env.event()

        self._running_gpu: Dict[str, Dict[str, object]] = {}

    def _notify(self):
        if not self._wakeup.triggered:
            self._wakeup.succeed()

    def _compute_threshold(self) -> float:
        queue_pressure = self.cluster.gpu_queue_length / self.cluster.num_gpus
        alpha_t = self.alpha_0 + self.kappa * queue_pressure
        self.threshold_history.append((self.env.now, alpha_t))
        return alpha_t

    def _should_use_gpu(self, job: Job) -> bool:
        if not self.cluster.can_fit_on_gpu_multi(job):
            return False

        if self.cluster.available_gpu_slots() < max(1, job.num_gpus_required):
            return False

        alpha_t = self._compute_threshold()
        return job.speedup_ratio > alpha_t

    def _enqueue(self, job: Job):
        weight = job.dynamic_weight(self.env.now)
        heapq.heappush(self._waiting_heap, (-weight, next(self._counter), job))
        self.dispatched.append(job)

    def dispatch(self, job: Job):
        self._enqueue(job)
        self._maybe_preempt_for(job)
        self._notify()

    def _lowest_priority_running_gpu_job(self) -> Optional[Job]:
        if not self._running_gpu:
            return None
        candidates = [
            info["job"] for info in self._running_gpu.values()
            if info["job"].priority_class == PriorityClass.LOW
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda j: j.dynamic_weight(self.env.now))

    def _maybe_preempt_for(self, incoming_job: Job):
        if not self.enable_preemption:
            return
        if incoming_job.priority_class != PriorityClass.HIGH:
            return
        if not self.cluster.can_fit_on_gpu_multi(incoming_job):
            return
        if self.cluster.available_gpu_slots() >= max(1, incoming_job.num_gpus_required):
            return

        victim = self._lowest_priority_running_gpu_job()
        if victim is None:
            return

        victim_entry = self._running_gpu.get(victim.job_id)
        if victim_entry is None:
            return

        process = victim_entry["process"]
        process.interrupt("preempted by high-priority job")

    def _run_job(self, job: Job, use_gpu: bool):
        try:
            if use_gpu:
                proc = self.env.active_process
                self._running_gpu[job.job_id] = {"job": job, "process": proc}
                yield self.env.process(self.cluster.run_on_gpu(job))
            else:
                yield self.env.process(self.cluster.run_on_cpu(job))
        except simpy.Interrupt:
            # Interrupts are handled inside cluster.run_on_gpu; continue control flow.
            pass
        finally:
            self._running -= 1
            self._running_gpu.pop(job.job_id, None)

            # Requeue preempted jobs with remaining execution on GPU.
            if use_gpu and job.finish_time is None and job.remaining_time is not None and job.remaining_time > 0:
                self._enqueue(job)

            self._notify()

    def _pick_next_job(self) -> Optional[Job]:
        while self._waiting_heap:
            _, _, job = heapq.heappop(self._waiting_heap)
            return job
        return None

    def _try_dispatch_available(self):
        blocked: List[Job] = []

        while self._waiting_heap:
            job = self._pick_next_job()
            if job is None:
                break

            required = max(1, job.num_gpus_required)
            gpu_possible = self._should_use_gpu(job)
            cpu_available = self.cluster.cpu_pool.count < self.cluster.num_cpus

            if gpu_possible:
                self._running += 1
                self.env.process(self._run_job(job, use_gpu=True))
                continue

            if cpu_available:
                self._running += 1
                self.env.process(self._run_job(job, use_gpu=False))
                continue

            blocked.append(job)
            break

        for job in blocked:
            self._enqueue(job)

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
