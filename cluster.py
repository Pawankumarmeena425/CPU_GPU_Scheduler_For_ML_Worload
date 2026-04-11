"""
cluster.py — Simulates the hardware resource pool.

Models a shared academic GPU/CPU cluster with:
  - G GPU slots, each with fixed GPU memory
  - C CPU slots (logical cores available for scheduling)
  - Per-GPU memory tracking (a job can only run on GPU if memory fits)
  - Real-time utilization tracking for adaptive threshold adjustment
"""

import simpy
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from job import Job


GPU_MEMORY_PER_SLOT_GB = 4.914  # Quadro P2000 memory from profiler output


@dataclass
class ResourceStats:
    """Tracks cumulative resource usage for utilization calculation."""
    total_gpu_busy_time: float = 0.0
    total_cpu_busy_time: float = 0.0
    observation_start:   float = 0.0
    observation_end:     float = 0.0

    def gpu_utilization(self) -> float:
        """Ug = Total GPU busy time / (G * observation duration)"""
        duration = self.observation_end - self.observation_start
        if duration <= 0:
            return 0.0
        return self.total_gpu_busy_time / duration

    def cpu_utilization(self) -> float:
        duration = self.observation_end - self.observation_start
        if duration <= 0:
            return 0.0
        return self.total_cpu_busy_time / duration


class Cluster:
    """
    Simulates a heterogeneous GPU/CPU cluster using SimPy resources.

    GPU assignment additionally checks memory feasibility:
    a job requiring more GPU memory than available on any free GPU
    is redirected to CPU regardless of speedup ratio.
    """

    def __init__(self, env: simpy.Environment, num_gpus: int, num_cpus: int):
        self.env = env
        self.num_gpus = num_gpus
        self.num_cpus = num_cpus

        # SimPy resources — each unit represents one GPU/CPU slot
        self.gpu_pool = simpy.Resource(env, capacity=num_gpus)
        self.cpu_pool = simpy.Resource(env, capacity=num_cpus)

        # Per-GPU memory tracking: slot_id -> available memory
        self.gpu_memory: Dict[int, float] = {
            i: GPU_MEMORY_PER_SLOT_GB for i in range(num_gpus)
        }

        self.stats = ResourceStats(observation_start=0.0)
        self.completed_jobs: List[Job] = []

    @property
    def gpu_queue_length(self) -> int:
        """Number of jobs currently waiting for a GPU slot."""
        return len(self.gpu_pool.queue)

    @property
    def cpu_queue_length(self) -> int:
        """Number of jobs currently waiting for a CPU slot."""
        return len(self.cpu_pool.queue)

    @property
    def gpu_utilization_live(self) -> float:
        """Instantaneous GPU utilization: fraction of slots currently busy."""
        busy = self.gpu_pool.count  # slots currently in use
        return busy / self.num_gpus if self.num_gpus > 0 else 0.0

    def can_fit_on_gpu(self, job: Job) -> bool:
        """
        Check if the job's GPU memory requirement can be satisfied.
        Returns False for preprocessing jobs (gpu_memory_gb == 0).
        """
        if job.gpu_memory_gb <= 0:
            return False
        return job.gpu_memory_gb <= GPU_MEMORY_PER_SLOT_GB

    def _allocate_gpu_memory(self, job: Job) -> Optional[int]:
        """
        Find a free GPU slot with enough memory and allocate it.
        Returns slot_id or None if no suitable slot available.
        """
        for slot_id, available_mem in self.gpu_memory.items():
            if available_mem >= job.gpu_memory_gb:
                self.gpu_memory[slot_id] -= job.gpu_memory_gb
                return slot_id
        return None

    def _release_gpu_memory(self, slot_id: int, job: Job):
        self.gpu_memory[slot_id] += job.gpu_memory_gb

    def run_on_gpu(self, job: Job):
        """SimPy process: request GPU, execute job, release GPU."""
        with self.gpu_pool.request() as req:
            yield req
            slot_id = self._allocate_gpu_memory(job)
            if slot_id is None:
                # Memory not available despite slot — fall back to CPU
                # (This handles edge cases in simulation)
                yield from self._execute_on_cpu(job)
                return

            job.start_time = self.env.now
            job.assigned_to = "gpu"
            yield self.env.timeout(job.gpu_exec_time)
            job.finish_time = self.env.now

            self._release_gpu_memory(slot_id, job)
            self.stats.total_gpu_busy_time += job.gpu_exec_time
            self.completed_jobs.append(job)

    def run_on_cpu(self, job: Job):
        """SimPy process: request CPU, execute job, release CPU."""
        with self.cpu_pool.request() as req:
            yield req
            yield from self._execute_on_cpu(job)

    def _execute_on_cpu(self, job: Job):
        job.start_time = self.env.now
        job.assigned_to = "cpu"
        yield self.env.timeout(job.cpu_exec_time)
        job.finish_time = self.env.now
        self.stats.total_cpu_busy_time += job.cpu_exec_time
        self.completed_jobs.append(job)
