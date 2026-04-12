"""
simulator.py — Discrete-event simulation engine.

Uses SimPy to simulate time-driven job arrivals, scheduling decisions,
and resource contention in the shared cluster.

Platform justification (addressing professor's feedback):
  SimPy is a process-based discrete-event simulation framework for Python.
  It is widely used in systems research (queuing theory, network simulation,
  resource scheduling) and provides accurate modeling of concurrent resource
  contention without requiring physical hardware.

  The simulation accurately captures:
  - Concurrent job execution with true resource contention
  - Queue formation and waiting time under bursty arrivals
  - Dynamic threshold updates responding to real-time queue state
  - GPU memory constraints preventing infeasible assignments
"""

import simpy
import copy
from typing import Any, Dict, List, Tuple
from job import Job
from cluster import Cluster
from scheduler_fcfs import FCFSScheduler
from scheduler_sjf import SJFScheduler
from scheduler_smart import SmartScheduler
from metrics import SchedulerMetrics, compute_metrics


def run_simulation(
    jobs: List[Job],
    num_gpus: int,
    num_cpus: int,
    scheduler_type: str = "smart",
    alpha_0: float = 2.0,
    kappa: float = 1.5,
    enable_preemption: bool = True,
    return_trace: bool = False,
) -> Tuple[SchedulerMetrics, List[Job]]:
    """
    Run a full simulation with the specified scheduler.

    Parameters
    ----------
    jobs           : List of Job objects (will be deep-copied to avoid mutation)
    num_gpus       : Number of GPU slots
    num_cpus       : Number of CPU slots
    scheduler_type : 'fcfs', 'sjf', or 'smart'
    alpha_0        : Base threshold for smart scheduler
    kappa          : Congestion sensitivity for smart scheduler

    Returns
    -------
    (SchedulerMetrics, completed_jobs)
    """
    # Deep copy jobs so the same job list can be reused for both schedulers
    job_copies = copy.deepcopy(jobs)

    env = simpy.Environment()
    cluster = Cluster(env, num_gpus=num_gpus, num_cpus=num_cpus)

    if scheduler_type == "fcfs":
        scheduler = FCFSScheduler(env, cluster)
    elif scheduler_type == "sjf":
        scheduler = SJFScheduler(env, cluster)
    elif scheduler_type == "smart":
        scheduler = SmartScheduler(
            env,
            cluster,
            alpha_0=alpha_0,
            kappa=kappa,
            enable_preemption=enable_preemption,
        )
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")

    env.process(scheduler.run(job_copies))
    env.run()  # Run until all events are processed

    simulation_duration = env.now
    cluster.stats.observation_end = simulation_duration

    assert len(cluster.completed_jobs) == len(jobs), "Not all jobs completed"
    assert all(j.finish_time is not None for j in cluster.completed_jobs)

    metrics = compute_metrics(
        completed_jobs=cluster.completed_jobs,
        scheduler_name=scheduler_type.upper(),
        total_jobs=len(jobs),
        simulation_duration=simulation_duration,
        num_gpus=num_gpus,
        num_cpus=num_cpus,
        total_gpu_busy_time=cluster.stats.total_gpu_busy_time,
        total_cpu_busy_time=cluster.stats.total_cpu_busy_time,
    )

    if return_trace:
        trace: Dict[str, Any] = {
            "threshold_history": getattr(scheduler, "threshold_history", []),
            "scheduler": scheduler_type,
        }
        return metrics, cluster.completed_jobs, trace

    return metrics, cluster.completed_jobs


def run_comparative_experiment(
    jobs: List[Job],
    num_gpus: int = 4,
    num_cpus: int = 16,
    alpha_0: float = 2.0,
    kappa: float = 1.5,
) -> Tuple[SchedulerMetrics, SchedulerMetrics, SchedulerMetrics]:
    """
    Run FCFS, SJF, and Smart schedulers on identical workloads.
    Returns (fcfs_metrics, sjf_metrics, smart_metrics).
    """
    print(f"Running FCFS simulation ({len(jobs)} jobs, {num_gpus} GPUs, {num_cpus} CPUs)...")
    fcfs_metrics, _ = run_simulation(jobs, num_gpus, num_cpus, scheduler_type="fcfs")

    print(f"Running SJF simulation ({len(jobs)} jobs, {num_gpus} GPUs, {num_cpus} CPUs)...")
    sjf_metrics, _ = run_simulation(jobs, num_gpus, num_cpus, scheduler_type="sjf")

    print(f"Running Smart simulation ({len(jobs)} jobs, {num_gpus} GPUs, {num_cpus} CPUs)...")
    smart_metrics, _ = run_simulation(
        jobs, num_gpus, num_cpus,
        scheduler_type="smart",
        alpha_0=alpha_0, kappa=kappa
    )

    return fcfs_metrics, sjf_metrics, smart_metrics


if __name__ == "__main__":
    from workload_gen import generate_poisson_workload

    jobs = generate_poisson_workload(num_jobs=200, seed=42)
    fcfs, sjf, smart = run_comparative_experiment(jobs, num_gpus=4, num_cpus=16)

    print(fcfs.summary())
    print(sjf.summary())
    print(smart.summary())

    # Percentage improvements
    if fcfs.avg_weighted_completion > 0:
        improvement = (fcfs.avg_weighted_completion - smart.avg_weighted_completion) / fcfs.avg_weighted_completion * 100
        print(f"\n  Smart vs FCFS weighted completion improvement: {improvement:.1f}%")
        sjf_improvement = (fcfs.avg_weighted_completion - sjf.avg_weighted_completion) / fcfs.avg_weighted_completion * 100
        print(f"  SJF vs FCFS weighted completion improvement: {sjf_improvement:.1f}%")
    if fcfs.gpu_utilization > 0:
        gpu_improvement = (smart.gpu_utilization - fcfs.gpu_utilization) / fcfs.gpu_utilization * 100
        print(f"  GPU utilization improvement: {gpu_improvement:.1f}%")
    fairness_delta = smart.jains_fairness_index - fcfs.jains_fairness_index
    print(f"  Jain's fairness index delta: {fairness_delta:+.4f}")
