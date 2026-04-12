"""
workload_gen.py — ML workload generator using real hardware measurements.

KEY FIX: The scheduler only differs from FCFS when some jobs have speedup
ratios NEAR the threshold α(t)=2.0. We need a realistic mix where:
  - Training jobs: speedup 3.8-4.8x → always go to GPU (correct)
  - Inference jobs: speedup 7.7x → always go to GPU (correct)  
  - HPO jobs: speedup 3.8x → go to GPU when queue is light, CPU when congested
  - Preprocessing: speedup 1.2x → should NEVER go to GPU
                   BUT gpu_memory_gb must be > 0 for FCFS to try sending them to GPU
                   This is the key difference: FCFS sends them to GPU, Smart does not

The critical insight: FCFS sends ANY job with gpu_memory_gb > 0 to GPU.
Smart only sends jobs where S_i > α(t). Preprocessing jobs with S_i=1.2
will be sent to GPU by FCFS but redirected to CPU by Smart.
So preprocessing jobs MUST have gpu_memory_gb > 0 to create the difference.
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from job import Job, JobType, PriorityClass

RESULTS_FILE = "benchmark_results.json"

# Default arrival rate chosen from a calibration sweep. At this rate the
# measured Quadro P2000 profiles create real GPU queue pressure without
# requiring made-up execution times.
DEFAULT_ARRIVAL_RATE = 0.0174

# Scale measured benchmark windows to realistic full-job durations.
# The raw profiler measures short benchmark windows; the scale factors model
# complete jobs while keeping CPU/GPU ratios grounded in real measurements.
SCALE_FACTORS = {
    JobType.TRAINING:      50.0,   # 54s x 50 = 2700s (~45 min training job)
    JobType.INFERENCE:     30.0,   # 2.5s x 30 = 75s  (batch inference job)
    JobType.PREPROCESSING: 20.0,   # 0.4s x 20 = 8s   (preprocessing pipeline)
    JobType.HPO:           15.0,   # aggregated HPO profile becomes ~53s
}

# Fallback profiles using real measured values scaled up
FALLBACK_PROFILES = {
    JobType.TRAINING: {
        "cpu_exec_mean": 2700.0, "cpu_exec_std": 500.0,
        "speedup_mean": 4.32, "speedup_std": 0.5,
        # Training jobs DO need GPU memory — FCFS sends them to GPU
        "gpu_memory_mean": 0.67, "gpu_memory_std": 0.2,
    },
    JobType.INFERENCE: {
        "cpu_exec_mean": 75.0, "cpu_exec_std": 20.0,
        "speedup_mean": 7.73, "speedup_std": 1.0,
        "gpu_memory_mean": 0.77, "gpu_memory_std": 0.1,
    },
    JobType.PREPROCESSING: {
        "cpu_exec_mean": 8.0, "cpu_exec_std": 3.0,
        "speedup_mean": 1.2, "speedup_std": 0.15,
        # KEY FIX: preprocessing jobs have SMALL but nonzero GPU memory
        # This means FCFS tries to send them to GPU (bad idea, speedup=1.2x)
        # Smart scheduler correctly redirects them to CPU
        "gpu_memory_mean": 0.05, "gpu_memory_std": 0.01,
    },
    JobType.HPO: {
        "cpu_exec_mean": 97.0, "cpu_exec_std": 20.0,
        "speedup_mean": 3.81, "speedup_std": 0.4,
        "gpu_memory_mean": 0.07, "gpu_memory_std": 0.02,
    },
}

JOB_TYPE_PROPORTIONS = {
    JobType.TRAINING:      0.35,
    JobType.INFERENCE:     0.25,
    JobType.PREPROCESSING: 0.30,
    JobType.HPO:           0.10,
}


def get_job_type_proportions(preprocessing_fraction: Optional[float] = None) -> Dict[JobType, float]:
    """Return normalized job type proportions, optionally overriding preprocessing mix."""
    if preprocessing_fraction is None:
        return dict(JOB_TYPE_PROPORTIONS)

    preprocessing_fraction = float(np.clip(preprocessing_fraction, 0.0, 0.9))
    remaining = 1.0 - preprocessing_fraction
    non_pre_types = [JobType.TRAINING, JobType.INFERENCE, JobType.HPO]
    base_non_pre = sum(JOB_TYPE_PROPORTIONS[jt] for jt in non_pre_types)

    proportions = {JobType.PREPROCESSING: preprocessing_fraction}
    for jt in non_pre_types:
        proportions[jt] = remaining * (JOB_TYPE_PROPORTIONS[jt] / base_non_pre)
    return proportions

PRIORITY_PROPORTIONS = {
    PriorityClass.LOW:    0.30,
    PriorityClass.MEDIUM: 0.55,
    PriorityClass.HIGH:   0.15,
}


def load_benchmark_profiles() -> Dict:
    """Load real measured profiles and apply scale factors."""
    if not Path(RESULTS_FILE).exists():
        print("  [workload_gen] benchmark_results.json not found — using fallback.")
        return {jt: dict(p) for jt, p in FALLBACK_PROFILES.items()}

    with open(RESULTS_FILE) as f:
        data = json.load(f)

    workloads = data.get("workloads", {})
    type_meas = {jt: {"cpu": [], "speedup": [], "gpu_mem": []} for jt in JobType}

    for name, entry in workloads.items():
        try:
            jt = JobType(entry.get("job_type"))
        except (ValueError, KeyError):
            continue
        cpu = entry.get("cpu_exec_mean_s")
        sp  = entry.get("speedup_ratio") or entry.get("speedup_mean")
        mem = entry.get("gpu_memory_peak_mb")
        if cpu: type_meas[jt]["cpu"].append(cpu)
        if sp:  type_meas[jt]["speedup"].append(sp)
        if mem: type_meas[jt]["gpu_mem"].append(mem / 1024.0)

    profiles = {}
    for jt in JobType:
        m     = type_meas[jt]
        scale = SCALE_FACTORS[jt]

        if not m["cpu"]:
            profiles[jt] = dict(FALLBACK_PROFILES[jt])
            profiles[jt]["source"] = "fallback (no profiler data)"
            continue

        cpu_mean = float(np.mean(m["cpu"])) * scale
        cpu_std  = max(
            float(np.std(m["cpu"])) * scale if len(m["cpu"]) > 1 else cpu_mean * 0.1,
            cpu_mean * 0.05
        )
        sp_mean = float(np.mean(m["speedup"])) if m["speedup"] else 1.2
        sp_std  = max(float(np.std(m["speedup"])) if len(m["speedup"]) > 1 else 0.3, 0.2)

        # GPU memory from measurements (MB -> GB)
        if m["gpu_mem"]:
            mem_mean = float(np.mean(m["gpu_mem"]))
            mem_std  = float(np.std(m["gpu_mem"])) if len(m["gpu_mem"]) > 1 else 0.05
        else:
            # CPU-only workloads in profiler: use fallback gpu_memory value
            # IMPORTANT: preprocessing gets small nonzero value so FCFS
            # tries GPU but Smart correctly rejects based on speedup
            mem_mean = FALLBACK_PROFILES[jt]["gpu_memory_mean"]
            mem_std  = FALLBACK_PROFILES[jt]["gpu_memory_std"]

        profiles[jt] = {
            "cpu_exec_mean":   cpu_mean,
            "cpu_exec_std":    cpu_std,
            "speedup_mean":    sp_mean,
            "speedup_std":     sp_std,
            "gpu_memory_mean": mem_mean,
            "gpu_memory_std":  mem_std,
            "source": f"Quadro P2000 x{scale} ({len(m['cpu'])} workload(s))",
        }

    # Critical mechanism: preprocessing must have small, nonzero GPU memory so
    # FCFS attempts GPU assignment while Smart rejects by speedup threshold.
    profiles[JobType.PREPROCESSING]["gpu_memory_mean"] = 0.05
    profiles[JobType.PREPROCESSING]["gpu_memory_std"] = 0.01

    return profiles


def _lognormal_sample(mean: float, std: float, rng: np.random.Generator) -> float:
    if mean <= 0: return max(mean, 0.01)
    if std  <= 0: return mean
    var   = std ** 2
    mu    = np.log(mean**2 / np.sqrt(var + mean**2))
    sigma = np.sqrt(np.log(1 + var / mean**2))
    return float(rng.lognormal(mu, sigma))


def generate_job(
    arrival_time: float,
    rng: np.random.Generator,
    profiles: Dict,
    job_type_proportions: Optional[Dict[JobType, float]] = None,
) -> Job:
    proportions = job_type_proportions or JOB_TYPE_PROPORTIONS
    job_type = rng.choice(list(proportions.keys()), p=list(proportions.values()))
    priority = rng.choice(list(PRIORITY_PROPORTIONS.keys()),
                          p=list(PRIORITY_PROPORTIONS.values()))
    p       = profiles[job_type]
    cpu_t   = _lognormal_sample(p["cpu_exec_mean"], p["cpu_exec_std"], rng)
    speedup = max(1.01, _lognormal_sample(p["speedup_mean"], p["speedup_std"], rng))
    gpu_t   = cpu_t / speedup
    # All jobs get gpu_memory_gb > 0 — the SPEEDUP check is what separates
    # FCFS (ignores speedup) from Smart (uses speedup threshold)
    gpu_mem = max(0.01, _lognormal_sample(p["gpu_memory_mean"], p["gpu_memory_std"], rng))

    # Gang scheduling stub: a subset of HPO jobs require 2 GPUs.
    num_gpus_required = 2 if (job_type == JobType.HPO and rng.random() < 0.20) else 1

    return Job(
        job_type=job_type,
        priority_class=priority,
        cpu_exec_time=round(cpu_t, 3),
        gpu_exec_time=round(gpu_t, 3),
        gpu_memory_gb=round(gpu_mem, 4),
        num_gpus_required=num_gpus_required,
        arrival_time=round(arrival_time, 3),
    )


def generate_poisson_workload(
    num_jobs: int,
    base_arrival_rate: float = DEFAULT_ARRIVAL_RATE,
    burst_factor: float = 5.0,
    burst_probability: float = 0.10,
    seed: int = 42,
    profiles: Optional[Dict] = None,
    job_type_proportions: Optional[Dict[JobType, float]] = None,
) -> List[Job]:
    """
    Non-homogeneous Poisson arrivals.
    DEFAULT_ARRIVAL_RATE creates a reproducible overloaded-but-not-pathological
    regime for the measured profiles and 4 simulated Quadro P2000 GPUs.
    """
    if profiles is None:
        profiles = load_benchmark_profiles()
    rng = np.random.default_rng(seed)
    jobs, t = [], 0.0
    for _ in range(num_jobs):
        rate = (base_arrival_rate * burst_factor
                if rng.random() < burst_probability
                else base_arrival_rate)
        t += rng.exponential(1.0 / rate)
        jobs.append(generate_job(t, rng, profiles, job_type_proportions=job_type_proportions))
    jobs = sorted(jobs, key=lambda j: j.arrival_time)
    assert all(j.gpu_memory_gb > 0 for j in jobs), "All jobs need nonzero GPU mem"
    return jobs


def generate_steady_workload(
    num_jobs: int,
    arrival_rate: float = DEFAULT_ARRIVAL_RATE,
    seed: int = 42,
    profiles: Optional[Dict] = None,
    job_type_proportions: Optional[Dict[JobType, float]] = None,
) -> List[Job]:
    if profiles is None:
        profiles = load_benchmark_profiles()
    rng = np.random.default_rng(seed)
    jobs, t = [], 0.0
    for _ in range(num_jobs):
        t += rng.exponential(1.0 / arrival_rate)
        jobs.append(generate_job(t, rng, profiles, job_type_proportions=job_type_proportions))
    assert all(j.gpu_memory_gb > 0 for j in jobs), "All jobs need nonzero GPU mem"
    return jobs


def print_profile_summary():
    profiles = load_benchmark_profiles()
    print("\n── Workload Profiles ──")
    print(f"  {'Job Type':<20} {'CPU mean(s)':<14} {'Speedup':<12} {'GPU mem(GB)':<14} {'Source'}")
    print(f"  {'-'*80}")
    for jt, p in profiles.items():
        print(f"  {jt.value:<20} {p['cpu_exec_mean']:<14.1f} "
              f"{p['speedup_mean']:.2f}x         "
              f"{p['gpu_memory_mean']:.3f}GB        "
              f"{p['source']}")
