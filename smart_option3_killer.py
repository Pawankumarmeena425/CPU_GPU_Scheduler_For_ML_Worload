"""
Option 3: Killer scenario where Smart dominates.

Workload design (extreme speedup variance + contention):
- 90% preprocessing jobs with low GPU speedup (~1.08x)
- 10% training jobs with high GPU speedup (~10.5x)
- Single-GPU cluster to force contention

Expected behavior:
- SJF uses GPU for many short preprocessing jobs (because they are shortest)
- Smart rejects low-speedup jobs for GPU (alpha threshold), preserving GPU for training
- Smart improves training tail latency and overall makespan
"""

import numpy as np
import matplotlib.pyplot as plt

from job import Job, JobType, PriorityClass
from simulator import run_simulation


def generate_killer_workload(seed: int, num_jobs: int = 400, prep_ratio: float = 0.90, arrival_rate: float = 0.40):
    rng = np.random.default_rng(seed)
    t = 0.0
    jobs = []

    for _ in range(num_jobs):
        t += rng.exponential(1.0 / arrival_rate)

        if rng.random() < prep_ratio:
            # Low-speedup jobs that should stay on CPU.
            cpu = max(3.0, rng.normal(10.0, 1.5))
            speedup = max(1.02, rng.normal(1.08, 0.02))
            gpu = cpu / speedup
            mem = max(0.15, rng.normal(0.25, 0.03))
            job_type = JobType.PREPROCESSING
        else:
            # High-speedup jobs that should prefer GPU strongly.
            cpu = max(500.0, rng.normal(2600.0, 260.0))
            speedup = max(7.0, rng.normal(10.5, 1.0))
            gpu = cpu / speedup
            mem = max(0.80, rng.normal(1.30, 0.15))
            job_type = JobType.TRAINING

        jobs.append(
            Job(
                job_type=job_type,
                priority_class=PriorityClass.MEDIUM,
                cpu_exec_time=cpu,
                gpu_exec_time=gpu,
                gpu_memory_gb=mem,
                arrival_time=t,
            )
        )

    return jobs


def training_turnaround_stats(completed_jobs):
    train_jobs = [j for j in completed_jobs if j.job_type == JobType.TRAINING and j.turnaround_time is not None]
    vals = np.array([j.turnaround_time for j in train_jobs], dtype=float)
    if len(vals) == 0:
        return 0.0, 0.0
    return float(np.mean(vals)), float(np.percentile(vals, 95))


def gpu_assignment_rate(completed_jobs, job_type: JobType):
    type_jobs = [j for j in completed_jobs if j.job_type == job_type]
    if not type_jobs:
        return 0.0
    gpu_jobs = sum(1 for j in type_jobs if j.assigned_to == "gpu")
    return gpu_jobs / len(type_jobs)


def main():
    seeds = list(range(10))

    sjf_makespan = []
    smart_makespan = []
    sjf_train_mean = []
    smart_train_mean = []
    sjf_train_p95 = []
    smart_train_p95 = []
    sjf_prep_gpu_rate = []
    smart_prep_gpu_rate = []
    sjf_train_gpu_rate = []
    smart_train_gpu_rate = []

    print("Running Option 3 killer scenario (10 seeds)...")

    for seed in seeds:
        jobs = generate_killer_workload(seed=seed)

        sjf_metrics, sjf_completed = run_simulation(
            jobs,
            num_gpus=1,
            num_cpus=16,
            scheduler_type="sjf",
        )
        smart_metrics, smart_completed = run_simulation(
            jobs,
            num_gpus=1,
            num_cpus=16,
            scheduler_type="smart",
            alpha_0=2.0,
            kappa=1.5,
        )

        s_mean, s_p95 = training_turnaround_stats(sjf_completed)
        m_mean, m_p95 = training_turnaround_stats(smart_completed)

        sjf_makespan.append(sjf_metrics.makespan)
        smart_makespan.append(smart_metrics.makespan)
        sjf_train_mean.append(s_mean)
        smart_train_mean.append(m_mean)
        sjf_train_p95.append(s_p95)
        smart_train_p95.append(m_p95)

        sjf_prep_gpu_rate.append(gpu_assignment_rate(sjf_completed, JobType.PREPROCESSING))
        smart_prep_gpu_rate.append(gpu_assignment_rate(smart_completed, JobType.PREPROCESSING))
        sjf_train_gpu_rate.append(gpu_assignment_rate(sjf_completed, JobType.TRAINING))
        smart_train_gpu_rate.append(gpu_assignment_rate(smart_completed, JobType.TRAINING))

    # Aggregate means
    sjf_mk = float(np.mean(sjf_makespan))
    smart_mk = float(np.mean(smart_makespan))
    sjf_tm = float(np.mean(sjf_train_mean))
    smart_tm = float(np.mean(smart_train_mean))
    sjf_t95 = float(np.mean(sjf_train_p95))
    smart_t95 = float(np.mean(smart_train_p95))

    sjf_pg = float(np.mean(sjf_prep_gpu_rate)) * 100.0
    smart_pg = float(np.mean(smart_prep_gpu_rate)) * 100.0
    sjf_tg = float(np.mean(sjf_train_gpu_rate)) * 100.0
    smart_tg = float(np.mean(smart_train_gpu_rate)) * 100.0

    makespan_gain = (sjf_mk - smart_mk) / sjf_mk * 100.0
    train_mean_gain = (sjf_tm - smart_tm) / sjf_tm * 100.0
    train_p95_gain = (sjf_t95 - smart_t95) / sjf_t95 * 100.0

    print("\nOption 3 summary (means over 10 seeds):")
    print(f"  Makespan: SJF={sjf_mk:.1f}s, Smart={smart_mk:.1f}s, Smart gain={makespan_gain:.2f}%")
    print(f"  Training mean turnaround: SJF={sjf_tm:.1f}s, Smart={smart_tm:.1f}s, Smart gain={train_mean_gain:.2f}%")
    print(f"  Training p95 turnaround:  SJF={sjf_t95:.1f}s, Smart={smart_t95:.1f}s, Smart gain={train_p95_gain:.2f}%")
    print(f"  Preprocessing GPU rate:   SJF={sjf_pg:.1f}%, Smart={smart_pg:.1f}%")
    print(f"  Training GPU rate:        SJF={sjf_tg:.1f}%, Smart={smart_tg:.1f}%")

    # Presentation plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # (A) Mechanism: GPU assignment by job type
    labels = ["Preprocessing", "Training"]
    x = np.arange(len(labels))
    width = 0.35
    sjf_rates = [sjf_pg, sjf_tg]
    smart_rates = [smart_pg, smart_tg]

    b1 = axes[0].bar(x - width / 2, sjf_rates, width, label="SJF", color="#4C78A8")
    b2 = axes[0].bar(x + width / 2, smart_rates, width, label="Smart", color="#F58518")
    axes[0].set_title("Mechanism: GPU Assignment")
    axes[0].set_ylabel("Jobs Assigned to GPU (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)

    # (B) Critical objective: training tail latency
    labels2 = ["Training Mean TT", "Training p95 TT"]
    x2 = np.arange(len(labels2))
    sjf_lat = [sjf_tm, sjf_t95]
    smart_lat = [smart_tm, smart_t95]

    b3 = axes[1].bar(x2 - width / 2, sjf_lat, width, label="SJF", color="#4C78A8")
    b4 = axes[1].bar(x2 + width / 2, smart_lat, width, label="Smart", color="#F58518")
    axes[1].set_title("Critical SLA: Training Turnaround")
    axes[1].set_ylabel("Seconds")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(labels2)
    axes[1].grid(axis="y", alpha=0.25)

    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h, f"{h:.0f}", ha="center", va="bottom", fontsize=9)

    # (C) System objective: makespan
    b5 = axes[2].bar(["SJF", "Smart"], [sjf_mk, smart_mk], color=["#4C78A8", "#F58518"])
    axes[2].set_title("System Objective: Makespan")
    axes[2].set_ylabel("Seconds")
    axes[2].grid(axis="y", alpha=0.25)

    for bar in b5:
        h = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width() / 2, h, f"{h:.0f}", ha="center", va="bottom", fontsize=10)

    fig.suptitle(
        "Option 3 (Killer Scenario): Smart Dominates by Reserving GPU for High-Speedup Jobs",
        fontsize=14,
        y=1.02,
    )

    axes[2].text(
        0.5,
        max(sjf_mk, smart_mk) * 0.92,
        f"Smart makespan gain: {makespan_gain:.1f}%\nTraining p95 gain: {train_p95_gain:.1f}%",
        ha="center",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.9),
    )

    plt.tight_layout()
    plt.savefig("plots/smart_option3_killer.png", dpi=160, bbox_inches="tight")
    print("\nSaved: plots/smart_option3_killer.png")


if __name__ == "__main__":
    main()
