"""
Slide-optimized version of Option 3 killer scenario plot.
Creates a clean, high-readability figure for presentation use.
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
            cpu = max(3.0, rng.normal(10.0, 1.5))
            speedup = max(1.02, rng.normal(1.08, 0.02))
            gpu = cpu / speedup
            mem = max(0.15, rng.normal(0.25, 0.03))
            jt = JobType.PREPROCESSING
        else:
            cpu = max(500.0, rng.normal(2600.0, 260.0))
            speedup = max(7.0, rng.normal(10.5, 1.0))
            gpu = cpu / speedup
            mem = max(0.80, rng.normal(1.30, 0.15))
            jt = JobType.TRAINING

        jobs.append(
            Job(
                job_type=jt,
                priority_class=PriorityClass.MEDIUM,
                cpu_exec_time=cpu,
                gpu_exec_time=gpu,
                gpu_memory_gb=mem,
                arrival_time=t,
            )
        )
    return jobs


def training_stats(completed):
    train = [j for j in completed if j.job_type == JobType.TRAINING and j.turnaround_time is not None]
    vals = np.array([j.turnaround_time for j in train], dtype=float)
    if len(vals) == 0:
        return 0.0, 0.0
    return float(np.mean(vals)), float(np.percentile(vals, 95))


def gpu_rate(completed, jt):
    items = [j for j in completed if j.job_type == jt]
    if not items:
        return 0.0
    return 100.0 * sum(1 for j in items if j.assigned_to == "gpu") / len(items)


def main():
    seeds = list(range(10))

    sjf_mk, smart_mk = [], []
    sjf_tm, smart_tm = [], []
    sjf_t95, smart_t95 = [], []
    sjf_pg, smart_pg = [], []
    sjf_tg, smart_tg = [], []

    for seed in seeds:
        jobs = generate_killer_workload(seed)
        sjf_m, sjf_c = run_simulation(jobs, num_gpus=1, num_cpus=16, scheduler_type="sjf")
        smart_m, smart_c = run_simulation(
            jobs,
            num_gpus=1,
            num_cpus=16,
            scheduler_type="smart",
            alpha_0=2.0,
            kappa=1.5,
        )

        s_mean, s_p95 = training_stats(sjf_c)
        m_mean, m_p95 = training_stats(smart_c)

        sjf_mk.append(sjf_m.makespan)
        smart_mk.append(smart_m.makespan)
        sjf_tm.append(s_mean)
        smart_tm.append(m_mean)
        sjf_t95.append(s_p95)
        smart_t95.append(m_p95)
        sjf_pg.append(gpu_rate(sjf_c, JobType.PREPROCESSING))
        smart_pg.append(gpu_rate(smart_c, JobType.PREPROCESSING))
        sjf_tg.append(gpu_rate(sjf_c, JobType.TRAINING))
        smart_tg.append(gpu_rate(smart_c, JobType.TRAINING))

    sjf_mk_m, smart_mk_m = float(np.mean(sjf_mk)), float(np.mean(smart_mk))
    sjf_tm_m, smart_tm_m = float(np.mean(sjf_tm)), float(np.mean(smart_tm))
    sjf_t95_m, smart_t95_m = float(np.mean(sjf_t95)), float(np.mean(smart_t95))
    sjf_pg_m, smart_pg_m = float(np.mean(sjf_pg)), float(np.mean(smart_pg))
    sjf_tg_m, smart_tg_m = float(np.mean(sjf_tg)), float(np.mean(smart_tg))

    mk_gain = (sjf_mk_m - smart_mk_m) / sjf_mk_m * 100.0
    t95_gain = (sjf_t95_m - smart_t95_m) / sjf_t95_m * 100.0

    plt.rcParams.update({
        "font.size": 14,
        "axes.titlesize": 18,
        "axes.labelsize": 15,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 13,
    })

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    x = np.arange(2)
    w = 0.35

    # Panel 1: mechanism
    b1 = axes[0].bar(x - w / 2, [sjf_pg_m, sjf_tg_m], w, label="SJF", color="#4C78A8")
    b2 = axes[0].bar(x + w / 2, [smart_pg_m, smart_tg_m], w, label="Smart", color="#F58518")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Preprocess", "Training"])
    axes[0].set_ylabel("GPU Assignment (%)")
    axes[0].set_title("Why Smart Wins")
    axes[0].legend(loc="upper right")
    axes[0].grid(axis="y", alpha=0.25)
    for bars in (b1, b2):
        for bar in bars:
            y = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, y + 0.8, f"{y:.1f}%", ha="center", va="bottom", fontsize=12)

    # Panel 2: training SLA
    b3 = axes[1].bar(x - w / 2, [sjf_tm_m, sjf_t95_m], w, label="SJF", color="#4C78A8")
    b4 = axes[1].bar(x + w / 2, [smart_tm_m, smart_t95_m], w, label="Smart", color="#F58518")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Train Mean TT", "Train p95 TT"])
    axes[1].set_ylabel("Seconds")
    axes[1].set_title("Training SLA")
    axes[1].grid(axis="y", alpha=0.25)
    for bars in (b3, b4):
        for bar in bars:
            y = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, y + 50, f"{y:.0f}", ha="center", va="bottom", fontsize=12)

    # Panel 3: system objective
    b5 = axes[2].bar(["SJF", "Smart"], [sjf_mk_m, smart_mk_m], color=["#4C78A8", "#F58518"])
    axes[2].set_ylabel("Seconds")
    axes[2].set_title("System Makespan")
    axes[2].grid(axis="y", alpha=0.25)
    for bar in b5:
        y = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width() / 2, y + 80, f"{y:.0f}", ha="center", va="bottom", fontsize=12)

    axes[2].text(
        0.5,
        max(sjf_mk_m, smart_mk_m) * 0.90,
        f"Smart makespan: +{mk_gain:.1f}%\nSmart training p95: +{t95_gain:.1f}%",
        ha="center",
        fontsize=13,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.95),
    )

    fig.suptitle("Option 3: Extreme Variance + 1 GPU Contention", fontsize=22, y=1.03)
    plt.tight_layout()
    plt.savefig("plots/smart_option3_killer_slide.png", dpi=220, bbox_inches="tight")

    print("Saved: plots/smart_option3_killer_slide.png")
    print(f"Smart makespan gain: {mk_gain:.2f}%")
    print(f"Smart training p95 gain: {t95_gain:.2f}%")


if __name__ == "__main__":
    main()
