"""
generate_plots_report.py — Generate architecture diagram and profiling plots.
Run: python generate_plots_report.py
"""

import os, json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

os.makedirs("plots", exist_ok=True)

# ─── Colors ───────────────────────────────────────────────────────────────────
TEAL   = "#1D9E75"
PURPLE = "#7F77DD"
BLUE   = "#378ADD"
AMBER  = "#BA7517"
GRAY   = "#5F5E5A"
WHITE  = "#FFFFFF"
BG     = "#F4F3EE"

# ─────────────────────────────────────────────────────────────────────────────
# Architecture Diagram
# ─────────────────────────────────────────────────────────────────────────────
def make_arch_diagram():
    fig, ax = plt.subplots(figsize=(18, 10))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 10)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    def box(x, y, w, h, fc, title, lines=None, title_fs=9.5, line_fs=7.8):
        r = FancyBboxPatch((x, y), w, h,
                           boxstyle="round,pad=0.12",
                           facecolor=fc, edgecolor="white",
                           linewidth=2, zorder=3)
        ax.add_patch(r)
        if lines:
            ax.text(x + w/2, y + h - 0.38, title,
                    ha="center", va="top", fontsize=title_fs,
                    fontweight="bold", color="white", zorder=5)
            body = "\n".join(lines)
            ax.text(x + w/2, y + h - 0.72, body,
                    ha="center", va="top", fontsize=line_fs,
                    color="white", alpha=0.92, zorder=5, linespacing=1.55)
        else:
            ax.text(x + w/2, y + h/2, title,
                    ha="center", va="center", fontsize=title_fs,
                    fontweight="bold", color="white", zorder=5)

    def layer(x, y, w, h, color, label):
        r = FancyBboxPatch((x, y), w, h,
                           boxstyle="round,pad=0.2",
                           facecolor=BG, edgecolor=color,
                           linewidth=2, linestyle="--", zorder=1)
        ax.add_patch(r)
        ax.text(x + 0.18, y + h - 0.08, label,
                ha="left", va="top", fontsize=8.5,
                fontweight="bold", color=color, zorder=2)

    def arrow(x1, y1, x2, y2, color="#444441"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color,
                                   lw=2, mutation_scale=14), zorder=6)

    # ── Layer backgrounds ────────────────────────────────────────────────────
    layer(0.2,  5.2, 4.6,  4.5, TEAL,   "Layer 1 — Profiling")
    layer(5.1,  5.2, 5.2,  4.5, PURPLE, "Layer 2 — Workload Generation")
    layer(5.1,  0.3, 5.2,  4.6, BLUE,   "Layer 3 — Scheduling (SimPy)")
    layer(10.6, 0.3, 7.1,  9.4, AMBER,  "Layer 4 — Evaluation & Output")

    # ── Layer 1 ───────────────────────────────────────────────────────────────
    box(0.5, 7.0, 2.0, 2.4, TEAL, "Real ML Workloads",
        ["ResNet-18 training",
         "LSTM LM training",
         "ResNet-50 inference",
         "CNN HPO trial",
         "BERT tokenizer / PCA"])

    box(2.7, 7.0, 1.9, 2.4, TEAL, "Quadro P2000",
        ["CUDA 12.1 / 4.91 GB",
         "2 warmup runs",
         "5 timed runs",
         "cuda.synchronize()",
         "peak VRAM tracked"])

    arrow(2.5, 8.2, 2.7, 8.2, TEAL)

    box(0.5, 5.5, 4.1, 1.2, AMBER, "benchmark_results.json",
        ["cpu_exec_mean_s · gpu_exec_mean_s · speedup_ratio · gpu_memory_peak_mb"])
    arrow(2.55, 7.0, 2.55, 6.7, AMBER)

    # ── Layer 2 ───────────────────────────────────────────────────────────────
    box(5.3, 7.0, 2.2, 2.4, PURPLE, "LogNormal Fitting",
        ["fit measured mean ± std",
         "per job type",
         "scale to realistic",
         "job durations"])

    box(7.7, 7.0, 2.3, 2.4, PURPLE, "Job Stream Generator",
        ["non-homogeneous",
         "Poisson arrivals",
         "Alibaba PAI calibrated",
         "burst factor 5×"])

    arrow(7.5,  8.2, 7.7, 8.2, PURPLE)
    arrow(4.6,  6.1, 5.3, 7.8, AMBER)

    # ── Layer 3 ───────────────────────────────────────────────────────────────
    box(5.3, 2.7, 2.1, 1.8, GRAY, "FCFS Scheduler",
        ["arrival order only",
         "no intelligence",
         "baseline reference"])

    box(7.7, 2.7, 2.3, 1.8, BLUE, "Smart Scheduler",
        ["α(t) = α₀ + κ·Qg/G",
         "queue-adaptive",
         "priority + aging"])

    box(5.3, 0.6, 4.7, 1.8, BLUE, "SimPy Resource Pools",
        ["4 GPU slots · 16 CPU slots",
         "GPU memory tracking per slot (4.91 GB total)",
         "job blocking on resource contention"])

    arrow(6.4, 5.4, 6.4, 4.5, PURPLE)
    arrow(8.85,5.4, 8.85,4.5, PURPLE)
    arrow(6.4, 2.7, 6.4, 2.4, GRAY)
    arrow(8.85,2.7, 8.85,2.4, GRAY)

    # ── Layer 4 ───────────────────────────────────────────────────────────────
    box(10.8, 7.5, 3.1, 1.9, AMBER, "Metrics Engine",
        ["avg weighted completion time",
         "mean queue waiting time",
         "GPU / CPU utilization",
         "Jain's Fairness Index"])

    box(14.1, 7.5, 3.3, 1.9, AMBER, "Sensitivity Analysis",
        ["α₀ sweep: 1.0 → 5.0",
         "κ sweep (planned)",
         "5 random seeds",
         "confidence intervals"])

    box(10.8, 4.8, 3.1, 2.4, AMBER, "Comparison Plots",
        ["completion_comparison.png",
         "utilization_comparison.png",
         "fairness_comparison.png",
         "per_type_breakdown.png"])

    box(14.1, 4.8, 3.3, 2.4, AMBER, "Analysis Plots",
        ["speedup_distribution.png",
         "sensitivity_alpha.png",
         "profiling_bar_chart.png",
         "architecture_diagram.png"])

    box(10.8, 0.6, 6.6, 3.9, GRAY, "Output Files",
        ["benchmark_results.json",
         "profiling_report.txt",
         "plots/*.png  (7 figures)",
         "simulation metrics summary"])

    arrow(10.1, 3.8,  10.8, 6.0,  BLUE)
    arrow(10.1, 1.5,  10.8, 1.5,  BLUE)
    arrow(12.35,7.5,  12.35,7.2,  AMBER)
    arrow(15.75,7.5,  15.75,7.2,  AMBER)
    arrow(12.35,4.8,  12.35,4.5,  AMBER)
    arrow(15.75,4.8,  15.75,4.5,  AMBER)

    ax.text(9.0, 9.75,
            "System Architecture — Intelligent GPU/CPU Scheduler",
            ha="center", va="center", fontsize=14,
            fontweight="bold", color="#2C2C2A")

    plt.tight_layout(pad=0.2)
    plt.savefig("plots/architecture_diagram.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close()
    print("Saved: plots/architecture_diagram.png")


# ─────────────────────────────────────────────────────────────────────────────
# Profiling Bar Chart
# ─────────────────────────────────────────────────────────────────────────────
def make_profiling_bar_chart():
    if not os.path.exists("benchmark_results.json"):
        print("  SKIP profiling_bar_chart — run profiler.py first")
        return

    with open("benchmark_results.json") as f:
        data = json.load(f)
    workloads = data["workloads"]

    name_labels = {
        "resnet18_training":  "ResNet-18\nTraining",
        "lstm_lm_training":   "LSTM LM\nTraining",
        "resnet50_inference": "ResNet-50\nInference",
        "cnn_hpo_trial":      "CNN HPO\nTrial",
    }
    names, cpu_t, gpu_t, speedups = [], [], [], []
    for key, label in name_labels.items():
        if key in workloads and workloads[key].get("gpu_exec_mean_s"):
            w = workloads[key]
            sp = w.get("speedup_ratio") or w.get("speedup_mean")
            if not sp:
                continue
            names.append(label)
            cpu_t.append(w["cpu_exec_mean_s"])
            gpu_t.append(w["gpu_exec_mean_s"])
            speedups.append(sp)

    if not names:
        print("  SKIP profiling_bar_chart — no GPU workloads in benchmark_results.json")
        return

    x = np.arange(len(names))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle("Measured Execution Times — Quadro P2000",
                 fontsize=12, fontweight="bold")

    ax = axes[0]
    ax.bar(x - w/2, cpu_t, w, label="CPU",  color="#E74C3C", edgecolor="white")
    ax.bar(x + w/2, gpu_t, w, label="GPU",  color="#2ECC71", edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Execution Time (s, log scale)"); ax.set_yscale("log")
    ax.set_title("CPU vs GPU Time"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(ax.patches[:len(names)],  cpu_t):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.1,
                f"{val:.1f}s", ha="center", fontsize=8, color="#C0392B", fontweight="bold")
    for bar, val in zip(ax.patches[len(names):], gpu_t):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.1,
                f"{val:.2f}s", ha="center", fontsize=8, color="#1A8A4A", fontweight="bold")

    ax2 = axes[1]
    colors = ["#378ADD" if s > 5 else "#BA7517" if s > 3 else "#888780" for s in speedups]
    bars = ax2.bar(x, speedups, 0.5, color=colors, edgecolor="white")
    ax2.axhline(2.0, color="red", ls="--", lw=1.5, label="α₀ = 2.0")
    ax2.set_xticks(x); ax2.set_xticklabels(names, fontsize=9)
    ax2.set_ylabel("Speedup  S_i = t_cpu / t_gpu")
    ax2.set_title("GPU Speedup Ratio"); ax2.legend(); ax2.grid(axis="y", alpha=0.3)
    for bar, sp in zip(bars, speedups):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
                 f"{sp:.2f}×", ha="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig("plots/profiling_bar_chart.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close()
    print("Saved: plots/profiling_bar_chart.png")


# ─────────────────────────────────────────────────────────────────────────────
# Speedup Distribution
# ─────────────────────────────────────────────────────────────────────────────
def make_speedup_distribution():
    if not os.path.exists("benchmark_results.json"):
        print("  SKIP speedup_distribution — run profiler.py first")
        return

    with open("benchmark_results.json") as f:
        data = json.load(f)
    w = data["workloads"]
    rng = np.random.default_rng(42)

    def sp(key, default):
        return w[key].get("speedup_ratio") or w[key].get("speedup_mean", default) if key in w else default

    type_data = {
        "Training":      ([sp("resnet18_training", 4.76), sp("lstm_lm_training", 3.89)], "#378ADD"),
        "Inference":     ([sp("resnet50_inference", 7.73)],                               "#9B59B6"),
        "HPO Trials":    ([sp("cnn_hpo_trial", 3.81)],                                   "#1ABC9C"),
        "Preprocessing": ([1.3, 1.2],                                                     "#E67E22"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.suptitle("GPU Speedup Ratio Distribution by Job Type", fontsize=12, fontweight="bold")

    for ax, (jtype, (centers, color)) in zip(axes.flatten(), type_data.items()):
        samples = []
        for c in centers:
            samples.extend(rng.lognormal(np.log(c), 0.15, 300).tolist())
        ax.hist(samples, bins=30, color=color, edgecolor="white", alpha=0.85)
        ax.axvline(2.0, color="red", ls="--", lw=1.8, label="α₀ = 2.0")
        for c in centers:
            ax.axvline(c, color="black", ls=":", lw=1.2, alpha=0.7)
            ax.text(c + 0.08, ax.get_ylim()[1]*0.75, f"{c:.2f}×",
                    fontsize=8, va="top", fontweight="bold")
        ax.set_title(jtype, fontsize=10, fontweight="bold")
        ax.set_xlabel("Speedup S_i"); ax.set_ylabel("Frequency")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("plots/speedup_distribution.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close()
    print("Saved: plots/speedup_distribution.png")


if __name__ == "__main__":
    print("Generating report figures...")
    make_arch_diagram()
    make_profiling_bar_chart()
    make_speedup_distribution()
    print("Done. Run 'python main.py' for remaining plots.")