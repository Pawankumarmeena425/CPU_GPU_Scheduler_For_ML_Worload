# Intelligent GPU/CPU Scheduler for ML Workloads

Discrete-event simulation and real-workload profiling framework for comparing cluster scheduling policies on mixed ML jobs.

## Overview

This project models a shared CPU/GPU cluster and evaluates scheduling strategies for heterogeneous machine learning workloads.

Implemented components:
- Real workload profiler on GPU/CPU (`profiler.py`)
- Workload generation from measured profiles (`workload_gen.py`)
- SimPy-based cluster simulation (`simulator.py`, `cluster.py`)
- Schedulers:
  - FCFS baseline (`scheduler_fcfs.py`)
  - SJF baseline (`scheduler_sjf.py`)
  - Smart dynamic-threshold scheduler (`scheduler_smart.py`)
- Metrics, repeated experiments, and plotting (`metrics.py`, `evaluate.py`, `plots.py`)

## Repository Structure

- `profiler.py`: Benchmarks training/inference/preprocessing/HPO workloads
- `benchmark_results.json`: Saved profiler outputs used by simulation
- `workload_gen.py`: Generates synthetic job arrivals and durations
- `simulator.py`: Runs scheduler simulations on identical workloads
- `metrics.py`: Computes completion, waiting, utilization, fairness metrics
- `evaluate.py`: Multi-seed experiments + confidence intervals
- `plots.py`: Saves comparison and analysis figures under `plots/`
- `main.py`: End-to-end experiment runner

## Requirements

Python 3.10+ (tested with 3.12).

Install dependencies:

```bash
pip install -r requirements.txt
```

For GPU profiling with NVIDIA CUDA, install CUDA-matched PyTorch wheels.
Example for CUDA 12.1:

```bash
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision
```

## Quick Start

### 1) Run the profiler (real measurements)

```bash
python profiler.py
```

Output files:
- `benchmark_results.json`
- `profiling_report.txt`

Notes:
- This can take significant time depending on hardware.
- If interrupted (`Exit Code 130`), rerun to complete all workloads.

### 2) Run full scheduler evaluation

```bash
python main.py
```

This runs FCFS, SJF, and Smart scheduler experiments and generates plots.

## Typical Workflow

1. Profile workloads on the target machine (`profiler.py`)
2. Generate comparable workload streams from measured profiles
3. Run simulation for each scheduler on identical seeds
4. Compare:
   - Avg weighted completion time
   - Avg turnaround/waiting time
   - GPU/CPU utilization
   - Jain fairness index
5. Review generated figures in `plots/`

## Main Commands

```bash
# Full profiling run
python profiler.py

# End-to-end experiments + plots
python main.py

# Optional standalone evaluation module
python evaluate.py
```

## Output Artifacts

- Metrics printed in terminal from `main.py`
- Plot images written to `plots/`
- Profiling outputs in root directory

## Presentation Tips

For final presentation/demo:
- Show CUDA availability first:
  - `python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"`
- Run `main.py` and present side-by-side FCFS vs SJF vs Smart metrics
- Use plots from `plots/` for mechanism and performance comparison

## Troubleshooting

- `ModuleNotFoundError: No module named 'torch'`
  - Install PyTorch into the same environment used to run scripts.
- Profiler starts but reports `GPU: None`
  - Install CUDA-compatible torch/torchvision wheels.
  - Verify with `torch.cuda.is_available()`.
- `torch.OutOfMemoryError` during MobileNet training profiling
  - The profiler now uses adaptive MobileNet batch-size fallback on CUDA.
  - If VRAM is constrained by other processes, close them and rerun.
- Slow profiler runtime
  - CPU training workloads can be slow; MobileNet profiling is tuned to a smaller
    profiling window by default to keep run time practical.

## License

Add your preferred license file if needed.
