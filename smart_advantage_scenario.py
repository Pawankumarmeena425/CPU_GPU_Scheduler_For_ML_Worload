"""
Demonstrate Smart scheduler advantage: Mixed heterogeneous workload.

Scenario: Cluster with mostly small inference jobs + occasional heavy training jobs
- 80% small inference (10-20s, speedup 7.7x)
- 20% large training (1500-2000s, speedup 4.3x)

Hypothesis: SJF starves training on CPU; Smart reserves GPU for high-speedup training.
Result metric: Average waiting time for LARGE jobs (where starvation matters)
"""

import json
import numpy as np
from copy import deepcopy
from workload_gen import load_benchmark_profiles, DEFAULT_ARRIVAL_RATE
from simulator import run_comparative_experiment
from job import Job, JobType, PriorityClass
import matplotlib.pyplot as plt

def generate_mixed_heterogeneous_workload(seed=42):
    """
    Generate workload with:
    - 80% small inference jobs (quick, high speedup)
    - 20% large training jobs (slow, moderate speedup, need GPU)
    """
    profiles = load_benchmark_profiles()
    rng = np.random.default_rng(seed)
    
    jobs = []
    t = 0.0
    
    num_jobs = 300
    
    for _ in range(num_jobs):
        # Poisson arrivals
        t += rng.exponential(1.0 / DEFAULT_ARRIVAL_RATE)
        
        # 80% inference (small, fast), 20% training (large, slow)
        if rng.random() < 0.80:
            # Small inference job
            job_type = JobType.INFERENCE
            profile = profiles[job_type]
            # Use baseline durations (small jobs)
            cpu_time = profile['cpu_exec_mean'] + rng.normal(0, profile['cpu_exec_std'])
        else:
            # Large training job (6x heavier than normal)
            job_type = JobType.TRAINING
            profile = profiles[job_type]
            cpu_time = profile['cpu_exec_mean'] * 6.0 + rng.normal(0, profile['cpu_exec_std'])  # Make it heavy
        
        speedup = profile['speedup_mean'] + rng.normal(0, profile['speedup_std'])
        gpu_mem = profile['gpu_memory_mean'] + rng.normal(0, profile['gpu_memory_std'])
        
        # Calculate GPU time from CPU time and speedup
        gpu_time = max(1.0, cpu_time / max(1.1, speedup))
        
        jobs.append(Job(
            job_type=job_type,
            priority_class=PriorityClass.MEDIUM,
            cpu_exec_time=max(1.0, cpu_time),
            gpu_exec_time=gpu_time,
            gpu_memory_gb=max(0.1, gpu_mem),
            arrival_time=t,
        ))
    
    return sorted(jobs, key=lambda j: j.arrival_time)

def classify_job_size(job):
    """Classify jobs as small or large based on CPU time"""
    return "large" if job.cpu_exec_time > 500 else "small"

def analyze_scheduler_by_job_size(metrics, jobs):
    """Compute metrics for large vs small jobs separately"""
    small_jobs = [j for j in jobs if classify_job_size(j) == "small"]
    large_jobs = [j for j in jobs if classify_job_size(j) == "large"]
    
    # Get completion events for each job
    job_times = {event.job_id: event.completion_time for event in metrics.completion_events}
    
    small_waiting = [
        job_times[j.job_id] - j.arrival_time - j.gpu_exec_time
        for j in small_jobs if j.job_id in job_times
    ]
    
    large_waiting = [
        job_times[j.job_id] - j.arrival_time - j.gpu_exec_time
        for j in large_jobs if j.job_id in job_times
    ]
    
    return {
        'small_avg_wait': np.mean(small_waiting) if small_waiting else 0,
        'large_avg_wait': np.mean(large_waiting) if large_waiting else 0,
        'small_max_wait': np.max(small_waiting) if small_waiting else 0,
        'large_max_wait': np.max(large_waiting) if large_waiting else 0,
        'small_count': len(small_jobs),
        'large_count': len(large_jobs),
    }

print("=" * 80)
print("SMART SCHEDULER ADVANTAGE: Mixed Heterogeneous Workload")
print("=" * 80)
print("\nScenario: 80% small inference (10s) + 20% large training (3000s)")
print("Question: Does SJF starve large training jobs on CPU?")
print()

# Generate mixed workload
jobs = generate_mixed_heterogeneous_workload(seed=42)

print(f"Generated {len(jobs)} jobs:")
small_count = sum(1 for j in jobs if classify_job_size(j) == "small")
large_count = sum(1 for j in jobs if classify_job_size(j) == "large")
print(f"  Small jobs (inference): {small_count}")
print(f"  Large jobs (training):  {large_count}")

# Run SJF and Smart on identical workload
print("\nRunning schedulers on identical workload...")
print("-" * 80)

sjf_m, smart_m = None, None

# For now, we need to adapt since run_comparative_experiment returns 3 schedulers
# Let's directly get SJF and Smart metrics
from simulator import run_simulation

print("SJF Scheduler...")
sjf_metrics, sjf_events = run_simulation(jobs, num_gpus=4, num_cpus=16, scheduler_type="sjf")

print("Smart Scheduler...")
smart_metrics, smart_events = run_simulation(jobs, num_gpus=4, num_cpus=16, scheduler_type="smart")

# Analyze by job size
print("\n" + "=" * 80)
print("RESULTS: Waiting Time for Large vs Small Jobs")
print("=" * 80)

# Extract waiting times from events
def compute_waiting_by_size(events, jobs):
    job_times = {event.job_id: event.completion_time for event in events}
    
    small_jobs = [j for j in jobs if classify_job_size(j) == "small"]
    large_jobs = [j for j in jobs if classify_job_size(j) == "large"]
    
    small_waitings = []
    large_waitings = []
    
    for j in small_jobs:
        if j.job_id in job_times:
            wait = job_times[j.job_id] - j.arrival_time - j.gpu_exec_time
            small_waitings.append(max(0, wait))
    
    for j in large_jobs:
        if j.job_id in job_times:
            wait = job_times[j.job_id] - j.arrival_time - j.gpu_exec_time
            large_waitings.append(max(0, wait))
    
    return {
        'small_avg': np.mean(small_waitings) if small_waitings else 0,
        'small_max': np.max(small_waitings) if small_waitings else 0,
        'large_avg': np.mean(large_waitings) if large_waitings else 0,
        'large_max': np.max(large_waitings) if large_waitings else 0,
        'small_count': len(small_jobs),
        'large_count': len(large_jobs),
    }

sjf_analysis = compute_waiting_by_size(sjf_events, jobs)
smart_analysis = compute_waiting_by_size(smart_events, jobs)

print(f"\nSmall Jobs (N={sjf_analysis['small_count']}):")
print(f"  SJF:   avg wait = {sjf_analysis['small_avg']:8.1f}s, max = {sjf_analysis['small_max']:8.1f}s")
print(f"  Smart: avg wait = {smart_analysis['small_avg']:8.1f}s, max = {smart_analysis['small_max']:8.1f}s")

print(f"\nLarge Jobs (N={sjf_analysis['large_count']}) ← KEY METRIC:")
print(f"  SJF:   avg wait = {sjf_analysis['large_avg']:8.1f}s, max = {sjf_analysis['large_max']:8.1f}s")
print(f"  Smart: avg wait = {smart_analysis['large_avg']:8.1f}s, max = {smart_analysis['large_max']:8.1f}s")
print(f"  ✓ Smart reduces wait by {(sjf_analysis['large_avg'] - smart_analysis['large_avg']) / max(1, sjf_analysis['large_avg']) * 100:.1f}%")

print(f"\nCompletion Times:")
print(f"  SJF:   {sjf_metrics.avg_weighted_completion:.1f}s")
print(f"  Smart: {smart_metrics.avg_weighted_completion:.1f}s")

# Plot: Waiting time comparison for small vs large jobs
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

categories = ['Small Jobs', 'Large Jobs']
sjf_waits = [sjf_analysis['small_avg'], sjf_analysis['large_avg']]
smart_waits = [smart_analysis['small_avg'], smart_analysis['large_avg']]

x = np.arange(len(categories))
width = 0.35

bars1 = ax1.bar(x - width/2, sjf_waits, width, label='SJF', color='steelblue')
bars2 = ax1.bar(x + width/2, smart_waits, width, label='Smart', color='coral')

ax1.set_ylabel('Average Waiting Time (s)')
ax1.set_title('SJF Starvation: Compare Waiting Times\n(80% small inference + 20% large training)')
ax1.set_xticks(x)
ax1.set_xticklabels(categories)
ax1.legend()
ax1.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.0f}s', ha='center', va='bottom', fontsize=9)

# Plot 2: Max waiting time (shows starvation severity)
sjf_max_waits = [sjf_analysis['small_max'], sjf_analysis['large_max']]
smart_max_waits = [smart_analysis['small_max'], smart_analysis['large_max']]

bars1 = ax2.bar(x - width/2, sjf_max_waits, width, label='SJF', color='steelblue')
bars2 = ax2.bar(x + width/2, smart_max_waits, width, label='Smart', color='coral')

ax2.set_ylabel('Maximum Waiting Time (s)')
ax2.set_title('Worst-Case Starvation: Max Waiting Time\n(Highest individual job wait)')
ax2.set_xticks(x)
ax2.set_xticklabels(categories)
ax2.legend()
ax2.grid(axis='y', alpha=0.3)

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.0f}s', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('plots/smart_advantage_starvation.png', dpi=150, bbox_inches='tight')
print("\n✓ Saved: plots/smart_advantage_starvation.png")

print("\n" + "=" * 80)
print("INTERPRETATION:")
print("=" * 80)
if sjf_analysis['large_avg'] > smart_analysis['large_avg'] * 1.2:
    print("✓ SMART WINS: SJF starves large jobs significantly.")
    print(f"  Large jobs wait {sjf_analysis['large_avg'] / max(1, smart_analysis['large_avg']):.1f}x longer in SJF")
    print("  Smart's adaptive threshold reserves GPU for high-speedup training jobs.")
else:
    print("~ No significant starvation observed in this scenario.")
    print("  Both schedulers handle mixed workloads similarly.")
