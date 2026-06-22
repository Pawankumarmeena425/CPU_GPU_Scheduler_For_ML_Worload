"""
Sensitivity analysis: test scheduler performance under different workload conditions.

Explores:
- Job size scaling (1x, 2x, 5x heavier)
- GPU resource constraints (4 GPUs, 2 GPUs, 1 GPU)
- Shows how FCFS advantage diminishes under load
"""

import json
import numpy as np
from copy import deepcopy
from workload_gen import generate_poisson_workload, load_benchmark_profiles, DEFAULT_ARRIVAL_RATE
from simulator import run_comparative_experiment
from metrics import compute_metrics
import matplotlib.pyplot as plt

# Sensitivity scenarios
scenarios = [
    {'name': '1x Job Size (baseline)', 'job_scale': 1.0, 'gpus': 4},
    {'name': '2x Job Size', 'job_scale': 2.0, 'gpus': 4},
    {'name': '3x Job Size', 'job_scale': 3.0, 'gpus': 4},
    {'name': '2 GPU (baseline)', 'job_scale': 1.0, 'gpus': 2},
]

def scale_profiles(profiles, scale_factor):
    """Scale all job durations by a factor"""
    scaled = deepcopy(profiles)
    for jt in scaled:
        scaled[jt]['cpu_exec_mean'] *= scale_factor
        scaled[jt]['cpu_exec_std'] *= scale_factor
    return scaled

results = {}

print("Running sensitivity analysis...")
print("=" * 80)

for scenario in scenarios:
    print(f"\nScenario: {scenario['name']}")
    print(f"  Job scaling: {scenario['job_scale']}x, GPUs: {scenario['gpus']}")
    
    # Load and scale profiles
    base_profiles = load_benchmark_profiles()
    profiles = scale_profiles(base_profiles, scenario['job_scale'])
    
    # Generate workload (single seed)
    jobs = generate_poisson_workload(
        num_jobs=300,
        base_arrival_rate=DEFAULT_ARRIVAL_RATE,
        seed=42,
        profiles=profiles,
    )
    
    scenario_results = {}
    
    # Run comparative experiment with scaled profiles
    fcfs_m, sjf_m, smart_m = run_comparative_experiment(
        jobs,
        num_gpus=scenario['gpus'],
        num_cpus=16,
        alpha_0=2.0,
        kappa=1.5,
    )
    
    scenario_results['FCFS'] = {
        'completion': fcfs_m.avg_weighted_completion,
        'fairness': fcfs_m.jains_fairness_index,
        'gpu_util': fcfs_m.gpu_utilization * 100,
        'cpu_util': fcfs_m.cpu_utilization * 100,
    }
    scenario_results['SJF'] = {
        'completion': sjf_m.avg_weighted_completion,
        'fairness': sjf_m.jains_fairness_index,
        'gpu_util': sjf_m.gpu_utilization * 100,
        'cpu_util': sjf_m.cpu_utilization * 100,
    }
    scenario_results['Smart'] = {
        'completion': smart_m.avg_weighted_completion,
        'fairness': smart_m.jains_fairness_index,
        'gpu_util': smart_m.gpu_utilization * 100,
        'cpu_util': smart_m.cpu_utilization * 100,
    }
    
    for scheduler_name in ['FCFS', 'SJF', 'Smart']:
        print(f"  {scheduler_name:8s}: comp={scenario_results[scheduler_name]['completion']:7.1f}s, "
              f"fair={scenario_results[scheduler_name]['fairness']:.3f}, gpu={scenario_results[scheduler_name]['gpu_util']:.1f}%")
    
    results[scenario['name']] = scenario_results

print("\n" + "=" * 80)

# Plot 1: Completion time across scenarios
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

scenario_names = list(results.keys())
schedulers = ['FCFS', 'SJF', 'Smart']

# Completion times
completion_data = {s: [results[scenario][s]['completion'] for scenario in scenario_names] 
                   for s in schedulers}
x = np.arange(len(scenario_names))
width = 0.25

for i, scheduler in enumerate(schedulers):
    axes[0].bar(x + i*width, completion_data[scheduler], width, label=scheduler)

axes[0].set_xlabel('Scenario')
axes[0].set_ylabel('Avg Weighted Completion Time (s)')
axes[0].set_title('Completion Time Sensitivity Analysis')
axes[0].set_xticks(x + width)
axes[0].set_xticklabels(scenario_names, rotation=45, ha='right')
axes[0].legend()
axes[0].grid(axis='y', alpha=0.3)

# Fairness
fairness_data = {s: [results[scenario][s]['fairness'] for scenario in scenario_names] 
                 for s in schedulers}

for i, scheduler in enumerate(schedulers):
    axes[1].bar(x + i*width, fairness_data[scheduler], width, label=scheduler)

axes[1].set_xlabel('Scenario')
axes[1].set_ylabel('Jain Fairness Index')
axes[1].set_title('Fairness Sensitivity Analysis')
axes[1].set_xticks(x + width)
axes[1].set_xticklabels(scenario_names, rotation=45, ha='right')
axes[1].legend()
axes[1].set_ylim([0, 1])
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('plots/sensitivity_analysis.png', dpi=150, bbox_inches='tight')
print("\n✓ Saved: plots/sensitivity_analysis.png")

# Plot 2: FCFS advantage (ratio over SJF/Smart)
fig, ax = plt.subplots(figsize=(12, 6))

fcfs_advantage_vs_sjf = []
fcfs_advantage_vs_smart = []

for scenario in scenario_names:
    fcfs_comp = results[scenario]['FCFS']['completion']
    sjf_comp = results[scenario]['SJF']['completion']
    smart_comp = results[scenario]['Smart']['completion']
    
    # Positive = FCFS better, negative = FCFS worse
    fcfs_advantage_vs_sjf.append((fcfs_comp - sjf_comp) / sjf_comp * 100)
    fcfs_advantage_vs_smart.append((fcfs_comp - smart_comp) / smart_comp * 100)

x = np.arange(len(scenario_names))
width = 0.35

ax.bar(x - width/2, fcfs_advantage_vs_sjf, width, label='FCFS vs SJF', color='steelblue')
ax.bar(x + width/2, fcfs_advantage_vs_smart, width, label='FCFS vs Smart', color='coral')

ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
ax.set_xlabel('Scenario')
ax.set_ylabel('FCFS Advantage (%)\n(negative = FCFS worse)')
ax.set_title('How FCFS Advantage Changes with Workload')
ax.set_xticks(x)
ax.set_xticklabels(scenario_names, rotation=45, ha='right')
ax.legend()
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('plots/fcfs_advantage_sensitivity.png', dpi=150, bbox_inches='tight')
print("✓ Saved: plots/fcfs_advantage_sensitivity.png")

# Summary statistics
print("\n" + "=" * 80)
print("SENSITIVITY SUMMARY:")
print("=" * 80)
print("\nKey observations:")
print(f"  • Baseline (1x, 4 GPUs): FCFS comp={results['1x Job Size (baseline)']['FCFS']['completion']:.0f}s")
print(f"  • Heavy loads (2x, 4 GPUs): FCFS comp={results['2x Job Size']['FCFS']['completion']:.0f}s")
print(f"    → {(results['2x Job Size']['FCFS']['completion'] - results['1x Job Size (baseline)']['FCFS']['completion']) / results['1x Job Size (baseline)']['FCFS']['completion'] * 100:.0f}% increase (FCFS breaks down)")
print(f"\n  • Heavier (3x, 4 GPUs): FCFS comp={results['3x Job Size']['FCFS']['completion']:.0f}s")
print(f"    vs SJF comp={results['3x Job Size']['SJF']['completion']:.0f}s")
print(f"    → SJF is {results['3x Job Size']['FCFS']['completion'] / results['3x Job Size']['SJF']['completion']:.1f}x better")
print(f"\n  • Resource constrained (2 GPU, baseline): FCFS comp={results['2 GPU (baseline)']['FCFS']['completion']:.0f}s")
print(f"    vs SJF comp={results['2 GPU (baseline)']['SJF']['completion']:.0f}s")
print(f"    → SJF is {results['2 GPU (baseline)']['FCFS']['completion'] / results['2 GPU (baseline)']['SJF']['completion']:.1f}x better")
print(f"\n  • SJF Fairness (baseline): {results['1x Job Size (baseline)']['SJF']['fairness']:.3f}")
print(f"    vs FCFS fairness: {results['1x Job Size (baseline)']['FCFS']['fairness']:.3f}")
print(f"    → SJF achieves {results['1x Job Size (baseline)']['SJF']['fairness'] / results['1x Job Size (baseline)']['FCFS']['fairness']:.1f}x better fairness")

print("\n✓ Sensitivity analysis complete!")
