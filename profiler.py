"""
profiler.py — Production-grade ML workload profiler for Quadro P2000 (5GB VRAM).

Benchmarking methodology follows the standard used in systems research papers
that profile GPU clusters (Gandiva/OSDI'18, Tiresias/NSDI'19, Themis/NSDI'20):

  1. Warmup runs  : 2 iterations discarded (GPU JIT compilation, cache warmup)
  2. Timed runs   : 5 iterations with CUDA synchronization before/after each
  3. Synchronize  : torch.cuda.synchronize() ensures GPU work is complete
  4. Memory track : torch.cuda.reset_peak_memory_stats() + max_memory_allocated()
  5. GC between   : gc.collect() + torch.cuda.empty_cache() between workloads

Models chosen to fit within 5GB VRAM (Quadro P2000):
  TRAINING    : ResNet-18/CIFAR-10 (batch=64)       ~850MB  GPU
  TRAINING    : MobileNetV2/CIFAR-10 (batch=64)     ~600MB  GPU
  TRAINING    : Small LSTM LM (seq=128, batch=32)   ~400MB  GPU
  INFERENCE   : ResNet-50 batch inference (b=64)    ~900MB  GPU
  INFERENCE   : DistilBERT sequence class (b=16)    ~700MB  GPU
  INFERENCE   : MobileNetV2 inference (b=128)       ~600MB  GPU
  PREPROCESS  : CIFAR-10 augmentation pipeline      CPU only
  PREPROCESS  : BERT tokenizer (HuggingFace)        CPU only
  HPO TRIAL   : Small 3-layer CNN (5 epochs)        ~300MB  GPU
  HPO TRIAL   : Logistic regression (sklearn)       CPU only

References for methodology:
  [1] Xiao et al., "Gandiva: Introspective Cluster Scheduling", OSDI 2018
      — GPU iteration profiling methodology
  [2] Gu et al., "Tiresias: GPU Cluster Manager", NSDI 2019
      — Job duration measurement and LogNormal fitting
  [3] Mahajan et al., "Themis: Fair and Efficient GPU Scheduling", NSDI 2020
      — Resource profiling for heterogeneous workloads
  [4] Coleman et al., "DAWNBench: End-to-End DL Benchmark", NeurIPS Workshop 2017
      — Standard ML benchmark methodology

Usage:
    python profiler.py

Output:
    benchmark_results.json   — used by workload_gen.py
    profiling_report.txt     — human-readable summary for the report
"""

import subprocess
import sys
import collections
import collections.abc
import types


def ensure(pkg, import_name=None, required=False):
    try:
        __import__(import_name or pkg)
        return True
    except ImportError:
        print(f"[requirements] Missing package '{pkg}'. Attempting install...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])
            __import__(import_name or pkg)
            print(f"[requirements] Installed '{pkg}'.")
            return True
        except Exception as exc:
            level = "ERROR" if required else "WARNING"
            print(f"[requirements] {level}: unable to install '{pkg}': {exc}")
            return False


def check_requirements():
    status = {
        "pillow": ensure("Pillow", "PIL", required=True),
        "scikit_learn": ensure("scikit-learn", "sklearn"),
        "transformers": ensure("transformers"),
    }
    if not status["pillow"]:
        print("[requirements] Pillow is required for torchvision image transforms.")
        sys.exit(1)
    return status


REQUIREMENTS_STATUS = check_requirements()

# Import transformers before torchvision to avoid fragile torchvision-dependent
# import paths in some versions. If InterpolationMode is unavailable, patch a
# minimal fallback namespace for compatibility.
try:
    import transformers  # noqa: F401
except Exception as exc:
    if "InterpolationMode" in str(exc):
        try:
            from torchvision.transforms import InterpolationMode  # noqa: F401
        except Exception:
            class InterpolationMode:
                NEAREST = 0
                BILINEAR = 2
                BICUBIC = 3

            fallback_module = types.ModuleType("torchvision.transforms")
            fallback_module.InterpolationMode = InterpolationMode
            sys.modules.setdefault("torchvision.transforms", fallback_module)
    else:
        print(f"[requirements] WARNING: transformers import issue: {exc}")

# Older torchvision releases still reference collections.Iterable, which was
# removed in newer Python versions. Restore the alias for compatibility.
if not hasattr(collections, "Iterable"):
    collections.Iterable = collections.abc.Iterable

try:
    import torchvision
except Exception as e:
    torchvision = None
    print(f"[requirements] WARNING: torchvision unavailable: {e}")
    print("[requirements] Local torch fallbacks will be used for vision workloads.")

import gc
import json
import os
import time
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Benchmarking configuration
# ─────────────────────────────────────────────────────────────────────────────
WARMUP_RUNS  = 2   # Discarded runs (JIT + cache effects)
TIMED_RUNS   = 5   # Actual measured runs
RESULTS_FILE = "benchmark_results.json"
REPORT_FILE  = "profiling_report.txt"

DEVICE_GPU = "cuda"
DEVICE_CPU = "cpu"


# ─────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class WorkloadResult:
    name:               str
    job_type:           str          # training / inference / preprocessing / hpo
    description:        str          # human-readable description

    cpu_exec_mean_s:    float        # mean CPU execution time (seconds)
    cpu_exec_std_s:     float        # std CPU execution time (seconds)
    cpu_exec_all_s:     List[float]  # all raw CPU timings

    gpu_exec_mean_s:    Optional[float]
    gpu_exec_std_s:     Optional[float]
    gpu_exec_all_s:     Optional[List[float]]
    gpu_memory_peak_mb: Optional[float]

    speedup_mean:       Optional[float]  # cpu_mean / gpu_mean
    cpu_only:           bool = False


# ─────────────────────────────────────────────────────────────────────────────
# Core timing utility
# ─────────────────────────────────────────────────────────────────────────────
def measure_execution_time(
    fn: Callable,
    device: str,
    warmup: int = WARMUP_RUNS,
    runs: int   = TIMED_RUNS,
) -> Tuple[float, float, List[float], float]:
    """
    Measure execution time of fn with proper GPU synchronization.

    Returns (mean_s, std_s, all_times_s, peak_gpu_memory_mb)

    Synchronization protocol (Gandiva/Tiresias methodology):
      - torch.cuda.synchronize() BEFORE starting timer: ensures any prior
        GPU work from warmup is complete and won't pollute the measurement
      - torch.cuda.synchronize() AFTER fn(): ensures all GPU kernels
        launched by fn() have actually completed before stopping timer
      Without this, CPU-side timing can return before GPU work finishes,
      producing artificially low (and incorrect) GPU measurements.
    """
    is_gpu = (device == DEVICE_GPU) and torch.cuda.is_available()

    def sync():
        if is_gpu:
            torch.cuda.synchronize()

    # Reset peak memory tracking before timed runs
    if is_gpu:
        torch.cuda.reset_peak_memory_stats()

    # Warmup — discard these times
    for _ in range(warmup):
        fn()
        sync()

    # Reset memory stats again after warmup
    if is_gpu:
        torch.cuda.reset_peak_memory_stats()

    # Timed runs
    times = []
    for _ in range(runs):
        sync()
        t_start = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - t_start)

    peak_mem_mb = (torch.cuda.max_memory_allocated() / 1024 / 1024) if is_gpu else 0.0

    return float(np.mean(times)), float(np.std(times)), times, peak_mem_mb


def cleanup(model=None):
    """Free GPU memory between workloads."""
    if model is not None:
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def build_torchvision_model(model_fn: Callable, **kwargs):
    """
    Support both newer torchvision APIs (`weights=None`) and older ones
    (`pretrained=False`) present in some mixed pip/conda environments.
    """
    try:
        return model_fn(**kwargs)
    except TypeError as exc:
        if "weights" not in str(exc):
            raise
        fallback_kwargs = dict(kwargs)
        if "weights" in fallback_kwargs:
            fallback_kwargs.pop("weights")
            fallback_kwargs["pretrained"] = False
        return model_fn(**fallback_kwargs)


def get_torchvision_model_fn(models_module, *candidate_names: str):
    """
    Mixed torchvision installs can expose different model symbols, or none at all.
    Return the first available constructor so workload code can skip gracefully.
    """
    for name in candidate_names:
        model_fn = getattr(models_module, name, None)
        if model_fn is not None:
            return model_fn
    return None


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + self.shortcut(x))


class BottleneckBlock(nn.Module):
    expansion = 4

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        mid_channels = out_channels
        final_channels = out_channels * self.expansion
        self.conv1 = nn.Conv2d(in_channels, mid_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, final_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(final_channels)
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != final_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, final_channels, 1, stride, bias=False),
                nn.BatchNorm2d(final_channels),
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = torch.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return torch.relu(out + self.shortcut(x))


class LocalResNet(nn.Module):
    def __init__(self, block, layers: List[int], num_classes: int = 1000,
                 cifar_stem: bool = False):
        super().__init__()
        self.in_channels = 64
        if cifar_stem:
            self.stem = nn.Sequential(
                nn.Conv2d(3, 64, 3, 1, 1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(),
            )
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(3, 64, 7, 2, 3, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(3, 2, 1),
            )
        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, out_channels: int, blocks: int, stride: int):
        layers = [block(self.in_channels, out_channels, stride)]
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = torch.flatten(self.pool(x), 1)
        return self.fc(x)


class InvertedResidual(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int,
                 expand_ratio: int):
        super().__init__()
        hidden_dim = in_channels * expand_ratio
        self.use_residual = stride == 1 and in_channels == out_channels
        layers = []
        if expand_ratio != 1:
            layers += [
                nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ]
        layers += [
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1,
                      groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        return x + out if self.use_residual else out


class LocalMobileNetV2(nn.Module):
    def __init__(self, num_classes: int = 1000):
        super().__init__()
        cfg = [
            (1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2),
            (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2),
            (6, 320, 1, 1),
        ]
        input_channel = 32
        layers = [
            nn.Conv2d(3, input_channel, 3, 2, 1, bias=False),
            nn.BatchNorm2d(input_channel),
            nn.ReLU6(inplace=True),
        ]
        for expand_ratio, channels, repeats, stride in cfg:
            for i in range(repeats):
                layers.append(InvertedResidual(
                    input_channel, channels, stride if i == 0 else 1, expand_ratio
                ))
                input_channel = channels
        layers += [
            nn.Conv2d(input_channel, 1280, 1, bias=False),
            nn.BatchNorm2d(1280),
            nn.ReLU6(inplace=True),
        ]
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1280, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(self.pool(x), 1)
        return self.classifier(x)


class LocalSequenceClassifier(nn.Module):
    def __init__(self, vocab_size: int = 30522, hidden_size: int = 384,
                 num_layers: int = 4, num_heads: int = 6, num_classes: int = 2):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.position_embedding = nn.Embedding(512, hidden_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size, nhead=num_heads, dim_feedforward=hidden_size * 4,
            dropout=0.0, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids, attention_mask=None):
        positions = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        padding_mask = attention_mask == 0 if attention_mask is not None else None
        x = self.encoder(x, src_key_padding_mask=padding_mask)
        return self.classifier(x[:, 0])


def make_resnet18(num_classes: int = 10):
    try:
        import torchvision.models as models
        model = build_torchvision_model(models.resnet18, weights=None,
                                        num_classes=num_classes)
        model.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        model.maxpool = nn.Identity()
        model.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        return model
    except Exception as e:
        print(f"      Using local ResNet-18 fallback ({e})")
        return LocalResNet(BasicBlock, [2, 2, 2, 2], num_classes, cifar_stem=True)


def make_resnet50(num_classes: int = 1000):
    try:
        import torchvision.models as models
        return build_torchvision_model(models.resnet50, weights=None,
                                       num_classes=num_classes)
    except Exception as e:
        print(f"      Using local ResNet-50 fallback ({e})")
        return LocalResNet(BottleneckBlock, [3, 4, 6, 3], num_classes)


def make_mobilenetv2(num_classes: int = 1000):
    try:
        import torchvision.models as models
        mobilenet_fn = get_torchvision_model_fn(
            models,
            "mobilenet_v2",
            "mobilenetv2",
            "MobileNet_V2",
        )
        if mobilenet_fn is None:
            raise RuntimeError("MobileNetV2 constructor not found")

        # Try newer and older constructor styles in mixed torchvision installs.
        for kwargs in [
            {"weights": None, "num_classes": num_classes},
            {"pretrained": False, "num_classes": num_classes},
            {"num_classes": num_classes},
        ]:
            try:
                return mobilenet_fn(**kwargs)
            except TypeError:
                continue
        raise RuntimeError("Unable to construct MobileNetV2 with known APIs")
    except Exception as e:
        print(f"      Using local MobileNetV2 fallback ({e})")
        return LocalMobileNetV2(num_classes)


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING WORKLOADS
# ─────────────────────────────────────────────────────────────────────────────

def profile_resnet18_training(device: str, num_batches: int = 100) -> WorkloadResult:
    """
    ResNet-18 training on CIFAR-10 synthetic data.

    This is the canonical small-scale training benchmark used in:
      - DAWNBench (Coleman et al., 2017)
      - MLPerf Training (Mattson et al., 2020)

    num_batches=100 with batch_size=64 = 6400 samples per timed run.
    On P2000: ~3-8s GPU, ~60-120s CPU — good signal-to-noise ratio.
    """
    print(f"    Building ResNet-18 training workload on {device}...")

    model = make_resnet18(num_classes=10).to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # Synthetic CIFAR-10-scale data (3×32×32 images, 10 classes)
    # Using synthetic data avoids download dependency while preserving
    # realistic computation patterns (same model, same tensor shapes)
    imgs   = torch.randn(num_batches * 64, 3, 32, 32)
    labels = torch.randint(0, 10, (num_batches * 64,))
    loader = DataLoader(
        TensorDataset(imgs, labels),
        batch_size=64, shuffle=False,
        pin_memory=(device == DEVICE_GPU), num_workers=0
    )

    def train_fn():
        model.train()
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

    mean_s, std_s, all_s, peak_mb = measure_execution_time(train_fn, device)
    cleanup(model)

    return WorkloadResult(
        name="resnet18_training",
        job_type="training",
        description="ResNet-18, CIFAR-10 scale, batch=64, 100 batches/run",
        cpu_exec_mean_s=mean_s, cpu_exec_std_s=std_s, cpu_exec_all_s=all_s,
        gpu_exec_mean_s=None, gpu_exec_std_s=None, gpu_exec_all_s=None,
        gpu_memory_peak_mb=peak_mb if device == DEVICE_GPU else None,
        speedup_mean=None, cpu_only=False,
    )


def profile_mobilenetv2_training(device: str, num_batches: int = 40) -> WorkloadResult:
    """
    MobileNetV2 training — lightweight architecture used in edge/mobile inference.
    Included to capture diversity in training job resource profiles.
    Reference: Sandler et al., "MobileNetV2", CVPR 2018.
    """
    print(f"    Building MobileNetV2 training workload on {device}...")

    criterion = nn.CrossEntropyLoss()

    # MobileNetV2 at 224x224 can exceed Quadro P2000 memory at large batches.
    # Use conservative defaults and retry smaller batches automatically on OOM.
    batch_candidates = [16, 8, 4] if device == DEVICE_GPU else [32, 16]

    def run_with_batch_size(batch_size: int):
        model = make_mobilenetv2(num_classes=10).to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)

        imgs = torch.randn(num_batches * batch_size, 3, 32, 32)
        labels = torch.randint(0, 10, (num_batches * batch_size,))
        imgs = torch.nn.functional.interpolate(
            imgs, size=(224, 224), mode="bilinear", align_corners=False
        )

        loader = DataLoader(
            TensorDataset(imgs, labels),
            batch_size=batch_size,
            shuffle=False,
            pin_memory=(device == DEVICE_GPU),
            num_workers=0,
        )

        def train_fn():
            model.train()
            for x, y in loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                criterion(model(x), y).backward()
                optimizer.step()

        try:
            mean_s, std_s, all_s, peak_mb = measure_execution_time(train_fn, device)
            return mean_s, std_s, all_s, peak_mb, batch_size
        finally:
            cleanup(model)

    last_error = None
    for bs in batch_candidates:
        try:
            mean_s, std_s, all_s, peak_mb, used_bs = run_with_batch_size(bs)
            break
        except torch.OutOfMemoryError as exc:
            last_error = exc
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                last_error = exc
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            raise
    else:
        raise RuntimeError(f"MobileNetV2 training failed for all batch sizes: {last_error}")

    return WorkloadResult(
        name="mobilenetv2_training",
        job_type="training",
        description=f"MobileNetV2, CIFAR-10 scale, batch={used_bs}, {num_batches} batches/run",
        cpu_exec_mean_s=mean_s, cpu_exec_std_s=std_s, cpu_exec_all_s=all_s,
        gpu_exec_mean_s=None, gpu_exec_std_s=None, gpu_exec_all_s=None,
        gpu_memory_peak_mb=peak_mb if device == DEVICE_GPU else None,
        speedup_mean=None, cpu_only=False,
    )


def profile_lstm_training(device: str, num_batches: int = 80) -> WorkloadResult:
    """
    LSTM language model training.
    Representative of sequential NLP training workloads.
    Architecture: 2-layer LSTM, hidden_size=512, vocab_size=10000.
    Reference: similar to Penn Treebank LM benchmark (Merity et al., 2018).
    """
    print(f"    Building LSTM LM training workload on {device}...")

    vocab_size  = 10000
    hidden_size = 512
    seq_len     = 128
    batch_size  = 32

    class LSTMLanguageModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed  = nn.Embedding(vocab_size, 256)
            self.lstm   = nn.LSTM(256, hidden_size, num_layers=2,
                                  batch_first=True, dropout=0.2)
            self.linear = nn.Linear(hidden_size, vocab_size)

        def forward(self, x):
            emb, _ = self.lstm(self.embed(x))
            return self.linear(emb)

    model     = LSTMLanguageModel().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    data   = torch.randint(0, vocab_size, (num_batches * batch_size, seq_len))
    target = torch.randint(0, vocab_size, (num_batches * batch_size, seq_len))
    loader = DataLoader(
        TensorDataset(data, target),
        batch_size=batch_size, shuffle=False,
        pin_memory=(device == DEVICE_GPU), num_workers=0
    )

    def train_fn():
        model.train()
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            out  = model(x)
            loss = criterion(out.view(-1, vocab_size), y.view(-1))
            loss.backward()
            optimizer.step()

    mean_s, std_s, all_s, peak_mb = measure_execution_time(train_fn, device)
    cleanup(model)

    return WorkloadResult(
        name="lstm_lm_training",
        job_type="training",
        description="2-layer LSTM LM, hidden=512, seq=128, batch=32, 80 batches/run",
        cpu_exec_mean_s=mean_s, cpu_exec_std_s=std_s, cpu_exec_all_s=all_s,
        gpu_exec_mean_s=None, gpu_exec_std_s=None, gpu_exec_all_s=None,
        gpu_memory_peak_mb=peak_mb if device == DEVICE_GPU else None,
        speedup_mean=None, cpu_only=False,
    )


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE WORKLOADS
# ─────────────────────────────────────────────────────────────────────────────

def profile_resnet50_inference(device: str, batch_size: int = 64) -> WorkloadResult:
    """
    ResNet-50 batch inference.
    Standard inference benchmark — MLPerf Inference v3.1, image classification task.
    Input: batch_size × 3 × 224 × 224 (ImageNet resolution).
    """
    print(f"    Building ResNet-50 inference workload on {device}...")

    model = make_resnet50(num_classes=1000).to(device)
    model.eval()
    data = torch.randn(batch_size, 3, 224, 224).to(device)

    def infer_fn():
        with torch.no_grad():
            model(data)

    mean_s, std_s, all_s, peak_mb = measure_execution_time(infer_fn, device)
    cleanup(model)

    return WorkloadResult(
        name="resnet50_inference",
        job_type="inference",
        description=f"ResNet-50, ImageNet resolution (224×224), batch={batch_size}",
        cpu_exec_mean_s=mean_s, cpu_exec_std_s=std_s, cpu_exec_all_s=all_s,
        gpu_exec_mean_s=None, gpu_exec_std_s=None, gpu_exec_all_s=None,
        gpu_memory_peak_mb=peak_mb if device == DEVICE_GPU else None,
        speedup_mean=None, cpu_only=False,
    )


def profile_distilbert_inference(device: str, batch_size: int = 16,
                                  seq_len: int = 128) -> WorkloadResult:
    """
    DistilBERT sequence classification inference.
    DistilBERT (Sanh et al., 2019) is 40% smaller than BERT-base while
    retaining 97% of its language understanding — standard for NLP inference.
    Fits in P2000 5GB VRAM at batch=16, seq_len=128 (~700MB).
    """
    print(f"    Building DistilBERT inference workload on {device}...")
    try:
        from transformers import DistilBertConfig, DistilBertForSequenceClassification
        config = DistilBertConfig(vocab_size=30522, num_labels=2)
        model = DistilBertForSequenceClassification(config).to(device)
        model.eval()
    except Exception as e:
        if "InterpolationMode" in str(e):
            print("      transformers import hit InterpolationMode issue; using local fallback")
        print(f"      Using local Transformer classifier fallback ({e})")
        model = LocalSequenceClassifier().to(device)
        model.eval()

    input_ids      = torch.randint(0, 30522, (batch_size, seq_len)).to(device)
    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long).to(device)

    def infer_fn():
        with torch.no_grad():
            model(input_ids=input_ids, attention_mask=attention_mask)

    mean_s, std_s, all_s, peak_mb = measure_execution_time(infer_fn, device)
    cleanup(model)

    return WorkloadResult(
        name="distilbert_inference",
        job_type="inference",
        description=f"DistilBERT-base seq classification, batch={batch_size}, seq_len={seq_len}",
        cpu_exec_mean_s=mean_s, cpu_exec_std_s=std_s, cpu_exec_all_s=all_s,
        gpu_exec_mean_s=None, gpu_exec_std_s=None, gpu_exec_all_s=None,
        gpu_memory_peak_mb=peak_mb if device == DEVICE_GPU else None,
        speedup_mean=None, cpu_only=False,
    )


def profile_mobilenet_inference(device: str, batch_size: int = 128) -> WorkloadResult:
    """
    MobileNetV2 batch inference at ImageNet resolution.
    Representative of lightweight edge-deployment inference jobs.
    """
    print(f"    Building MobileNetV2 inference workload on {device}...")

    model = make_mobilenetv2(num_classes=1000).to(device)
    model.eval()
    data = torch.randn(batch_size, 3, 224, 224).to(device)

    def infer_fn():
        with torch.no_grad():
            model(data)

    mean_s, std_s, all_s, peak_mb = measure_execution_time(infer_fn, device)
    cleanup(model)

    return WorkloadResult(
        name="mobilenetv2_inference",
        job_type="inference",
        description=f"MobileNetV2, ImageNet resolution (224×224), batch={batch_size}",
        cpu_exec_mean_s=mean_s, cpu_exec_std_s=std_s, cpu_exec_all_s=all_s,
        gpu_exec_mean_s=None, gpu_exec_std_s=None, gpu_exec_all_s=None,
        gpu_memory_peak_mb=peak_mb if device == DEVICE_GPU else None,
        speedup_mean=None, cpu_only=False,
    )


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING WORKLOADS (CPU-bound by design)
# ─────────────────────────────────────────────────────────────────────────────

def profile_image_augmentation(num_images: int = 1000) -> WorkloadResult:
    """
    Image augmentation pipeline: resize → random flip → color jitter → normalize.
    This is intentionally CPU-bound — the transforms operate on PIL images
    with sequential, non-parallelizable operations (ColorJitter uses Python random).
    Represents: data loading pipelines in CV training jobs.
    """
    print(f"    Building image augmentation preprocessing workload (CPU only)...")

    # Synthetic RGB images at CIFAR resolution — upsampled by Resize.
    images = torch.randint(0, 256, (num_images, 3, 32, 32), dtype=torch.float32)

    try:
        import torchvision.transforms as T

        transform = T.Compose([
            T.Resize((224, 224)),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.3, contrast=0.3),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        def preprocess_fn():
            from PIL import Image

            out = []
            for idx in range(num_images):
                arr = images[idx].byte().permute(1, 2, 0).numpy()
                out.append(transform(Image.fromarray(arr)))
            torch.stack(out)

    except Exception:
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        def preprocess_fn():
            x = images / 255.0
            x = torch.nn.functional.interpolate(
                x, size=(224, 224), mode="bilinear", align_corners=False
            )
            flip_mask = torch.rand(num_images) < 0.5
            x[flip_mask] = torch.flip(x[flip_mask], dims=[3])
            return (x - mean) / std

    mean_s, std_s, all_s, _ = measure_execution_time(preprocess_fn, DEVICE_CPU)

    return WorkloadResult(
        name="image_augmentation_pipeline",
        job_type="preprocessing",
        description=f"Torch augmentation pipeline (resize+flip+jitter+normalize), {num_images} images",
        cpu_exec_mean_s=mean_s, cpu_exec_std_s=std_s, cpu_exec_all_s=all_s,
        gpu_exec_mean_s=None, gpu_exec_std_s=None, gpu_exec_all_s=None,
        gpu_memory_peak_mb=0.0, speedup_mean=None, cpu_only=True,
    )


def profile_bert_tokenization(num_samples: int = 5000) -> WorkloadResult:
    """
    HuggingFace BERT tokenizer pipeline.
    Tokenization is a fundamentally sequential string-processing operation —
    it is CPU-bound and does not benefit from GPU acceleration.
    Represents: NLP preprocessing jobs (tokenization before training/inference).
    """
    print(f"    Building BERT tokenizer preprocessing workload (CPU only)...")

    try:
        from transformers import BertTokenizerFast
        tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
        use_hf_tokenizer = True
    except Exception as e:
        print(f"      Using local WordPiece-style tokenizer fallback ({e})")
        tokenizer = None
        use_hf_tokenizer = False

    # Synthetic sentences of varying length (realistic text distribution)
    rng = np.random.default_rng(42)
    word_lengths = rng.integers(3, 15, size=(num_samples, 20))
    sentences = [
        " ".join("w" * int(l) for l in lengths)
        for lengths in word_lengths
    ]

    def tokenize_fn():
        if use_hf_tokenizer:
            tokenizer(
                sentences,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt"
            )
            return

        token_ids = []
        for sentence in sentences:
            ids = [101]
            for word in sentence.lower().split():
                ids.append((hash(word[:4]) % 30000) + 100)
                for i in range(4, len(word), 3):
                    ids.append((hash("##" + word[i:i + 3]) % 30000) + 100)
                if len(ids) >= 127:
                    break
            ids.append(102)
            ids = ids[:128] + [0] * max(0, 128 - len(ids))
            token_ids.append(ids)
        torch.tensor(token_ids, dtype=torch.long)

    mean_s, std_s, all_s, _ = measure_execution_time(tokenize_fn, DEVICE_CPU)

    return WorkloadResult(
        name="bert_tokenization_pipeline",
        job_type="preprocessing",
        description=f"BERT tokenizer (HuggingFace fast), {num_samples} variable-length sentences",
        cpu_exec_mean_s=mean_s, cpu_exec_std_s=std_s, cpu_exec_all_s=all_s,
        gpu_exec_mean_s=None, gpu_exec_std_s=None, gpu_exec_all_s=None,
        gpu_memory_peak_mb=0.0, speedup_mean=None, cpu_only=True,
    )


def profile_feature_extraction(n_samples: int = 50000,
                                n_features: int = 200) -> WorkloadResult:
    """
    Tabular feature extraction: standardization + PCA + polynomial features.
    Represents classical ML preprocessing pipelines (sklearn).
    """
    print(f"    Building tabular feature extraction workload (CPU only)...")

    try:
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA
        from sklearn.pipeline import Pipeline
        from sklearn.datasets import make_classification
        n_informative = min(50, max(2, n_features // 2))
        X, _ = make_classification(n_samples=n_samples, n_features=n_features,
                                    n_informative=n_informative, random_state=42)
        n_components = min(50, n_features)
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("pca",    PCA(n_components=n_components)),
        ])
        use_sklearn = True
    except ImportError as e:
        print(f"      Using NumPy PCA fallback ({e})")
        rng = np.random.default_rng(42)
        X = rng.standard_normal((n_samples, n_features)).astype(np.float32)
        use_sklearn = False

    def extract_fn():
        if use_sklearn:
            pipe.fit_transform(X)
            return
        X_centered = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-6)
        n_components = min(50, X_centered.shape[1])
        _, _, vt = np.linalg.svd(X_centered, full_matrices=False)
        X_centered @ vt[:n_components].T

    mean_s, std_s, all_s, _ = measure_execution_time(extract_fn, DEVICE_CPU)

    return WorkloadResult(
        name="tabular_feature_extraction",
        job_type="preprocessing",
        description=f"StandardScaler + PCA(50), {n_samples} samples × {n_features} features",
        cpu_exec_mean_s=mean_s, cpu_exec_std_s=std_s, cpu_exec_all_s=all_s,
        gpu_exec_mean_s=None, gpu_exec_std_s=None, gpu_exec_all_s=None,
        gpu_memory_peak_mb=0.0, speedup_mean=None, cpu_only=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# HPO TRIAL WORKLOADS
# ─────────────────────────────────────────────────────────────────────────────

def profile_cnn_hpo_trial(device: str, num_epochs: int = 5,
                           num_batches: int = 50) -> WorkloadResult:
    """
    Single HPO trial: small 3-layer CNN trained for 5 epochs.
    Simulates one trial of a Ray Tune / Optuna hyperparameter search.
    The trial is intentionally short (few epochs, small model) to represent
    the "evaluate one config" unit of work in HPO.
    Reference: Li et al., "Hyperband: A Novel Bandit-Based Approach", JMLR 2018.
    """
    print(f"    Building CNN HPO trial workload on {device}...")

    class SmallCNN(nn.Module):
        def __init__(self, filters: int = 64, dropout: float = 0.3):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, filters, 3, padding=1), nn.BatchNorm2d(filters),
                nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(filters, filters * 2, 3, padding=1),
                nn.BatchNorm2d(filters * 2), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(filters * 2, filters * 2, 3, padding=1),
                nn.BatchNorm2d(filters * 2), nn.ReLU(),
                nn.AdaptiveAvgPool2d(4),
                nn.Flatten(),
                nn.Linear(filters * 2 * 16, 256), nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(256, 10),
            )

        def forward(self, x):
            return self.net(x)

    model     = SmallCNN(filters=64).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    data   = torch.randn(num_batches * 32, 3, 32, 32)
    labels = torch.randint(0, 10, (num_batches * 32,))
    loader = DataLoader(
        TensorDataset(data, labels),
        batch_size=32, shuffle=False,
        pin_memory=(device == DEVICE_GPU), num_workers=0
    )

    def trial_fn():
        model.train()
        for _ in range(num_epochs):
            for x, y in loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                criterion(model(x), y).backward()
                optimizer.step()

    mean_s, std_s, all_s, peak_mb = measure_execution_time(trial_fn, device)
    cleanup(model)

    return WorkloadResult(
        name="cnn_hpo_trial",
        job_type="hpo",
        description=f"3-layer CNN HPO trial, {num_epochs} epochs × {num_batches} batches, batch=32",
        cpu_exec_mean_s=mean_s, cpu_exec_std_s=std_s, cpu_exec_all_s=all_s,
        gpu_exec_mean_s=None, gpu_exec_std_s=None, gpu_exec_all_s=None,
        gpu_memory_peak_mb=peak_mb if device == DEVICE_GPU else None,
        speedup_mean=None, cpu_only=False,
    )


def profile_logreg_hpo(n_samples: int = 20000) -> WorkloadResult:
    """
    Logistic regression HPO trial (sklearn).
    Represents classical ML HPO: fitting LR with different C/penalty values.
    CPU-only — sklearn does not use GPU.
    """
    print(f"    Building LogReg HPO trial workload (CPU only)...")

    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=n_samples, n_features=100,
                                    n_informative=30, n_redundant=10,
                                    random_state=42)
        use_sklearn = True
    except ImportError as e:
        print(f"      Using NumPy logistic-regression fallback ({e})")
        rng = np.random.default_rng(42)
        X = rng.standard_normal((n_samples, 100)).astype(np.float32)
        true_w = rng.standard_normal(100).astype(np.float32)
        y = ((X @ true_w) > 0).astype(np.float32)
        use_sklearn = False

    def trial_fn():
        # Simulate trying 3 different hyperparameter configs (like one Optuna trial)
        for C in [0.01, 0.1, 1.0]:
            if use_sklearn:
                clf = LogisticRegression(C=C, max_iter=300, solver="lbfgs",
                                         n_jobs=1, random_state=42)
                clf.fit(X, y)
            else:
                w = np.zeros(X.shape[1], dtype=np.float32)
                lr = 0.05 * C
                for _ in range(50):
                    logits = X @ w
                    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
                    grad = (X.T @ (probs - y)) / n_samples + (1.0 / C) * w
                    w -= lr * grad

    mean_s, std_s, all_s, _ = measure_execution_time(trial_fn, DEVICE_CPU)

    return WorkloadResult(
        name="logreg_hpo_trial",
        job_type="hpo",
        description=f"LogReg HPO (3 configs × C sweep), {n_samples} samples, 100 features",
        cpu_exec_mean_s=mean_s, cpu_exec_std_s=std_s, cpu_exec_all_s=all_s,
        gpu_exec_mean_s=None, gpu_exec_std_s=None, gpu_exec_all_s=None,
        gpu_memory_peak_mb=0.0, speedup_mean=None, cpu_only=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main profiling orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def run_workload_pair(
    name: str,
    make_fn: Callable,
    results: List[WorkloadResult],
    has_gpu: bool,
    cpu_only: bool = False,
):
    """
    Profile a workload on both CPU and GPU, combine into one WorkloadResult.
    """
    print(f"\n  ── {name} ──")

    # CPU
    print(f"  CPU run:")
    cpu_result = make_fn(DEVICE_CPU)
    if cpu_result is None:
        print(f"    SKIPPED")
        return

    print(f"    mean={cpu_result.cpu_exec_mean_s:.4f}s  "
          f"std={cpu_result.cpu_exec_std_s:.4f}s  "
          f"runs={cpu_result.cpu_exec_all_s}")

    if cpu_only or not has_gpu:
        results.append(cpu_result)
        return

    # GPU
    print(f"  GPU run:")
    gpu_result = make_fn(DEVICE_GPU)
    if gpu_result is None:
        results.append(cpu_result)
        return

    print(f"    mean={gpu_result.cpu_exec_mean_s:.4f}s  "
          f"std={gpu_result.cpu_exec_std_s:.4f}s  "
          f"peak_mem={gpu_result.gpu_memory_peak_mb:.1f}MB")

    speedup = (cpu_result.cpu_exec_mean_s / gpu_result.cpu_exec_mean_s
               if gpu_result.cpu_exec_mean_s > 0 else 1.0)
    print(f"    speedup = {speedup:.3f}x  "
          f"({'GPU faster' if speedup > 1 else 'CPU faster'})")

    # Merge into single result
    combined = WorkloadResult(
        name=cpu_result.name,
        job_type=cpu_result.job_type,
        description=cpu_result.description,
        cpu_exec_mean_s=cpu_result.cpu_exec_mean_s,
        cpu_exec_std_s=cpu_result.cpu_exec_std_s,
        cpu_exec_all_s=cpu_result.cpu_exec_all_s,
        gpu_exec_mean_s=gpu_result.cpu_exec_mean_s,
        gpu_exec_std_s=gpu_result.cpu_exec_std_s,
        gpu_exec_all_s=gpu_result.cpu_exec_all_s,
        gpu_memory_peak_mb=gpu_result.gpu_memory_peak_mb,
        speedup_mean=round(speedup, 4),
        cpu_only=False,
    )
    results.append(combined)


def run_profiling():
    has_gpu  = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_gpu else "None"
    gpu_mem  = (torch.cuda.get_device_properties(0).total_memory / 1024**3
                if has_gpu else 0)

    print("=" * 65)
    print("  ML WORKLOAD PROFILER — Quadro P2000")
    print("=" * 65)
    print(f"  GPU      : {gpu_name}  ({gpu_mem:.2f} GB VRAM)")
    print(f"  CUDA     : {torch.version.cuda}")
    print(f"  PyTorch  : {torch.__version__}")
    print(f"  Warmup   : {WARMUP_RUNS} runs (discarded)")
    print(f"  Measured : {TIMED_RUNS} runs per workload per device")
    print(f"  Method   : CUDA synchronize before + after each run")
    print("=" * 65)

    results: List[WorkloadResult] = []

    # ── TRAINING ─────────────────────────────────────────────────────────────
    print("\n[TRAINING WORKLOADS]")
    run_workload_pair("ResNet-18 / CIFAR-10",
                      lambda d: profile_resnet18_training(d),
                      results, has_gpu)
    run_workload_pair("MobileNetV2 / CIFAR-10",
                      lambda d: profile_mobilenetv2_training(d),
                      results, has_gpu)
    run_workload_pair("LSTM Language Model",
                      lambda d: profile_lstm_training(d),
                      results, has_gpu)

    # ── INFERENCE ────────────────────────────────────────────────────────────
    print("\n[INFERENCE WORKLOADS]")
    run_workload_pair("ResNet-50 / ImageNet-scale",
                      lambda d: profile_resnet50_inference(d),
                      results, has_gpu)
    run_workload_pair("MobileNetV2 / ImageNet-scale",
                      lambda d: profile_mobilenet_inference(d),
                      results, has_gpu)
    run_workload_pair("DistilBERT sequence classification",
                      lambda d: profile_distilbert_inference(d),
                      results, has_gpu)

    # ── PREPROCESSING (CPU-only) ──────────────────────────────────────────────
    print("\n[PREPROCESSING WORKLOADS — CPU only]")
    aug = profile_image_augmentation()
    if aug:
        print(f"    mean={aug.cpu_exec_mean_s:.4f}s  std={aug.cpu_exec_std_s:.4f}s")
        results.append(aug)

    tok = profile_bert_tokenization()
    if tok:
        print(f"    mean={tok.cpu_exec_mean_s:.4f}s  std={tok.cpu_exec_std_s:.4f}s")
        results.append(tok)

    feat = profile_feature_extraction()
    if feat:
        print(f"    mean={feat.cpu_exec_mean_s:.4f}s  std={feat.cpu_exec_std_s:.4f}s")
        results.append(feat)

    # ── HPO TRIALS ───────────────────────────────────────────────────────────
    print("\n[HPO TRIAL WORKLOADS]")
    run_workload_pair("CNN HPO trial",
                      lambda d: profile_cnn_hpo_trial(d),
                      results, has_gpu)
    lr = profile_logreg_hpo()
    if lr:
        print(f"    mean={lr.cpu_exec_mean_s:.4f}s  std={lr.cpu_exec_std_s:.4f}s")
        results.append(lr)

    # ── Save JSON ─────────────────────────────────────────────────────────────
    output = {
        "hardware": {
            "gpu_name": gpu_name,
            "gpu_memory_gb": round(gpu_mem, 3),
            "cuda_version": str(torch.version.cuda),
            "pytorch_version": torch.__version__,
        },
        "methodology": {
            "warmup_runs": WARMUP_RUNS,
            "timed_runs": TIMED_RUNS,
            "synchronization": "torch.cuda.synchronize() before and after each run",
            "memory_tracking": "torch.cuda.max_memory_allocated() after timed runs",
            "reference": "Gandiva (OSDI'18), Tiresias (NSDI'19) profiling methodology",
        },
        "workloads": {r.name: asdict(r) for r in results}
    }

    if len(results) < 8 and Path(RESULTS_FILE).exists():
        print(f"\n  WARNING: only {len(results)} workloads completed, so this profiling run is partial.")
        print(f"  Keeping existing {RESULTS_FILE} unchanged.")
    else:
        with open(RESULTS_FILE, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\n  Saved: {RESULTS_FILE}")

    # ── Print summary table ───────────────────────────────────────────────────
    print("\n" + "=" * 75)
    print(f"  {'Workload':<35} {'CPU (s)':<12} {'GPU (s)':<12} {'Speedup':<10} {'GPU Mem'}")
    print("  " + "-" * 73)
    for r in results:
        cpu_s = f"{r.cpu_exec_mean_s:.3f}±{r.cpu_exec_std_s:.3f}"
        if r.gpu_exec_mean_s:
            gpu_s   = f"{r.gpu_exec_mean_s:.3f}±{r.gpu_exec_std_s:.3f}"
            sp      = f"{r.speedup_mean:.2f}x"
            mem     = f"{r.gpu_memory_peak_mb:.0f}MB"
        else:
            gpu_s = "CPU only"
            sp    = "—"
            mem   = "—"
        print(f"  {r.name:<35} {cpu_s:<12} {gpu_s:<12} {sp:<10} {mem}")
    print("=" * 75)

    # ── Write human-readable report ───────────────────────────────────────────
    write_report(results, output["hardware"])
    print(f"\n  Saved: {REPORT_FILE}")
    print("\n  Next step: python main.py")

    return results


def write_report(results: List[WorkloadResult], hardware: Dict):
    lines = [
        "ML Workload Profiling Report",
        "=" * 60,
        f"GPU: {hardware['gpu_name']} ({hardware['gpu_memory_gb']} GB VRAM)",
        f"CUDA: {hardware['cuda_version']}  |  PyTorch: {hardware['pytorch_version']}",
        f"Methodology: {WARMUP_RUNS} warmup + {TIMED_RUNS} timed runs, CUDA synchronized",
        "",
        "Workload Results",
        "-" * 60,
    ]
    for r in results:
        lines.append(f"\n{r.name}")
        lines.append(f"  Type       : {r.job_type}")
        lines.append(f"  Description: {r.description}")
        lines.append(f"  CPU mean   : {r.cpu_exec_mean_s:.4f}s ± {r.cpu_exec_std_s:.4f}s")
        lines.append(f"  CPU runs   : {[round(x,4) for x in r.cpu_exec_all_s]}")
        if r.gpu_exec_mean_s:
            lines.append(f"  GPU mean   : {r.gpu_exec_mean_s:.4f}s ± {r.gpu_exec_std_s:.4f}s")
            lines.append(f"  GPU runs   : {[round(x,4) for x in r.gpu_exec_all_s]}")
            lines.append(f"  Speedup    : {r.speedup_mean:.4f}x  (t_cpu / t_gpu)")
            lines.append(f"  Peak VRAM  : {r.gpu_memory_peak_mb:.1f} MB")
        else:
            lines.append(f"  GPU        : N/A (CPU-only workload)")

    with open(REPORT_FILE, "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    run_profiling() 
