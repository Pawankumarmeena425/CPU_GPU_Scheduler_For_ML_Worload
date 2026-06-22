import os
import time
import copy
import threading
import queue
import torch
import random
import numpy as np
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import csv
import argparse

# =========================================================
# Model Definition (LeNet-5 style)
# =========================================================

class ConvNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.feature_block = nn.Sequential(
            nn.Conv2d(1, 6, 5),
            nn.Tanh(),
            nn.AvgPool2d(2),

            nn.Conv2d(6, 16, 5),
            nn.Tanh(),
            nn.AvgPool2d(2),
        )

        self.fc_block = nn.Sequential(
            nn.Linear(16 * 4 * 4, 120),
            nn.Tanh(),

            nn.Linear(120, 84),
            nn.Tanh(),

            nn.Linear(84, 10)
        )

    def forward(self, x):
        x = self.feature_block(x)
        x = torch.flatten(x, start_dim=1)
        x = self.fc_block(x)
        return x


# =========================================================
# Data Preparation
# =========================================================

transform_pipeline = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])

train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transform_pipeline)
test_data = datasets.MNIST(root="./data", train=False, download=True, transform=transform_pipeline)

train_iter = DataLoader(train_data, batch_size=64, shuffle=True)
test_iter = DataLoader(test_data, batch_size=64)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================================
# Evaluation Routine
# =========================================================

def compute_accuracy(net):
    net.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for imgs, lbls in test_iter:
            imgs, lbls = imgs.to(device), lbls.to(device)

            preds = net(imgs)
            _, pred_labels = torch.max(preds, dim=1)

            total += lbls.size(0)
            correct += (pred_labels == lbls).sum().item()

    return (100.0 * correct) / total


# =========================================================
# Strategy 1: Blocking Save
# =========================================================

def run_sync(epochs=100):
    print("\n=== Strategy 1: Blocking Checkpoint ===")

    net = ConvNet().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=1e-3)

    overall_start = time.time()

    acc_log = []
    log_rows = []

    for ep in range(epochs):
        ep_start = time.time()
        net.train()

        for imgs, lbls in train_iter:
            imgs, lbls = imgs.to(device), lbls.to(device)

            optimizer.zero_grad()
            outputs = net(imgs)
            loss = loss_fn(outputs, lbls)
            loss.backward()
            optimizer.step()

        state = {
            "epoch": ep,
            "model": net.state_dict(),
            "optim": optimizer.state_dict()
        }

        t0 = time.time()
        torch.save(state, f"checkpoints_sync/ep_{ep}.pth")
        time.sleep(0.1)
        save_dur = time.time() - t0

        acc = compute_accuracy(net)
        acc_log.append(acc)

        ep_dur = time.time() - ep_start
        log_rows.append((ep, ep_dur, save_dur, acc))

        print(f"[{ep+1}/{epochs}] Acc={acc:.2f}% | Save={save_dur:.3f}s | Epoch={ep_dur:.3f}s")

    total_dur = time.time() - overall_start

    with open("results_sync.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "epoch_time", "save_time", "accuracy"])
        writer.writerows(log_rows)

    return total_dur, acc_log


# =========================================================
# Async Save Helper
# =========================================================

def background_save(obj, filepath, ep, q):
    t0 = time.time()
    try:
        torch.save(obj, filepath)
    except Exception as err:
        print(f"Save error @ {ep}: {err}")
    duration = time.time() - t0

    time.sleep(0.1)

    try:
        q.put((ep, duration))
    except:
        pass


# =========================================================
# Strategy 2: Async Persist
# =========================================================

def run_async(epochs=100):
    print("\n=== Strategy 2: Async Persist ===")

    net = ConvNet().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=1e-3)

    start = time.time()

    acc_log = []
    workers = []
    q = queue.Queue()
    records = []

    for ep in range(epochs):
        ep_start = time.time()
        net.train()

        for imgs, lbls in train_iter:
            imgs, lbls = imgs.to(device), lbls.to(device)

            optimizer.zero_grad()
            loss = loss_fn(net(imgs), lbls)
            loss.backward()
            optimizer.step()

        state = {
            "epoch": ep,
            "model": net.state_dict(),
            "optim": optimizer.state_dict()
        }

        cp = copy.deepcopy(state)
        path = f"checkpoints_persist/ep_{ep}.pth"

        t = threading.Thread(target=background_save, args=(cp, path, ep, q))
        t.start()
        workers.append(t)

        acc = compute_accuracy(net)
        acc_log.append(acc)

        ep_dur = time.time() - ep_start
        records.append((ep, ep_dur, None, acc))

        print(f"[{ep+1}/{epochs}] Acc={acc:.2f}% | Epoch={ep_dur:.3f}s")

    for t in workers:
        t.join()

    save_map = {}
    while not q.empty():
        e, d = q.get()
        save_map[e] = d

    final_rows = []
    for e, t_ep, _, acc in records:
        final_rows.append((e, t_ep, save_map.get(e, 0.0), acc))

    with open("results_persist.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "epoch_time", "save_time", "accuracy"])
        writer.writerows(final_rows)

    return time.time() - start, acc_log


# =========================================================
# Strategy 3: Snapshot + Async Save
# =========================================================

def run_snapshot(epochs=100):
    print("\n=== Strategy 3: Snapshot + Async ===")

    net = ConvNet().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=1e-3)

    start = time.time()

    acc_log = []
    workers = []
    q = queue.Queue()
    records = []

    for ep in range(epochs):
        ep_start = time.time()
        net.train()

        for imgs, lbls in train_iter:
            imgs, lbls = imgs.to(device), lbls.to(device)

            optimizer.zero_grad()
            loss = loss_fn(net(imgs), lbls)
            loss.backward()
            optimizer.step()

        snap = {
            "epoch": ep,
            "model": copy.deepcopy(net.state_dict()),
            "optim": copy.deepcopy(optimizer.state_dict())
        }

        path = f"checkpoints_snapshot/ep_{ep}.pth"

        t = threading.Thread(target=background_save, args=(snap, path, ep, q))
        t.start()
        workers.append(t)

        acc = compute_accuracy(net)
        acc_log.append(acc)

        ep_dur = time.time() - ep_start
        records.append((ep, ep_dur, None, acc))

        print(f"[{ep+1}/{epochs}] Acc={acc:.2f}% | Epoch={ep_dur:.3f}s")

    for t in workers:
        t.join()

    save_map = {}
    while not q.empty():
        e, d = q.get()
        save_map[e] = d

    final_rows = []
    for e, t_ep, _, acc in records:
        final_rows.append((e, t_ep, save_map.get(e, 0.0), acc))

    with open("results_snapshot.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "epoch_time", "save_time", "accuracy"])
        writer.writerows(final_rows)

    return time.time() - start, acc_log


# =========================================================
# Setup
# =========================================================

os.makedirs("checkpoints_sync", exist_ok=True)
os.makedirs("checkpoints_persist", exist_ok=True)
os.makedirs("checkpoints_snapshot", exist_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--epochs", type=int, default=100)
    args = parser.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    print(f"Device: {device}")

    t1, a1 = run_sync(args.epochs)
    t2, a2 = run_async(args.epochs)
    t3, a3 = run_snapshot(args.epochs)

    print("\n=== FINAL SUMMARY ===")
    print(f"Sync Time: {t1:.2f}s")
    print(f"Persist Time: {t2:.2f}s")
    print(f"Snapshot Time: {t3:.2f}s")

    # Accuracy Plot
    plt.figure(figsize=(10, 6))
    plt.plot(a1, label="Sync")
    plt.plot(a2, label="Persist")
    plt.plot(a3, label="Snapshot")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig("accuracy_comparison.png")

    # Time Plot
    plt.figure(figsize=(8, 5))
    plt.bar(["Sync", "Persist", "Snapshot"], [t1, t2, t3])
    plt.ylabel("Time (sec)")
    plt.savefig("time_comparison.png")

    print("Plots generated.")