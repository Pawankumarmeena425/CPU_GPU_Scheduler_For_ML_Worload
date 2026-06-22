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
# LeNet-5 Architecture
# Based on LeCun et al. paper
# =========================================================

class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),      # C1
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2),         # S2

            nn.Conv2d(6, 16, kernel_size=5),     # C3
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2),         # S4
        )

        self.classifier = nn.Sequential(
            nn.Linear(16 * 4 * 4, 120),          # C5
            nn.Tanh(),

            nn.Linear(120, 84),                  # F6
            nn.Tanh(),

            nn.Linear(84, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# =========================================================
# Dataset
# =========================================================

transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
])

train_dataset = datasets.MNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================================================
# Utility Functions
# =========================================================

def evaluate(model):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    return accuracy


# =========================================================
# Strategy 1:
# Synchronous Checkpointing
# =========================================================

def train_sync(num_epochs=100):

    print("\n===== Strategy 1: Synchronous Checkpointing =====")

    model = LeNet5().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    start_time = time.time()

    accuracy_history = []
    rows = []

    for epoch in range(num_epochs):

        epoch_start = time.time()

        model.train()

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

        # checkpoint (measure save time)
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict()
        }

        save_start = time.time()
        torch.save(checkpoint, f'checkpoints_sync/epoch_{epoch}.pth')
        # artificial disk latency
        time.sleep(0.1)
        save_time = time.time() - save_start

        acc = evaluate(model)
        accuracy_history.append(acc)

        epoch_time = time.time() - epoch_start
        rows.append((epoch, epoch_time, save_time, acc))

        print(f"Epoch [{epoch+1}/{num_epochs}], Accuracy: {acc:.2f}%, SaveTime: {save_time:.3f}s, EpochTime: {epoch_time:.3f}s")

    total_time = time.time() - start_time

    # write CSV
    with open('results_sync.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'epoch_time', 'save_time', 'accuracy'])
        writer.writerows(rows)

    return total_time, accuracy_history


# =========================================================
# Strategy 2:
# persist() pipelining
# =========================================================

def async_save(checkpoint, path, epoch, save_queue):
    start = time.time()
    try:
        torch.save(checkpoint, path)
    except Exception as e:
        print(f"Async save failed for {path}: {e}")
    duration = time.time() - start
    # simulate disk latency
    time.sleep(0.1)
    try:
        save_queue.put((epoch, duration))
    except Exception:
        pass


def train_persist_pipeline(num_epochs=100):

    print("\n===== Strategy 2: Persist() Pipelining =====")

    model = LeNet5().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    start_time = time.time()

    accuracy_history = []

    threads = []
    save_queue = queue.Queue()
    rows = []

    for epoch in range(num_epochs):

        epoch_start = time.time()

        model.train()

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict()
        }

        checkpoint_copy = copy.deepcopy(checkpoint)

        save_path = f'checkpoints_persist/epoch_{epoch}.pth'

        t = threading.Thread(
            target=async_save,
            args=(checkpoint_copy, save_path, epoch, save_queue)
        )

        t.start()
        threads.append(t)

        acc = evaluate(model)
        accuracy_history.append(acc)

        epoch_time = time.time() - epoch_start
        rows.append((epoch, epoch_time, None, acc))

        print(f"Epoch [{epoch+1}/{num_epochs}], Accuracy: {acc:.2f}%, EpochTime: {epoch_time:.3f}s")

    for t in threads:
        t.join()

    # collect save times reported by background threads
    save_times = {}
    while not save_queue.empty():
        e, d = save_queue.get()
        save_times[e] = d

    # merge save times into rows
    rows_filled = []
    for (e, epoch_time, _, acc) in rows:
        s = save_times.get(e, 0.0)
        rows_filled.append((e, epoch_time, s, acc))

    with open('results_persist.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'epoch_time', 'save_time', 'accuracy'])
        writer.writerows(rows_filled)

    total_time = time.time() - start_time

    return total_time, accuracy_history


# =========================================================
# Strategy 3:
# snapshot() + persist() pipelining
# =========================================================

def train_snapshot_pipeline(num_epochs=100):

    print("\n===== Strategy 3: Snapshot() + Persist() Pipelining =====")

    model = LeNet5().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    start_time = time.time()

    accuracy_history = []

    threads = []
    save_queue = queue.Queue()
    rows = []

    for epoch in range(num_epochs):

        epoch_start = time.time()

        model.train()

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

        # snapshot in memory
        snapshot = {
            'epoch': epoch,
            'model_state_dict': copy.deepcopy(model.state_dict()),
            'optimizer_state_dict': copy.deepcopy(optimizer.state_dict())
        }

        save_path = f'checkpoints_snapshot/epoch_{epoch}.pth'

        t = threading.Thread(
            target=async_save,
            args=(snapshot, save_path, epoch, save_queue)
        )

        t.start()
        threads.append(t)

        acc = evaluate(model)
        accuracy_history.append(acc)

        epoch_time = time.time() - epoch_start
        rows.append((epoch, epoch_time, None, acc))

        print(f"Epoch [{epoch+1}/{num_epochs}], Accuracy: {acc:.2f}%, EpochTime: {epoch_time:.3f}s")

    for t in threads:
        t.join()

    save_times = {}
    while not save_queue.empty():
        e, d = save_queue.get()
        save_times[e] = d

    rows_filled = []
    for (e, epoch_time, _, acc) in rows:
        s = save_times.get(e, 0.0)
        rows_filled.append((e, epoch_time, s, acc))

    with open('results_snapshot.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'epoch_time', 'save_time', 'accuracy'])
        writer.writerows(rows_filled)

    total_time = time.time() - start_time

    return total_time, accuracy_history


# =========================================================
# Create directories
# =========================================================

os.makedirs("checkpoints_sync", exist_ok=True)
os.makedirs("checkpoints_persist", exist_ok=True)
os.makedirs("checkpoints_snapshot", exist_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Checkpointing experiments')
    parser.add_argument('--epochs', '-e', type=int, default=100,
                        help='number of epochs for each run')
    args = parser.parse_args()

    # =========================================================
    # Run Experiments
    # =========================================================

    # reproducibility
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    print(f"Using device: {device}")

    sync_time, sync_acc = train_sync(num_epochs=args.epochs)

    persist_time, persist_acc = train_persist_pipeline(num_epochs=args.epochs)

    snapshot_time, snapshot_acc = train_snapshot_pipeline(num_epochs=args.epochs)

# =========================================================
# Final Comparison
# =========================================================

print("\n================ FINAL RESULTS ================")

print(f"Synchronous Checkpointing Time: {sync_time:.2f} sec")

print(f"Persist() Pipelining Time: {persist_time:.2f} sec")

print(f"Snapshot() + Persist() Time: {snapshot_time:.2f} sec")

# =========================================================
# Plot Accuracy
# =========================================================

plt.figure(figsize=(10, 6))

plt.plot(sync_acc, label='Synchronous')
plt.plot(persist_acc, label='Persist Pipeline')
plt.plot(snapshot_acc, label='Snapshot + Persist')

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy Comparison")

plt.legend()

plt.savefig("accuracy_comparison.png")

# =========================================================
# Plot Training Time
# =========================================================

methods = [
    "Synchronous",
    "Persist Pipeline",
    "Snapshot + Persist"
]

times = [
    sync_time,
    persist_time,
    snapshot_time
]

plt.figure(figsize=(8, 5))

plt.bar(methods, times)

plt.ylabel("Training Time (sec)")
plt.title("Checkpointing Strategy Comparison")

plt.savefig("time_comparison.png")

print("\nPlots saved successfully.")