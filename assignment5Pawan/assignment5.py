import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import time
import os
import threading
import copy

# ============================================================
# DEVICE
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ============================================================
# LENET-5 (MATCHES ASSIGNMENT 3 ARCHITECTURE)
# ============================================================
class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()

        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)
        self.pool = nn.AvgPool2d(2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)

        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(torch.tanh(self.conv1(x)))
        x = self.pool(torch.tanh(self.conv2(x)))
        x = x.view(-1, 16 * 4 * 4)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        x = self.fc3(x)
        return x


# ============================================================
# DATASET
# ============================================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = torchvision.datasets.MNIST(
    root='./data', train=True, download=True, transform=transform
)

train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=64, shuffle=True
)


# ============================================================
# INIT MODEL
# ============================================================
def initialize():
    model = LeNet5().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    return model, criterion, optimizer


# ============================================================
# STRATEGY 1: SYNC CHECKPOINT
# ============================================================
def train_sync(epochs=100):
    print("\n===== SYNC CHECKPOINT =====")

    model, criterion, optimizer = initialize()
    os.makedirs("sync_ckpt", exist_ok=True)

    start = time.time()

    for epoch in range(epochs):
        running_loss = 0.0
        epoch_start = time.time()

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)   # ✅ FIXED
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # BLOCKING SAVE
        torch.save(model.state_dict(), f"sync_ckpt/epoch_{epoch+1}.pt")

        print(f"[SYNC] Epoch {epoch+1}, Loss={running_loss:.4f}, Time={time.time()-epoch_start:.2f}s")

    total = time.time() - start
    print(f"[SYNC] Total Time: {total:.2f}s")
    return total


# ============================================================
# ASYNC SAVE HELPER
# ============================================================
def async_save(state, path):
    torch.save(state, path)


# ============================================================
# STRATEGY 2: ASYNC persist()
# ============================================================
def train_async(epochs=100):
    print("\n===== ASYNC persist() =====")

    model, criterion, optimizer = initialize()
    os.makedirs("async_ckpt", exist_ok=True)

    threads = []
    start = time.time()

    for epoch in range(epochs):
        running_loss = 0.0
        epoch_start = time.time()

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)   # ✅ FIXED HERE
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        state = {
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict()
        }

        t = threading.Thread(target=async_save, args=(state, f"async_ckpt/epoch_{epoch+1}.pt"))
        t.start()
        threads.append(t)

        print(f"[ASYNC] Epoch {epoch+1}, Loss={running_loss:.4f}, Time={time.time()-epoch_start:.2f}s")

    for t in threads:
        t.join()

    total = time.time() - start
    print(f"[ASYNC] Total Time: {total:.2f}s")
    return total


# ============================================================
# STRATEGY 3: SNAPSHOT + persist()
# ============================================================
def train_snapshot(epochs=100):
    print("\n===== SNAPSHOT + persist() =====")

    model, criterion, optimizer = initialize()
    os.makedirs("snapshot_ckpt", exist_ok=True)

    threads = []
    start = time.time()

    for epoch in range(epochs):
        running_loss = 0.0
        epoch_start = time.time()

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)   # ✅ FIXED
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # SNAPSHOT
        snapshot = copy.deepcopy({
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict()
        })

        t = threading.Thread(target=async_save, args=(snapshot, f"snapshot_ckpt/epoch_{epoch+1}.pt"))
        t.start()
        threads.append(t)

        print(f"[SNAPSHOT] Epoch {epoch+1}, Loss={running_loss:.4f}, Time={time.time()-epoch_start:.2f}s")

    for t in threads:
        t.join()

    total = time.time() - start
    print(f"[SNAPSHOT] Total Time: {total:.2f}s")
    return total


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("Assignment 5 - Problem 3 Running...")

    sync_time = train_sync()
    async_time = train_async()
    snapshot_time = train_snapshot()

    print("\n========= FINAL RESULT =========")
    print(f"SYNC       : {sync_time:.2f} sec")
    print(f"ASYNC      : {async_time:.2f} sec")
    print(f"SNAPSHOT   : {snapshot_time:.2f} sec")
    print("================================")