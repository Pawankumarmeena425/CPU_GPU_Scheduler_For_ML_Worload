import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import time
import os
import threading
import copy
import csv

# ============================================================
# DEVICE
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ============================================================
# MODEL
# ============================================================
class LeNet5(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.pool = nn.AvgPool2d(2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16*4*4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(torch.tanh(self.conv1(x)))
        x = self.pool(torch.tanh(self.conv2(x)))
        x = x.view(-1, 16*4*4)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)

# ============================================================
# DATA
# ============================================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64)

# ============================================================
# EVALUATION (ACCURACY)
# ============================================================
def evaluate(model):
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            _, pred = torch.max(outputs, 1)
            total += y.size(0)
            correct += (pred == y).sum().item()

    return 100 * correct / total

# ============================================================
# INIT
# ============================================================
def init():
    model = LeNet5().to(device)
    return model, nn.CrossEntropyLoss(), optim.SGD(model.parameters(), lr=0.01)

# ============================================================
# SYNC
# ============================================================
def train_sync(epochs):
    model, criterion, optimizer = init()
    os.makedirs("sync_ckpt", exist_ok=True)

    rows = []
    start = time.time()

    for e in range(epochs):
        ep_start = time.time()

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        save_start = time.time()
        torch.save(model.state_dict(), f"sync_ckpt/{e}.pt")
        save_time = time.time() - save_start

        acc = evaluate(model)
        ep_time = time.time() - ep_start

        rows.append((e, ep_time, save_time, acc))

        print(f"[SYNC] Epoch {e+1} | Time={ep_time:.2f}s | Save={save_time:.4f}s | Acc={acc:.2f}%")

    with open("sync.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "epoch_time", "save_time", "accuracy"])
        writer.writerows(rows)

    return time.time()-start

# ============================================================
# ASYNC
# ============================================================
def async_save(obj, path):
    torch.save(obj, path)

def train_async(epochs):
    model, criterion, optimizer = init()
    os.makedirs("async_ckpt", exist_ok=True)

    threads = []
    rows = []
    start = time.time()

    for e in range(epochs):
        ep_start = time.time()

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        save_start = time.time()
        t = threading.Thread(target=async_save, args=(model.state_dict(), f"async_ckpt/{e}.pt"))
        t.start()
        threads.append(t)
        save_time = time.time() - save_start

        acc = evaluate(model)
        ep_time = time.time() - ep_start

        rows.append((e, ep_time, save_time, acc))

        print(f"[ASYNC] Epoch {e+1} | Time={ep_time:.2f}s | Save={save_time:.4f}s | Acc={acc:.2f}%")

    for t in threads:
        t.join()

    with open("async.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "epoch_time", "save_time", "accuracy"])
        writer.writerows(rows)

    return time.time()-start

# ============================================================
# SNAPSHOT
# ============================================================
def train_snapshot(epochs):
    model, criterion, optimizer = init()
    os.makedirs("snapshot_ckpt", exist_ok=True)

    threads = []
    rows = []
    start = time.time()

    for e in range(epochs):
        ep_start = time.time()

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        snapshot = copy.deepcopy(model.state_dict())

        save_start = time.time()
        t = threading.Thread(target=async_save, args=(snapshot, f"snapshot_ckpt/{e}.pt"))
        t.start()
        threads.append(t)
        save_time = time.time() - save_start

        acc = evaluate(model)
        ep_time = time.time() - ep_start

        rows.append((e, ep_time, save_time, acc))

        print(f"[SNAP] Epoch {e+1} | Time={ep_time:.2f}s | Save={save_time:.4f}s | Acc={acc:.2f}%")

    for t in threads:
        t.join()

    with open("snapshot.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "epoch_time", "save_time", "accuracy"])
        writer.writerows(rows)

    return time.time()-start

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    EPOCHS =100   # change to 100 later
    print("Assignment 5 - Problem 3 Running...")

    sync_time= train_sync(EPOCHS)
    async_time = train_async(EPOCHS)
    snapshot_time = train_snapshot(EPOCHS)



    print("\n========= FINAL RESULT =========")
    print(f"SYNC       : {sync_time:.2f} sec")
    print(f"ASYNC      : {async_time:.2f} sec")
    print(f"SNAPSHOT   : {snapshot_time:.2f} sec")
    print("================================")