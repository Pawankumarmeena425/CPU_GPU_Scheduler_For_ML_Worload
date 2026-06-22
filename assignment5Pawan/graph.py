import pandas as pd
import matplotlib.pyplot as plt

# Load CSV files
sync_df = pd.read_csv("results_sync.csv")
persist_df = pd.read_csv("results_persist.csv")
snapshot_df = pd.read_csv("results_snapshot.csv")

# -------------------------------
# 1. Accuracy vs Epoch
# -------------------------------
plt.figure(figsize=(10, 6))

plt.plot(sync_df["epoch"], sync_df["accuracy"], label="Synchronous")
plt.plot(persist_df["epoch"], persist_df["accuracy"], label="Persist Pipeline")
plt.plot(snapshot_df["epoch"], snapshot_df["accuracy"], label="Snapshot + Persist")

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy vs Epoch")
plt.legend()

plt.savefig("accuracy_from_csv.png")
plt.show()


# -------------------------------
# 2. Epoch Time vs Epoch
# -------------------------------
plt.figure(figsize=(10, 6))

plt.plot(sync_df["epoch"], sync_df["epoch_time"], label="Synchronous")
plt.plot(persist_df["epoch"], persist_df["epoch_time"], label="Persist Pipeline")
plt.plot(snapshot_df["epoch"], snapshot_df["epoch_time"], label="Snapshot + Persist")

plt.xlabel("Epoch")
plt.ylabel("Epoch Time (seconds)")
plt.title("Epoch Time Comparison")
plt.legend()

plt.savefig("epoch_time_from_csv.png")
plt.show()


# -------------------------------
# 3. Save Time vs Epoch
# -------------------------------
plt.figure(figsize=(10, 6))

plt.plot(sync_df["epoch"], sync_df["save_time"], label="Synchronous")
plt.plot(persist_df["epoch"], persist_df["save_time"], label="Persist Pipeline")
plt.plot(snapshot_df["epoch"], snapshot_df["save_time"], label="Snapshot + Persist")

plt.xlabel("Epoch")
plt.ylabel("Save Time (seconds)")
plt.title("Checkpoint Save Time Comparison")
plt.legend()

plt.savefig("save_time_from_csv.png")
plt.show()


# -------------------------------
# 4. Total Training Time (Bar Plot)
# -------------------------------
sync_total = sync_df["epoch_time"].sum()
persist_total = persist_df["epoch_time"].sum()
snapshot_total = snapshot_df["epoch_time"].sum()

plt.figure(figsize=(8, 5))

methods = ["Synchronous", "Persist", "Snapshot"]
times = [sync_total, persist_total, snapshot_total]

plt.bar(methods, times)

plt.ylabel("Total Training Time (seconds)")
plt.title("Overall Training Time Comparison")

plt.savefig("total_time_from_csv.png")
plt.show()