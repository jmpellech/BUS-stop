import csv
import re
from pathlib import Path
from datetime import datetime
import numpy as np

logs = Path("logs")
results = Path("results/experiment2")

fractions = [1.0, 0.75, 0.50, 0.25, 0.10]
records = []

for fraction in fractions:
    for seed in range(10):

        if seed == 0:
            fraction_name = {
                1.0: "100",
                0.75: "75",
                0.50: "50",
                0.25: "25",
                0.10: "10"
            }[fraction]

            suffix = "_run1" if fraction in [1.0, 0.10] else ""

            filename = (
                f"exp2_{fraction_name}_seed0_seeded"
                f"{suffix}_main.log"
            )
        else:
            filename = f"exp2_seed{seed}_fraction{fraction:.2f}_main.log" if fraction != 1.0 else f"exp2_seed{seed}_fraction1.0_main.log"

        path = logs / filename

        if not path.exists():
            raise FileNotFoundError(f"Missing experiment: {path}")

        content = path.read_text()

        acc_match = re.search(
            r"Final tst_acc\s*:\s*([\d.]+)", content
        )
        epoch_match = re.search(
            r"BUS-stop's stop_epoch\s*=\s*(\d+)", content
        )

        if not acc_match or not epoch_match:
            raise ValueError(f"Missing metrics in {path}")

        accuracy = float(acc_match.group(1)) * 100
        stop_epoch = int(epoch_match.group(1))

        timestamps = re.findall(
            r"^(\d{2}:\d{2}:\d{2}):BUS-stop:",
            content,
            flags=re.MULTILINE
        )

        start = datetime.strptime(timestamps[0], "%H:%M:%S")
        end = datetime.strptime(timestamps[-1], "%H:%M:%S")

        runtime = (end - start).total_seconds()

        if runtime < 0:
            runtime += 24 * 3600

        records.append({
            "fraction": fraction,
            "seed": seed,
            "accuracy": accuracy,
            "stop_epoch": stop_epoch,
            "runtime": runtime
        })

# Save individual results
with open(results / "all_runs.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

# Calculate summary
summary = []

print("\nEXPERIMENT 2 RESULTS (10 SEEDS)")
print("-" * 85)
print(f"{'Fraction':<12}{'Mean Acc':<15}{'Std Dev':<15}"
      f"{'Mean Epoch':<15}{'Mean Time':<15}")

for fraction in fractions:
    runs = [r for r in records if r["fraction"] == fraction]

    accuracies = [r["accuracy"] for r in runs]
    epochs = [r["stop_epoch"] for r in runs]
    runtimes = [r["runtime"] for r in runs]

    row = {
        "Unlabeled_Fraction": fraction,
        "Mean_Accuracy_Percent": round(np.mean(accuracies), 2),
        "Accuracy_SD_Percent": round(np.std(accuracies, ddof=1), 2),
        "Mean_Stopping_Epoch": round(np.mean(epochs), 2),
        "Mean_Runtime_Seconds": round(np.mean(runtimes), 1)
    }

    summary.append(row)

    print(
        f"{fraction:<12}"
        f"{row['Mean_Accuracy_Percent']:<15}"
        f"{row['Accuracy_SD_Percent']:<15}"
        f"{row['Mean_Stopping_Epoch']:<15}"
        f"{row['Mean_Runtime_Seconds']:<15}"
    )

with open(results / "summary.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

print("-" * 85)
print("\nSaved:")
print("  results/experiment2/all_runs.csv")
print("  results/experiment2/summary.csv")
