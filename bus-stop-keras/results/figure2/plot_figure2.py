
import re
from pathlib import Path
import matplotlib.pyplot as plt

#file paths
log_path = Path("logs/figure2_seed0_retry_main.log")
output_path = Path("results/figure2/figure2_reproduction.png")

#read log file
content = log_path.read_text()

#extract epoch measurements
pattern = r"Epoch (\d+), s_conf=([\d.]+), s_class=([\d.]+), tst_acc=([\d.]+), tst_loss=([\d.]+)"
matches = re.findall(pattern, content)

if len(matches) != 30:
    raise ValueError(f"Expected 30 epochs, found {len(matches)}")

epochs = [int(m[0]) for m in matches]
conf = [float(m[1]) for m in matches]
cls = [float(m[2]) for m in matches]
accuracy = [float(m[3]) for m in matches]
loss = [float(m[4]) for m in matches]

#extract stopping epoch
stop_match = re.search(r"BUS-stop's stop_epoch = (\d+)", content)

if not stop_match:
    raise ValueError("Stopping epoch not found")

stop_epoch = int(stop_match.group(1))

#scale values between 0.5 and 1.0
def scale(values):
    minimum = min(values)
    maximum = max(values)

    if maximum == minimum:
        return [0.75] * len(values)

    return [0.5 + 0.5 * (v - minimum) / (maximum - minimum) for v in values]

#plot results
plt.figure(figsize=(9, 5))

plt.plot(epochs, accuracy, "--", color="tab:blue", label="Test accuracy")
plt.plot(epochs, scale(loss), "--", color="tab:orange", label="Test loss")
plt.plot(epochs, cls, "-D", color="tab:blue", markersize=4, label="Class-sim")
plt.plot(epochs, scale(conf), "-D", color="tab:orange", markersize=4, label="Conf-sim")

#mark selected stopping epoch
plt.axvline(stop_epoch, color="red", linestyle=":", label=f"BUS-stop (epoch {stop_epoch})")

#format graph
plt.xlabel("Epoch")
plt.ylabel("Measures")
plt.title("BUS-stop Figure 2 Reproduction (SST-2)")
plt.xlim(1, 30)
plt.ylim(0.5, 1.05)
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

#save graph
plt.savefig(output_path, dpi=300)

print(f"Saved: {output_path}")
print(f"BUS-stop stopping epoch: {stop_epoch}")

plt.show()
