import glob
import re
import pandas as pd

#store the results from each experimental run
results = []

#iterate through all Experiment 3 log files
for file in glob.glob("results/experiment3/exp3_*_main.log"):
    with open(file, "r") as f:
        content = f.read()

    #extract the seed and temperature from the filename
    seed = re.search(r"seed(\d+)", file)
    temperature = re.search(r"temp(\d+\.\d+)", file)

    #extract the final accuracy, loss, and selected stopping epoch
    accuracy = re.findall(r"Final tst_acc\s*:\s*([\d.]+)", content)
    loss = re.findall(r"tst_loss\s*:\s*([\d.]+)", content)
    epoch = re.findall(r"BUS-stop's stop_epoch\s*=\s*(\d+)", content)

    #store the results if all required values were found
    if seed and temperature and accuracy and loss and epoch:
        results.append({"seed": int(seed.group(1)), "temperature": float(temperature.group(1)), "accuracy": float(accuracy[-1]) * 100, "loss": float(loss[-1]), "stop_epoch": int(epoch[-1])})
    else:
        print("Could not parse:", file)

#convert the results into a DataFrame and sort by temperature and seed
df = pd.DataFrame(results)
df = df.sort_values(["temperature", "seed"])


#group results by temperature and calculate summary statistics
summary = df.groupby("temperature").agg(runs=("accuracy", "count"), mean_accuracy=("accuracy", "mean"), std_accuracy=("accuracy", "std"), mean_loss=("loss", "mean"), mean_stop_epoch=("stop_epoch", "mean"))

#display the total number of runs and summary statistics
print("Total runs:", len(df))
print(summary.round(4).to_string())

#save the individual results and summary statistics to CSV files
df.to_csv("experiment3_results.csv", index=False)
summary.to_csv("experiment3_summary.csv")