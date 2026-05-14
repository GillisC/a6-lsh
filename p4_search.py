#!/usr/bin/env python3

import subprocess
import re
import csv

fixed_D = 50
fixed_L = 10
fixed_k = 20
D_values = [25, 100]
K_values = [10, 40]
L_values = [5, 20]

results = []

dataset = "glove.840B.300d.txt"

header = [
    "init_time",
    "fit_time",
    "query_time",
    "total_time",
    "priest",
    "fork",
    "horse",
    "beef",
    "daoist",
    "polish",
    "vehicle",
    "crepe",
    "daytime",
    "scotland"]

for D in D_values:
    cmd = ["./assignment6_problem4.py", "-D", str(D), "-k", str(fixed_k), "-L", str(fixed_L), f"data/{dataset}"]
    process = subprocess.run(cmd, capture_output=True, text=True)
    output = process.stdout

    if process.returncode != 0:
        print(f"Error: Subprocess failed with code: {process.returncode}")
        print(process.stderr)
        print(process.stdout)
        exit()
    else:

        for line in output.strip().split('\n')
        match = re.search(r"Took ([\d.]+)", output)

        if match:
            total_time = match.group(1)

            results.append({
                "dataset": dataset,
                "workers": w,
                "total_time": total_time,
            })
        elif not match:
            print("Failed to find 'total time:' in stdout")
            exit()

    print(f"finished run using {w} workers")

with open("results_p3_b_big.csv", "w") as f:
    writer = csv.DictWriter(f, fieldnames=["dataset", "workers", "total_time"])
    writer.writeheader()
    writer.writerows(results)
