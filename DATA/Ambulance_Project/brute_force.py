
import pandas as pd
import itertools
import time

# 1. Read the small dataset
df = pd.read_csv("DATA/scenario_small_8x8.csv")

# 2. Set ambulance_id as index
df = df.set_index("ambulance_id")

# الأرقام في الملف بالساعات، بنحولها لدقايق
df = df * 60

# 3. Get ambulance and accident IDs
ambulances = list(df.index)
accidents = list(df.columns)

# 4. Start measuring execution time
start_time = time.perf_counter()

# 5. Store the best solution
best_total_time = float("inf")
best_assignment = None

# 6. Generate all possible assignments
for permutation in itertools.permutations(accidents):

    total_time = 0

    for i in range(len(ambulances)):
        total_time += df.loc[ambulances[i], permutation[i]]

    if total_time < best_total_time:
        best_total_time = total_time
        best_assignment = permutation

# 7. Calculate execution time
execution_time = time.perf_counter() - start_time

# 8. Display the best assignments
print("Brute Force Results:")

for amb, acc in zip(ambulances, best_assignment):
    print(f"{amb} -> {acc}  Time: {df.loc[amb, acc]:.1f}")

print("\nBest Total Travel Time:", round(best_total_time, 2))
print("Execution Time:", round(execution_time, 6), "seconds")