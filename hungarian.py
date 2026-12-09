
import pandas as pd
from scipy.optimize import linear_sum_assignment

# 1. Read the travel time matrix
df = pd.read_csv("DATA/travel_matrix.csv")
# 2. Set ambulance_id as the index
df = df.set_index("ambulance_id")

# الأرقام في الملف بالساعات، بنحولها لدقايق
df = df * 60

# 3. Get ambulance and accident IDs
ambulances = list(df.index)
accidents = list(df.columns)
cost = df.values

# 4. Find the optimal assignment
rows, cols = linear_sum_assignment(cost)

# 5. Print results
total = 0.0
print("Hungarian Results:")
for r, c in zip(rows, cols):
    t = cost[r, c]
    total += t
    print(ambulances[r], "->", accidents[c], "Time:", round(t, 2))

print("\nTotal Travel Time:", round(total, 2))
print("Assigned:", len(rows), "of", len(ambulances), "ambulances")
