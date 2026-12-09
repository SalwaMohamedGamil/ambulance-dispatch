
import pandas as pd

# 1. Read the travel time matrix
df = pd.read_csv("DATA/travel_matrix.csv")
# 2. Set ambulance_id as the index
df = df.set_index("ambulance_id")

# الأرقام في الملف بالساعات، بنحولها لدقايق
df = df * 60

# 3. Create an empty list for assignments
assignments = []

# 4. Repeat until all possible assignments are completed
while len(df.index) > 0 and len(df.columns) > 0:

    # Find the minimum travel time
    min_time = df.min().min()

    # Find the ambulance and accident with minimum time
    ambulance_id, accident_id = (
        df.stack().idxmin()
    )

    # Save the assignment
    assignments.append({
        "Ambulance": ambulance_id,
        "Accident": accident_id,
        "Travel Time": min_time
    })

    # Remove the assigned ambulance
    df = df.drop(index=ambulance_id)

    # Remove the assigned accident
    df = df.drop(columns=accident_id)


# 5. Convert results into a DataFrame
results = pd.DataFrame(assignments)

# 6. Calculate total travel time
total_time = results["Travel Time"].sum()

# 7. Print results
print("Greedy Algorithm Results:")
print(results)

print("\nTotal Travel Time:", round(total_time, 2))

print("\nUnassigned Accidents:")
print(list(df.columns))
