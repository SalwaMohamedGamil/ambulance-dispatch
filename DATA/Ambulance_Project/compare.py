
import pandas as pd
import itertools
import time
from pathlib import Path
from scipy.optimize import linear_sum_assignment


# Get the project directory automatically
BASE_DIR = Path(__file__).resolve().parent


# Load dataset
def load(path):
    df = pd.read_csv(path)

    df = df.set_index("ambulance_id")

    # Convert hours to minutes
    df = df * 60

    return list(df.index), list(df.columns), df.values


# Greedy Algorithm
def greedy(M):
    n, m = M.shape

    pairs = sorted(
        (M[a][j], a, j)
        for a in range(n)
        for j in range(m)
    )

    used_ambulances = set()
    used_accidents = set()
    total = 0.0

    for t, a, j in pairs:

        if a in used_ambulances or j in used_accidents:
            continue

        used_ambulances.add(a)
        used_accidents.add(j)

        total += t

    return total


# Brute Force Algorithm
def brute_force(M):
    n, m = M.shape

    best = float("inf")

    for p in itertools.permutations(range(m), n):

        total = sum(M[a][p[a]] for a in range(n))

        if total < best:
            best = total

    return best


# Hungarian Algorithm
def hungarian(M):

    rows, cols = linear_sum_assignment(M)

    return M[rows, cols].sum()


# =====================================
# SMALL DATASET: 8x8
# =====================================

amb, acc, M = load(
    BASE_DIR / "DATA" / "scenario_small_8x8.csv"
)

print("\n=== 8 Ambulances x 8 Accidents ===")

t0 = time.perf_counter()
g = greedy(M)
tg = time.perf_counter() - t0

t0 = time.perf_counter()
b = brute_force(M)
tb = time.perf_counter() - t0

t0 = time.perf_counter()
h = hungarian(M)
th = time.perf_counter() - t0

print(f"Greedy      : {g:.2f} minutes | {tg:.4f} seconds")
print(f"Brute Force : {b:.2f} minutes | {tb:.4f} seconds")
print(f"Hungarian   : {h:.2f} minutes | {th:.4f} seconds")


# =====================================
# LARGE DATASET: 26x40
# =====================================

amb2, acc2, M2 = load(
    BASE_DIR / "DATA" / "travel_matrix.csv"
)

print("\n=== 26 Ambulances x 40 Accidents ===")

t0 = time.perf_counter()
g2 = greedy(M2)
tg2 = time.perf_counter() - t0

t0 = time.perf_counter()
h2 = hungarian(M2)
th2 = time.perf_counter() - t0

print(f"Greedy      : {g2:.2f} minutes | {tg2:.4f} seconds")
print(f"Hungarian   : {h2:.2f} minutes | {th2:.4f} seconds")

print("Brute Force : Not practical for 26 ambulances (40P26 assignments)")


# =====================================
# FINAL COMPARISON
# =====================================

print("\n=== Conclusion ===")

greedy_diff_small = ((g / h) - 1) * 100
greedy_diff_large = ((g2 / h2) - 1) * 100

print(f"8x8   : Greedy is {greedy_diff_small:.1f}% above optimal")
print(f"26x40 : Greedy is {greedy_diff_large:.1f}% above optimal")
