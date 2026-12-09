
import os, time, itertools
import pandas as pd
import streamlit as st
import plotly.express as px
from scipy.optimize import linear_sum_assignment

BASE = os.path.dirname(os.path.abspath(__file__))
DATASETS = {
    "8 ambulances x 8 accidents": "DATA/scenario_small_8x8.csv",
    "26 ambulances x 40 accidents": "DATA/travel_matrix.csv",
}

def load(path):
    df = pd.read_csv(os.path.join(BASE, path)).set_index("ambulance_id")
    return df * 60  # hours -> minutes

def greedy(df):
    d, rows = df.copy(), []
    while len(d.index) and len(d.columns):
        a, j = d.stack().idxmin()
        rows.append({"Ambulance": a, "Accident": j, "Time": d.loc[a, j]})
        d = d.drop(index=a, columns=j)
    return pd.DataFrame(rows)

def brute_force(df):
    ambs, accs = list(df.index), list(df.columns)
    best, best_p = float("inf"), None
    for p in itertools.permutations(accs):
        t = sum(df.loc[ambs[i], p[i]] for i in range(len(ambs)))
        if t < best:
            best, best_p = t, p
    return pd.DataFrame([{"Ambulance": ambs[i], "Accident": best_p[i],
                          "Time": df.loc[ambs[i], best_p[i]]}
                         for i in range(len(ambs))])

def hungarian(df):
    r, c = linear_sum_assignment(df.values)
    return pd.DataFrame([{"Ambulance": df.index[i], "Accident": df.columns[j],
                          "Time": df.values[i][j]} for i, j in zip(r, c)])

ALGOS = {"Greedy": greedy, "Brute Force": brute_force, "Hungarian": hungarian}

def run(name, df):
    t0 = time.perf_counter()
    table = ALGOS[name](df)
    return table, table["Time"].sum(), time.perf_counter() - t0

st.set_page_config(page_title="Ambulance Dispatch", page_icon="🚑", layout="wide")
st.markdown("""
<style>
.stApp, [data-testid="stAppViewContainer"] {
    background:
        radial-gradient(circle at 12% 8%, rgba(230,57,70,0.20), transparent 42%),
        radial-gradient(circle at 88% 88%, rgba(69,123,157,0.16), transparent 45%),
        linear-gradient(160deg, #0a0d12 0%, #121820 55%, #1a0d11 100%) !important;
}
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #141a22 0%, #0b0f14 100%) !important;
    border-right: 2px solid #e63946;
}
[data-testid="stSidebar"] label, [data-testid="stSidebar"] p { color: #9fb0c0 !important; }
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] .react-aria-ComboBox [role="group"] {
    background: #1b2330 !important; border: 1px solid #2a3644 !important;
}
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] .react-aria-ComboBox input,
[data-testid="stSidebar"] .react-aria-ComboBox button { color: #e8eef5 !important; background: transparent !important; }
[data-testid="stSidebar"] [data-baseweb="select"] div,
[data-testid="stSidebar"] [data-baseweb="select"] span { color: #e8eef5 !important; }
.stMarkdown, .stMarkdown p, label, [data-testid="stWidgetLabel"] p { color: #e8eef5 !important; }
h1, h2, h3 { color: #ffffff !important; }
h1::after {
    content: ""; display: block; height: 5px; width: 130px; margin-top: 8px;
    border-radius: 3px;
    background: repeating-linear-gradient(45deg, #e63946 0 12px, #ffb703 12px 24px);
}
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.045);
    border-left: 4px solid #e63946;
    border-radius: 10px;
    padding: 14px 18px;
}
[data-testid="stMetricLabel"] p { color: #9fb0c0 !important; }
[data-testid="stMetricValue"] { color: #ff6b6b !important; }
.stButton > button {
    background: #e63946; color: #ffffff; border: none;
    border-radius: 8px; font-weight: 700;
}
.stButton > button:hover { background: #c1121f; color: #ffffff; }
hr { border-color: rgba(230,57,70,0.35) !important; }
</style>
""", unsafe_allow_html=True)
st.title("🚑 Ambulance Dispatch System")
st.caption("Algorithm Analysis & Performance Dashboard")

name = st.sidebar.selectbox("Dataset", list(DATASETS))
df = load(DATASETS[name])
c1, c2, c3 = st.columns(3)
c1.metric("Ambulances", len(df.index))
c2.metric("Accidents", len(df.columns))
c3.metric("Avg Travel Time", f"{df.values.mean():.1f} min")

options = ["Greedy", "Hungarian"]
if df.shape[0] == df.shape[1] and df.shape[0] <= 9:
    options.insert(1, "Brute Force")

algo = st.sidebar.selectbox("Algorithm", options)

if st.sidebar.button("Run Algorithm", type="primary", use_container_width=True):
    table, total, elapsed = run(algo, df)
    st.subheader(f"{algo} Results")
    m1, m2 = st.columns(2)
    m1.metric("Total Travel Time", f"{total:.1f} min")
    m2.metric("Execution Time", f"{elapsed:.4f} s")
    st.dataframe(table.round(2), use_container_width=True, hide_index=True)
    st.download_button("Download results as CSV",
                       table.round(2).to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{algo.lower().replace(' ', '_')}_results.csv",
                       mime="text/csv")

st.markdown("---")
st.subheader("Algorithm Comparison")
if st.button("Compare all algorithms on this dataset"):
    rows, bar = [], st.progress(0.0)
    for i, a in enumerate(options):
        _, total, elapsed = run(a, df)
        rows.append({"Algorithm": a, "Total Time (min)": round(total, 2),
                     "Execution Time (s)": round(elapsed, 6)})
        bar.progress((i + 1) / len(options))
    bar.empty()
    comp = pd.DataFrame(rows)
    gap = (comp["Total Time (min)"] / comp["Total Time (min)"].min() - 1) * 100
    comp["Gap vs Best"] = gap.round(2).astype(str) + "%"
    left, right = st.columns(2)
    left.dataframe(comp, use_container_width=True, hide_index=True)
    fig = px.bar(comp, x="Algorithm", y="Total Time (min)", color="Algorithm",
                 text="Total Time (min)")
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
    fig.update_layout(showlegend=False, yaxis_title="Minutes")
    right.plotly_chart(fig, use_container_width=True)