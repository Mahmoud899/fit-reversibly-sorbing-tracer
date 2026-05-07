"""Streamlit app: fit R1 and R2 for a reversibly sorbing tracer."""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from fitting import fit, model_with_retardation, objective

SAMPLE_PATH = REPO / "data" / "sample_data.csv"
BBL_TO_L = 159.0


def load_dataframe(uploaded):
    name = uploaded.name.lower()
    raw = uploaded.read()
    if name.endswith(".csv"):
        return pd.read_csv(io.BytesIO(raw))
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(io.BytesIO(raw))
    raise ValueError(f"Unsupported file type: {uploaded.name}")


def auto_pick(columns, *needles, default=None):
    cols_lower = {c.lower(): c for c in columns}
    for needle in needles:
        for k, original in cols_lower.items():
            if needle in k:
                return original
    return default if default is not None else columns[0]


def numeric_columns(df):
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def bound_inputs(label, default, step, min_value=None, fmt="%.3g"):
    c1, c2 = st.columns(2)
    lo = c1.number_input(f"{label} min", value=float(default[0]), step=step, format=fmt,
                         min_value=min_value, key=f"{label}_lo")
    hi = c2.number_input(f"{label} max", value=float(default[1]), step=step, format=fmt,
                         min_value=min_value, key=f"{label}_hi")
    return lo, hi


def plot_fit(t_obs, c_obs, weight_mask, t_plot, c_model, c_baseline, nrmse, R1, R2, title):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    kept = weight_mask
    dropped = ~weight_mask
    ax.scatter(t_obs[kept], c_obs[kept], color="0.2", s=22, label="Kept", zorder=3)
    if dropped.any():
        ax.scatter(t_obs[dropped], c_obs[dropped], color="red", s=36,
                   label="Dropped", zorder=4)
    if c_baseline is not None:
        ax.plot(t_plot, c_baseline, color="C1", linewidth=2.0, linestyle="--",
                label="No-retardation baseline (R1=R2=1)")
    if c_model is not None:
        label = f"Model, R1={R1:.3g}, R2={R2:.3g}, NRMSE={nrmse*100:.2f}%"
        ax.plot(t_plot, c_model, color="C0", linewidth=2.2, label=label)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Concentration (mg/L)")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="best", framealpha=0.95)
    fig.tight_layout()
    return fig


st.set_page_config(page_title="Reversibly sorbing tracer fit", layout="wide")
st.title("Reversibly sorbing tracer fit")
st.caption(
    "Fit fracture retardation factors R1 and R2 with the transport parameters "
    "and injection conditions held fixed. Concentrations in mg/L, time in h."
)

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("CSV or Excel file", type=["csv", "xlsx", "xls"])
    use_sample = st.checkbox("Use sample data instead", value=(uploaded is None))

if uploaded is not None and not use_sample:
    df = load_dataframe(uploaded)
    source_label = uploaded.name
elif use_sample:
    df = pd.read_csv(SAMPLE_PATH)
    source_label = "sample_data.csv"
else:
    st.info("Upload a CSV or Excel file, or check 'Use sample data'.")
    st.stop()

num_cols = numeric_columns(df)
if len(num_cols) < 2:
    st.error("Need at least 2 numeric columns (time and concentration).")
    st.stop()

with st.sidebar:
    st.header("Columns")
    t_col = st.selectbox(
        "Time column (h)", num_cols,
        index=num_cols.index(auto_pick(num_cols, "time", "hr", default=num_cols[0])),
    )
    c_col = st.selectbox(
        "Concentration column (mg/L)", num_cols,
        index=num_cols.index(auto_pick(num_cols, "c_corr", "conc", "mgl", default=num_cols[-1])),
    )
    weight_options = ["(none)"] + list(df.columns)
    w_default = "weight" if "weight" in df.columns else "(none)"
    w_col = st.selectbox(
        "Weight column (optional)", weight_options,
        index=weight_options.index(w_default),
        help="0/False drops the row, 1/True keeps it. If absent, all rows are kept.",
    )

    st.header("Injection inputs")
    unit_system = st.radio("Unit system", ["Field (bbl, bbl/min)", "Lab (L, L/min)"],
                           index=0, horizontal=False)
    is_field = unit_system.startswith("Field")
    if is_field:
        V_inj_disp = st.number_input("V_inj (bbl)", value=0.0, step=100.0,
                                     format="%.6g", min_value=0.0)
        q_disp = st.number_input("q (bbl/min)", value=0.0, step=1.0,
                                 format="%.4g", min_value=0.0)
        V_inj_bbl = V_inj_disp
        q_bbl_per_min = q_disp
    else:
        V_inj_disp = st.number_input("V_inj (L)", value=0.0, step=1.0,
                                     format="%.6g", min_value=0.0)
        q_disp = st.number_input("q (L/min)", value=0.0, step=0.05,
                                 format="%.4g", min_value=0.0)
        V_inj_bbl = V_inj_disp / BBL_TO_L
        q_bbl_per_min = q_disp / BBL_TO_L

    bg_conc = st.number_input("Background concentration (mg/L)",
                              value=0.0, step=1.0, format="%.4g", min_value=0.0)
    inj_conc = st.number_input("Injection concentration (mg/L)",
                               value=0.0, step=1.0, format="%.4g", min_value=0.0)

    st.header("Transport parameters (fixed)")
    mrt1 = st.number_input("MRT1 (h)", value=0.0, step=1.0, format="%.6g", min_value=0.0)
    mrt2 = st.number_input("MRT2 (h)", value=0.0, step=1.0, format="%.6g", min_value=0.0)
    pe1 = st.number_input("Pe1", value=0.0, step=0.5, format="%.6g", min_value=0.0)
    pe2 = st.number_input("Pe2", value=0.0, step=0.5, format="%.6g", min_value=0.0)
    f1 = st.number_input("f1", value=0.0, step=0.05, format="%.6g",
                         min_value=0.0, max_value=1.0)
    f2 = st.number_input("f2", value=0.0, step=0.05, format="%.6g",
                         min_value=0.0, max_value=1.0)

    st.header("Retardation factor bounds (R ≥ 1)")
    R1_bounds = bound_inputs("R1", (1.0, 2.0), step=0.1, min_value=1.0)
    R2_bounds = bound_inputs("R2", (1.0, 4.0), step=0.1, min_value=1.0)

    fit_button = st.button("Fit", type="primary", use_container_width=True)

t_all = df[t_col].to_numpy(dtype=float)
c_all = df[c_col].to_numpy(dtype=float)

if w_col == "(none)":
    weight_mask = np.ones(len(df), dtype=bool)
else:
    weight_mask = df[w_col].astype(bool).to_numpy()

t_obs = t_all[weight_mask]
c_obs = c_all[weight_mask]

left, right = st.columns([2, 1])
plot_slot = left.empty()
status_slot = left.empty()
results_slot = right.empty()

with right:
    st.markdown(f"**Source:** `{source_label}`  ·  rows: {len(df)} (fit: {weight_mask.sum()})")

if not fit_button:
    plot_slot.pyplot(plot_fit(
        t_all, c_all, weight_mask, None, None, None, 0.0, np.nan, np.nan, "Loaded data"))
    results_slot.info("Fill in the sidebar (transport params, V/q, background and injection concentrations), then click Fit.")
else:
    errs = []
    for name, val in [("MRT1", mrt1), ("MRT2", mrt2), ("Pe1", pe1), ("Pe2", pe2)]:
        if val <= 0:
            errs.append(f"{name} must be > 0.")
    if V_inj_bbl <= 0 or q_bbl_per_min <= 0:
        errs.append("V_inj and q must be > 0.")
    if R1_bounds[0] >= R1_bounds[1]:
        errs.append("R1 min must be < R1 max.")
    if R2_bounds[0] >= R2_bounds[1]:
        errs.append("R2 min must be < R2 max.")
    if R1_bounds[0] < 1.0 or R2_bounds[0] < 1.0:
        errs.append("Retardation factors must be ≥ 1.")
    if len(t_obs) < 5:
        errs.append("Need at least 5 fit points after weights are applied.")
    if errs:
        for e in errs:
            st.error(e)
        st.stop()

    transport = (mrt1, mrt2, pe1, pe2, f1, f2)
    injection = (bg_conc, inj_conc, V_inj_bbl, q_bbl_per_min)

    t_plot = np.linspace(t_all.min(), t_all.max(), 400)
    c_baseline = model_with_retardation(t_plot, 1.0, 1.0, *transport, *injection)

    progress = status_slot.container()
    progress_bar = progress.progress(0.0, text="Starting…")
    info_line = progress.empty()

    state = {"gen": 0, "best_nrmse": np.inf, "best_x": None,
             "last_redraw": 0.0, "t0": time.time()}
    PLOT_EVERY_SEC = 1.0
    MAXITER = 500

    def cb(xk, convergence):
        state["gen"] += 1
        nrmse = float(objective(xk, t_obs, c_obs, transport, injection))
        if nrmse < state["best_nrmse"]:
            state["best_nrmse"] = nrmse
            state["best_x"] = xk.copy()
        elapsed = time.time() - state["t0"]
        rate = state["gen"] / elapsed if elapsed > 0 else 0.0
        progress_bar.progress(
            min(state["gen"] / MAXITER, 1.0),
            text=f"Generation {state['gen']} — best NRMSE {state['best_nrmse']*100:.3f}% — {rate:.1f} gen/s",
        )
        info_line.caption(f"convergence = {convergence:.3g} · elapsed = {elapsed:.1f}s")
        now = time.time()
        if now - state["last_redraw"] >= PLOT_EVERY_SEC:
            try:
                R1c, R2c = state["best_x"]
                c_curr = model_with_retardation(t_plot, R1c, R2c, *transport, *injection)
                plot_slot.pyplot(plot_fit(
                    t_all, c_all, weight_mask, t_plot, c_curr, c_baseline,
                    state["best_nrmse"], R1c, R2c,
                    f"Live fit — generation {state['gen']}",
                ))
                state["last_redraw"] = now
            except Exception:
                pass
        return False

    result = fit(
        t_obs, c_obs,
        R1_bounds=R1_bounds, R2_bounds=R2_bounds,
        transport=transport, injection=injection,
        callback=cb,
    )

    R1, R2 = result.x
    c_model = model_with_retardation(t_plot, R1, R2, *transport, *injection)

    progress_bar.progress(1.0, text=f"Done — {state['gen']} generations")
    info_line.caption(f"Total time {time.time() - state['t0']:.1f}s · {result.message}")

    plot_slot.pyplot(plot_fit(
        t_all, c_all, weight_mask, t_plot, c_model, c_baseline,
        result.fun, R1, R2, "Reversibly sorbing tracer fit",
    ))

    table = pd.DataFrame({
        "Parameter": ["R1", "R2"],
        "Value":     [R1, R2],
    })
    with results_slot.container():
        st.subheader("Fit results")
        st.metric("NRMSE", f"{result.fun*100:.3f}%")
        st.dataframe(table.style.format({"Value": "{:.5g}"}), hide_index=True,
                     use_container_width=True)
