# Reversibly sorbing tracer fit

Self-contained Streamlit app that fits the two fracture retardation factors
`R1, R2` for a reversibly sorbing tracer, with all transport parameters and
injection inputs supplied by the user. Built from the Li section of
`notebooks/model_2025_all_weights.ipynb`.

Model per component:
`simulateDualPorosity(MRT_i, Pe_i, R_i, t, bg, inj, dur, …, recRatio=0)`,
combined as `c(t) = f1·c1(t) + f2·c2(t)`.

## What you supply in the UI

- **Data file**: CSV or Excel. Columns:
  - Time column (h) — pick from dropdown
  - Concentration column (mg/L) — pick from dropdown
  - Optional weight column — `0`/`False` drops a row, `1`/`True` keeps it.
- **Unit system** for V and q:
  - Field: `V_inj` (bbl), `q` (bbl/min)
  - Lab: `V_inj` (L), `q` (L/min)
- **Background concentration** (mg/L)
- **Injection concentration** (mg/L)
- **Transport parameters** (held fixed, you must enter them):
  `MRT1, MRT2, Pe1, Pe2, f1, f2`
- **Retardation factor bounds**: `R1` and `R2`. Both are constrained to
  `R ≥ 1` (sorption only).

Click **Fit**. The plot shows your data, the fitted model, and a
no-retardation baseline (`R1 = R2 = 1`).

## Fixed (matches the source notebook)

- Optimizer: SciPy `differential_evolution`, `maxiter=500`, `popsize=15`,
  `seed=1234`, `workers=1`.
- Time in hours, concentration in mg/L.

## Layout

```
fit_reversibly_sorbing_tracer/
├── app.py
├── fitting.py
├── reactive_transport/        (numpy-only modules)
├── data/sample_data.csv       (Li sample data)
├── requirements.txt
└── README.md
```

## Run locally

```bash
cd projects/fit_reversibly_sorbing_tracer
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

Push to a fresh GitHub repo, then create a new app at
<https://share.streamlit.io> with **Main file path** = `app.py`.
