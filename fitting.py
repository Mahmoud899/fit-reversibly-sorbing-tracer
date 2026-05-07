"""Reversibly sorbing tracer fit: fit only fracture retardation factors R1, R2.

Transport parameters (MRT1, MRT2, Pe1, Pe2, f1, f2), injection geometry
(V_inj, q), and the background and injection concentrations are all supplied
by the caller; only R1 and R2 are fitted.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import differential_evolution

from reactive_transport.metrics_options import calc_whole_curve_nrmse
from reactive_transport.simulation_options_2 import simulateDualPorosity

SEED = 1234


def build_inj_input(bckgrnd_conc, inj_conc, V_inj_bbl, q_bbl_per_min):
    t_inj_hr = V_inj_bbl / q_bbl_per_min / 60.0
    inj_concs = np.array([inj_conc, bckgrnd_conc], dtype=float)
    inj_durs = np.cumsum(np.array([t_inj_hr], dtype=float))
    return inj_concs, inj_durs


def model_with_retardation(
    t, R1, R2,
    mrt1, mrt2, pe1, pe2, f1, f2,
    bckgrnd_conc, inj_conc, V_inj_bbl, q_bbl_per_min,
):
    inj_concs, inj_durs = build_inj_input(bckgrnd_conc, inj_conc, V_inj_bbl, q_bbl_per_min)
    c1 = simulateDualPorosity(
        mrt1, pe1, R1, t, bckgrnd_conc, inj_concs, inj_durs,
        0.0, 1.0, recRatio=0.0, wsCoef=0.0, delay_time=0,
    )
    c2 = simulateDualPorosity(
        mrt2, pe2, R2, t, bckgrnd_conc, inj_concs, inj_durs,
        0.0, 1.0, recRatio=0.0, wsCoef=0.0, delay_time=0,
    )
    return f1 * c1 + f2 * c2


def objective(x, t_obs, c_obs, transport, injection):
    R1, R2 = x
    y_hat = model_with_retardation(t_obs, R1, R2, *transport, *injection)
    return calc_whole_curve_nrmse(y_hat, c_obs, t_obs)


def fit(t_obs, c_obs, R1_bounds, R2_bounds,
        transport, injection, callback=None):
    """Fit R1 and R2.

    transport: (mrt1, mrt2, pe1, pe2, f1, f2)
    injection: (bckgrnd_conc, inj_conc, V_inj_bbl, q_bbl_per_min)
    """
    bounds = [R1_bounds, R2_bounds]
    return differential_evolution(
        func=objective,
        bounds=bounds,
        args=(t_obs, c_obs, transport, injection),
        strategy="best1bin",
        maxiter=500,
        popsize=15,
        tol=0.01,
        atol=0.0,
        mutation=(0.3, 0.8),
        recombination=0.6,
        init="latinhypercube",
        rng=np.random.RandomState(SEED),
        disp=False,
        polish=False,
        updating="deferred",
        workers=1,
        vectorized=False,
        callback=callback,
    )
