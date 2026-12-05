import numpy as np
import pandas as pd
from scipy.optimize import minimize

try:
    from lifelines import WeibullFitter
    HAS_LIFELINES = True
except ImportError:
    HAS_LIFELINES = False


def _fit_weibull_scipy_mle(durations: np.ndarray, events: np.ndarray):
    """Bounded SciPy Maximum Likelihood Estimator for right-censored 2-parameter Weibull."""
    durations = np.clip(np.asarray(durations, dtype=float), 1e-6, None)
    events = np.asarray(events, dtype=float)

    def neg_log_likelihood(params):
        beta = np.exp(params[0])
        eta = np.exp(params[1])
        ratio = durations / eta
        log_h = np.log(beta / eta) + (beta - 1.0) * np.log(ratio)
        cum_h = ratio ** beta
        return -float(np.sum(events * log_h - cum_h))

    init_params = [np.log(2.0), np.log(float(np.mean(durations)))]
    bounds = [(np.log(0.1), np.log(50.0)), (np.log(1.0), np.log(1e6))]
    res = minimize(neg_log_likelihood, init_params, method="L-BFGS-B", bounds=bounds)
    if not res.success:
        res = minimize(neg_log_likelihood, init_params, method="Nelder-Mead")

    beta = float(np.exp(res.x[0]))
    eta = float(np.exp(res.x[1]))
    return beta, eta


def fit_fleet_weibull(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """
    Fits a 2-parameter Weibull distribution using MLE across:
      - Complete failure lifetimes (train_df: event_observed = 1)
      - Right-censored running units (test_df: event_observed = 0)
    """
    failed_cycles = train_df.groupby("unit_id")["cycle"].max().values.astype(float)
    censored_cycles = test_df.groupby("unit_id")["cycle"].max().values.astype(float)

    durations = np.clip(np.concatenate([failed_cycles, censored_cycles]), 1e-6, None)
    events = np.concatenate([np.ones_like(failed_cycles), np.zeros_like(censored_cycles)])

    if HAS_LIFELINES:
        wf = WeibullFitter()
        wf.fit(durations=durations, event_observed=events)
        beta = float(wf.rho_)
        eta = float(wf.lambda_)
        estimator_used = "lifelines.WeibullFitter (MLE)"
    else:
        beta, eta = _fit_weibull_scipy_mle(durations, events)
        estimator_used = "SciPy L-BFGS-B (MLE)"

    b10_life = float(eta * (-np.log(0.90)) ** (1.0 / beta))
    b50_life = float(eta * (-np.log(0.50)) ** (1.0 / beta))

    t_grid = np.linspace(1.0, float(np.max(durations)) * 1.15, 200)
    reliability_t = np.exp(-((t_grid / eta) ** beta))
    hazard_t = (beta / eta) * ((t_grid / eta) ** (beta - 1.0))

    if beta < 0.95:
        regime = "Infant Mortality (Decreasing Hazard Rate)"
        rcm_policy = "Avoid scheduled overhauls; enforce burn-in testing & QA commissioning."
    elif 0.95 <= beta <= 1.05:
        regime = "Random Failures (Constant Hazard Rate)"
        rcm_policy = "Time-based PM ineffective; deploy Condition-Based Maintenance (CBM) via sensors."
    else:
        regime = "Wear-Out Regime (Increasing Hazard Rate)"
        rcm_policy = f"Age-based Preventive Replacement optimal before B10 life ({b10_life:.0f} cycles)."

    curve_df = pd.DataFrame({
        "Cycle": t_grid,
        "Reliability_R_t": reliability_t,
        "Unreliability_F_t": 1.0 - reliability_t,
        "Hazard_Rate_h_t": hazard_t,
    })

    return {
        "beta": beta,
        "eta": eta,
        "b10_life": b10_life,
        "b50_life": b50_life,
        "regime": regime,
        "rcm_policy": rcm_policy,
        "curve_df": curve_df,
        "n_failed": int(len(failed_cycles)),
        "n_censored": int(len(censored_cycles)),
        "estimator_used": estimator_used,
    }
