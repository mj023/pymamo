"""Krusell-Smith (1998) economy without aggregate risk in the household problem:
households save in capital, face uninsurable AR(1) income risk and a borrowing
limit at zero; aggregate TFP follows an AR(1) process.

Savings are chosen on the asset grid, subject to extreme-value taste shocks.
"""

import jax.numpy as jnp
import numpy as np

import pymamo as pm


def utility(consumption, risk_aversion):
    return consumption ** (1 - risk_aversion) / (1 - risk_aversion)


def consumption(assets, income, savings, r, w):
    return (1 + r) * assets + w * jnp.exp(income) - savings


def next_assets(savings):
    return savings


def positive_consumption(consumption):
    return consumption > 0


def aggregate_savings(next_assets, distribution):
    return jnp.sum(next_assets * distribution)


def interest_rate(K, Z, alpha, delta, labor):
    return alpha * jnp.exp(Z) * (K / labor) ** (alpha - 1) - delta


def wage(K, Z, alpha, labor):
    return (1 - alpha) * jnp.exp(Z) * (K / labor) ** alpha


def next_K(A):
    return A


def build_households(n_assets=40, n_income=3, a_max=40.0, aggregate="A"):
    asset_grid = pm.IrregSpacedGrid(
        points=tuple(float(a) for a in a_max * np.linspace(0, 1, n_assets) ** 2)
    )
    return pm.Agents(
        states={
            "assets": asset_grid,
            "income": pm.RouwenhorstAR1Process(n_points=n_income),
        },
        actions={"savings": asset_grid},
        functions={"utility": utility, "consumption": consumption},
        state_transitions={"assets": next_assets},
        constraints={"positive_consumption": positive_consumption},
        aggregates={aggregate: aggregate_savings},
        taste_shocks=pm.ExtremeValueTasteShocks(),
    )


def build_model(**kwargs):
    return pm.Model(
        agents={"households": build_households(**kwargs)},
        functions={"r": interest_rate, "w": wage},
        laws_of_motion={"K": next_K, "Z": pm.RouwenhorstAR1Process()},
    )


def default_params(n_income=3, rho=0.9, sigma=0.2):
    process = pm.RouwenhorstAR1Process(n_points=n_income)
    z = np.asarray(
        process.gridpoints(jnp.asarray(rho), jnp.asarray(sigma), jnp.asarray(0.0))
    )
    Pi = np.asarray(process.transition_matrix(jnp.asarray(rho)))
    stationary = np.linalg.matrix_power(Pi, 1000)[0]
    return {
        "alpha": 0.36,
        "delta": 0.08,
        "labor": float(stationary @ np.exp(z)),
        "Z": {"rho": 0.8, "sigma": 0.01, "mu": 0.0},
        "households": {
            "discount_factor": 0.95,
            "risk_aversion": 2.0,
            "income": {"rho": rho, "sigma": sigma, "mu": 0.0},
            "taste_shocks": {"scale": 0.02},
        },
    }


# ======================================================================================
# The calibration of Auclert et al. (2021, Table B.1), solved by EGM
# ======================================================================================

SSJ_BETA = 0.981952788061795
"""Discount factor that SSJ's steady state calibrates to r = 0.01, Y = 1."""

SSJ_Z = 0.8816460975214567
"""TFP level of SSJ's calibrated steady state."""

SSJ_K = 0.11 / (0.01 + 0.025)
"""Capital in SSJ's steady state: alpha Y / (r + delta) with Y = 1."""


def ssj_asset_grid(a_max=200.0, n=500):
    """`sequence_jacobian.grids.agrid`: equidistant in log(a + 0.25)."""
    a = np.geomspace(0.25, a_max + 0.25, n) - 0.25
    a[0] = 0.0
    return pm.IrregSpacedGrid(points=tuple(float(x) for x in a))


def log_utility(consumption):
    return jnp.log(consumption)


def cash_on_hand(assets, income, r, w, mean_income):
    return (1 + r) * assets + w * jnp.exp(income) / mean_income


def savings_left(cash_on_hand, consumption):
    return cash_on_hand - consumption


def ssj_interest_rate(K, Z, alpha, delta, Z_level):
    return alpha * Z_level * jnp.exp(Z) * K ** (alpha - 1) - delta


def ssj_wage(K, Z, alpha, Z_level):
    return (1 - alpha) * Z_level * jnp.exp(Z) * K**alpha


def build_egm_households(n_assets=500, n_income=7, functions=None):
    grid = ssj_asset_grid(n=n_assets)
    return pm.Agents(
        states={
            "assets": grid,
            "income": pm.RouwenhorstAR1Process(n_points=n_income),
        },
        actions={"consumption": None},
        functions={
            "utility": log_utility,
            "cash_on_hand": cash_on_hand,
            "savings": savings_left,
        }
        | (functions or {}),
        state_transitions={"assets": lambda savings: savings},
        aggregates={
            "A": lambda next_assets, distribution: jnp.sum(next_assets * distribution)
        },
        liquid=pm.LiquidMargin(
            state="assets",
            action="consumption",
            resources="cash_on_hand",
            post_decision_state="savings",
        ),
        solver=pm.EGM(savings_grid=grid),
    )


def build_egm_model(**kwargs):
    return pm.Model(
        agents={"households": build_egm_households(**kwargs)},
        functions={"r": ssj_interest_rate, "w": ssj_wage},
        laws_of_motion={"K": next_K, "Z": pm.RouwenhorstAR1Process()},
    )


def ssj_params(n_income=7, rho=0.966, cross_sectional_sd=0.5):
    process = pm.RouwenhorstAR1Process(n_points=n_income)
    sigma = cross_sectional_sd * np.sqrt(1 - rho**2)
    z = np.asarray(
        process.gridpoints(jnp.asarray(rho), jnp.asarray(sigma), jnp.asarray(0.0))
    )
    Pi = np.asarray(process.transition_matrix(jnp.asarray(rho)))
    stationary = np.linalg.matrix_power(Pi, 5000)[0]
    return {
        "alpha": 0.11,
        "delta": 0.025,
        "Z_level": SSJ_Z,
        "Z": {"rho": 0.8, "sigma": 0.01, "mu": 0.0},
        "households": {
            "discount_factor": SSJ_BETA,
            "mean_income": float(stationary @ np.exp(z)),
            "income": {"rho": rho, "sigma": float(sigma), "mu": 0.0},
        },
    }
