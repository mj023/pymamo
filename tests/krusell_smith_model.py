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
