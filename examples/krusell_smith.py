"""The Krusell-Smith economy of Auclert, Bardoczy, Rognlie and Straub (2021,
Econometrica), calibrated as in their Table B.1 and solved by EGM.

Households have log utility, save in capital subject to a zero borrowing
limit, and face AR(1) log income (persistence 0.966, cross-sectional standard
deviation 0.5); aggregate TFP follows an AR(1) process. The asset grid has 500
points up to 200, equidistant in log(a + 0.25); income has 7 states.
"""

import jax.numpy as jnp
import numpy as np

import pymamo

N_ASSETS, N_INCOME = 500, 7

DISCOUNT_FACTOR = 0.981952788061795
"""Calibrated by SSJ to an interest rate of 1%."""

TFP_LEVEL = 0.8816460975214567
"""Calibrated by SSJ to output of 1."""


def utility(consumption):
    return jnp.log(consumption)


def inverse_marginal_utility(marginal_utility):
    return 1 / marginal_utility


def cash_on_hand(assets, income, r, w, mean_income):
    return (1 + r) * assets + w * jnp.exp(income) / mean_income


def savings(cash_on_hand, consumption):
    return cash_on_hand - consumption


def next_assets(savings):
    return savings


def aggregate_savings(next_assets, distribution):
    return jnp.sum(next_assets * distribution)


def interest_rate(K, Z, alpha, delta, Z_level):
    return alpha * Z_level * jnp.exp(Z) * K ** (alpha - 1) - delta


def wage(K, Z, alpha, Z_level):
    return (1 - alpha) * Z_level * jnp.exp(Z) * K**alpha


def next_capital(A):
    return A


def model() -> pymamo.Model:
    a = np.geomspace(0.25, 200.25, N_ASSETS) - 0.25
    a[0] = 0.0
    grid = pymamo.IrregSpacedGrid(points=tuple(float(x) for x in a))
    households = pymamo.Agents(
        states={
            "assets": grid,
            "income": pymamo.RouwenhorstAR1Process(n_points=N_INCOME),
        },
        actions={"consumption": None},
        functions={
            "utility": utility,
            "inverse_marginal_utility": inverse_marginal_utility,
            "cash_on_hand": cash_on_hand,
            "savings": savings,
        },
        state_transitions={"assets": next_assets},
        aggregates={"A": aggregate_savings},
        liquid=pymamo.LiquidMargin(
            state="assets",
            action="consumption",
            resources="cash_on_hand",
            post_decision_state="savings",
        ),
        solver=pymamo.EGM(savings_grid=grid),
    )
    return pymamo.Model(
        agents={"households": households},
        functions={"r": interest_rate, "w": wage},
        laws_of_motion={"K": next_capital, "Z": pymamo.RouwenhorstAR1Process()},
    )


def params(tfp_persistence: float = 0.8, tfp_sd: float = 0.01) -> dict:
    rho, cross_sectional_sd = 0.966, 0.5
    sigma = cross_sectional_sd * np.sqrt(1 - rho**2)
    process = pymamo.RouwenhorstAR1Process(n_points=N_INCOME)
    z = np.asarray(
        process.gridpoints(jnp.asarray(rho), jnp.asarray(sigma), jnp.asarray(0.0))
    )
    Pi = np.asarray(process.transition_matrix(jnp.asarray(rho)))
    stationary = np.linalg.matrix_power(Pi, 5000)[0]
    return {
        "alpha": 0.11,
        "delta": 0.025,
        "Z_level": TFP_LEVEL,
        "Z": {"rho": tfp_persistence, "sigma": tfp_sd, "mu": 0.0},
        "households": {
            "discount_factor": DISCOUNT_FACTOR,
            "mean_income": float(stationary @ np.exp(z)),
            "income": {"rho": rho, "sigma": float(sigma), "mu": 0.0},
        },
    }
