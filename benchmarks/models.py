"""The Krusell-Smith economy of Auclert, Bardoczy, Rognlie and Straub (2021,
"Using the Sequence-Space Jacobian to Solve and Estimate Heterogeneous-Agent
Models", Econometrica; SSJ below), calibrated as in their Table B.1.

Households have log utility, save in capital subject to a zero borrowing
limit, and face an AR(1) log income process (persistence 0.966, cross-sectional
standard deviation 0.5) discretized by Rouwenhorst. The asset grid is SSJ's
`agrid`: 500 points (5,000 in the high-dimensional version) up to 200,
equidistant in log(a + 0.25).

SSJ calibrates the discount factor and TFP to hit r = 0.01 and Y = 1; we take
their calibrated values as parameters, so that the steady state should have
K = alpha Y / (r + delta) = 3.142857. With EGM the model is exactly SSJ's; grid
search adds taste shocks over the savings choice, which changes the model.

"""

import jax.numpy as jnp
import numpy as np

import pymamo as pm

SIZES = {"100x7": (100, 7), "200x7": (200, 7), "small": (500, 7), "hd": (5000, 50)}
"""(asset points, income states): SSJ's standard (`small`) and high-dimensional
(`hd`) versions, and coarser grids on which the full linear system still fits on
the GPU, for checking reductions."""

SSJ_BETA = 0.981952788061795
SSJ_Z = 0.8816460975214567
SSJ_K = 0.11 / (0.01 + 0.025)

SSJ_SECONDS = {"small": 0.42, "hd": 52.08}
"""SSJ steady-state times from Table 1 of the paper (i7-10750H laptop CPU)."""


def asset_grid(n, a_max=200.0):
    a = np.geomspace(0.25, a_max + 0.25, n) - 0.25
    a[0] = 0.0
    return pm.IrregSpacedGrid(points=tuple(float(x) for x in a))


# --------------------------------------------------------------------------------------
# Household and aggregate functions
# --------------------------------------------------------------------------------------


def utility(consumption):
    return jnp.log(consumption)


def inverse_marginal_utility(marginal_utility):
    return 1 / marginal_utility


def cash_on_hand(assets, income, r, w, mean_income):
    return (1 + r) * assets + w * jnp.exp(income) / mean_income


def savings_left(cash_on_hand, consumption):
    return cash_on_hand - consumption


def consumption_left(cash_on_hand, savings):
    return cash_on_hand - savings


def next_assets(savings):
    return savings


def positive_consumption(consumption):
    return consumption > 0


def aggregate_savings(next_assets, distribution):
    return jnp.sum(next_assets * distribution)


def interest_rate(K, Z, alpha, delta, Z_level):
    return alpha * Z_level * jnp.exp(Z) * K ** (alpha - 1) - delta


def wage(K, Z, alpha, Z_level):
    return (1 - alpha) * Z_level * jnp.exp(Z) * K**alpha


def next_capital(A):
    return A


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------


def egm_households(size, *, closed_form_inverse=True):
    n_assets, n_income = SIZES[size]
    grid = asset_grid(n_assets)
    functions = {
        "utility": utility,
        "cash_on_hand": cash_on_hand,
        "savings": savings_left,
    }
    if closed_form_inverse:
        functions["inverse_marginal_utility"] = inverse_marginal_utility
    return pm.Agents(
        states={"assets": grid, "income": pm.RouwenhorstAR1Process(n_points=n_income)},
        actions={"consumption": None},
        functions=functions,
        state_transitions={"assets": next_assets},
        aggregates={"A": aggregate_savings},
        liquid=pm.LiquidMargin(
            state="assets",
            action="consumption",
            resources="cash_on_hand",
            post_decision_state="savings",
        ),
        solver=pm.EGM(savings_grid=grid),
    )


def grid_search_households(size):
    """Savings chosen on the asset grid, with taste shocks of scale 0.01."""
    n_assets, n_income = SIZES[size]
    grid = asset_grid(n_assets)
    return pm.Agents(
        states={"assets": grid, "income": pm.RouwenhorstAR1Process(n_points=n_income)},
        actions={"savings": grid},
        functions={
            "utility": utility,
            "cash_on_hand": cash_on_hand,
            "consumption": consumption_left,
        },
        state_transitions={"assets": next_assets},
        constraints={"positive_consumption": positive_consumption},
        aggregates={"A": aggregate_savings},
        taste_shocks=pm.ExtremeValueTasteShocks(scale=0.01),
    )


def model(solver, size, *, closed_form_inverse=True):
    if solver == "egm":
        households = egm_households(size, closed_form_inverse=closed_form_inverse)
    else:
        households = grid_search_households(size)
    return pm.Model(
        agents={"households": households},
        functions={"r": interest_rate, "w": wage},
        laws_of_motion={"K": next_capital, "Z": pm.RouwenhorstAR1Process()},
    )


def params(size, rho=0.966, cross_sectional_sd=0.5):
    _, n_income = SIZES[size]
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
