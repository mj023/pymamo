"""The two-asset solver (`TwoAssetEGM`) against SSJ, and its declaration checks."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import pymamo as pm
from pymamo._kernels import make_kernel
from pymamo._two_asset import TwoAssetKernel
from pymamo.reduction import BlockLayout, Layout


def ssj_grid(top, n_points):
    points = np.geomspace(0.25, top + 0.25, n_points) - 0.25
    points[0] = 0.0
    return pm.IrregSpacedGrid(points=tuple(float(x) for x in points))


def utility(consumption):
    return -1 / consumption


def inverse_marginal_utility(marginal_utility):
    return jax.lax.rsqrt(marginal_utility)


def labor_income(income, income_scale, mean_income):
    return income_scale * jnp.exp(income) / mean_income


def adjustment_cost(next_illiquid, illiquid, ra, chi0, chi1):
    with_return = (1 + ra) * illiquid
    return chi1 / 2 * (next_illiquid - with_return) ** 2 / (with_return + chi0)


def held_illiquid(next_illiquid, distribution):
    return jnp.sum(next_illiquid * distribution)


def held_liquid(next_liquid, distribution):
    return jnp.sum(next_liquid * distribution)


def marginal_utility_of_income(consumption, income, mean_income, distribution):
    return jnp.sum(jnp.exp(income) / mean_income / consumption**2 * distribution)


PORTFOLIO = pm.PortfolioMargin(
    liquid="liquid",
    illiquid="illiquid",
    action="consumption",
    income="labor_income",
    liquid_return="rb",
    illiquid_return="ra",
    adjustment_cost="adjustment_cost",
)


def households(n_liquid=50, n_illiquid=70, n_multiplier=50, **changes):
    fields = {
        "states": {
            "liquid": ssj_grid(50.0, n_liquid),
            "illiquid": ssj_grid(4000.0, n_illiquid),
            "income": pm.RouwenhorstAR1Process(n_points=3),
        },
        "actions": {"consumption": None},
        "functions": {
            "utility": utility,
            "inverse_marginal_utility": inverse_marginal_utility,
            "labor_income": labor_income,
            "adjustment_cost": adjustment_cost,
        },
        "state_transitions": {},
        "aggregates": {
            "A": held_illiquid,
            "B": held_liquid,
            "UCE": marginal_utility_of_income,
        },
        "portfolio": PORTFOLIO,
        "solver": pm.TwoAssetEGM(multiplier_grid=ssj_grid(1.0, n_multiplier)),
    }
    return pm.Agents(**(fields | changes))


def income_params():
    rho, cross_sectional_sd = 0.966, 0.92
    sigma = cross_sectional_sd * np.sqrt(1 - rho**2)
    process = pm.RouwenhorstAR1Process(n_points=3)
    z = np.asarray(
        process.gridpoints(jnp.asarray(rho), jnp.asarray(sigma), jnp.asarray(0.0))
    )
    Pi = np.asarray(process.transition_matrix(jnp.asarray(rho)))
    stationary = np.linalg.matrix_power(Pi, 5000)[0]
    return {
        "mean_income": float(stationary @ np.exp(z)),
        "income": {"rho": rho, "sigma": float(sigma), "mu": 0.0},
    }


def household_aggregates(kernel, params, external):
    grid = kernel.build_grid(params)
    external = {**params, **external}
    V, converged = kernel.solve_backward(
        grid, external, kernel.initial_backward(grid), tol=1e-12
    )
    period = kernel.period(grid, external, V)
    D, distribution_converged = kernel.stationary_distribution(
        grid,
        period,
        jnp.full(grid.shape, 1 / np.prod(grid.shape)),
        tol=1e-14,
        max_iter=1_000_000,
    )
    return kernel.aggregates(period, D, external), converged, distribution_converged


# ======================================================================================
# Agreement with SSJ
# ======================================================================================


def test_household_steady_state_matches_ssj():
    """SSJ's test of their two-asset household (`tests/base/test_two_asset.py`
    of `sequence_jacobian`): at their prices and beta = 0.976, chi1 = 6.5, on
    their grid. SSJ iterate the policies to 1e-8 and the distribution to 1e-10,
    which bounds the agreement."""
    kernel = make_kernel(households())
    assert isinstance(kernel, TwoAssetKernel)
    r, tot_wealth, K, delta, Bg, G, omega = 0.0125, 14.0, 10.0, 0.02, 2.8, 0.2, 0.005
    mc = 1 - r * (tot_wealth - Bg - K)
    alpha = (r + delta) * K / mc
    w = (1 - alpha) * mc
    tax = (r * Bg + G) / w
    params = income_params() | {"chi0": 0.25, "chi1": 6.5}
    external = {
        "discount_factor": 0.976,
        "rb": r - omega,
        "ra": r,
        "income_scale": (1 - tax) * w,
    }
    aggregates, converged, distribution_converged = jax.jit(
        lambda external: household_aggregates(kernel, params, external)
    )(external)
    assert bool(converged)
    assert bool(distribution_converged)
    assert float(aggregates["A"]) == pytest.approx(12.526539492650361, rel=1e-6)
    assert float(aggregates["B"]) == pytest.approx(1.0840860793350566, rel=1e-6)
    assert float(aggregates["UCE"]) == pytest.approx(4.5102870939550055, rel=1e-6)


# ======================================================================================
# Declarations
# ======================================================================================


def test_two_asset_egm_needs_a_portfolio():
    with pytest.raises(ValueError, match=r"portfolio=pm.PortfolioMargin"):
        households(portfolio=None)


def test_two_asset_egm_needs_two_endogenous_states():
    states = {
        "liquid": ssj_grid(50.0, 10),
        "income": pm.RouwenhorstAR1Process(n_points=3),
    }
    with pytest.raises(ValueError, match=r"two endogenous states"):
        households(states=states)


def test_two_asset_egm_rejects_state_transitions():
    with pytest.raises(ValueError, match=r"state_transitions must be empty"):
        households(state_transitions={"liquid": lambda next_liquid: next_liquid})


def test_adjustment_cost_must_take_both_illiquid_positions():
    def cost(next_illiquid, chi1):
        return chi1 * next_illiquid**2

    functions = households().functions | {"adjustment_cost": cost}
    with pytest.raises(ValueError, match=r"must take"):
        households(functions=dict(functions))


def test_income_may_not_depend_on_the_assets():
    def income(liquid, income_scale):
        return income_scale + 0 * liquid

    functions = households().functions | {"labor_income": income}
    with pytest.raises(ValueError, match=r"'labor_income' may depend on"):
        households(functions=dict(functions))


def test_other_solvers_still_need_one_endogenous_state():
    agents = households()
    with pytest.raises(ValueError, match=r"Exactly one endogenous state"):
        dataclasses.replace(agents, solver=pm.GridSearch(), portfolio=None)


# ======================================================================================
# Layout
# ======================================================================================


def test_layout_with_a_separate_backward_shape():
    """Two marginal values per state: the backward part has twice the cells of
    the distribution, which drops its last cell."""
    block = BlockLayout(
        backward_name="marginal_values", shape=(2, 3, 2), backward_shape=(2, 2, 3, 2)
    )
    layout = Layout(aggregates=("r",), blocks={"households": block})
    assert block.size == 12
    assert block.backward_size == 24
    assert layout.n == 1 + 24 + 11
    assert len(layout.var_names) == layout.n
    assert layout.var_names[1] == "households.marginal_values[0,0,0,0]"
    assert layout.var_names[-1] == "households.next_distribution[1,2,0]"
    x = jnp.arange(layout.n, dtype=float)
    aggregates, blocks = layout.split(x)
    backward, distribution = blocks["households"]
    assert aggregates.shape == (1,)
    assert backward.shape == (24,)
    assert distribution.shape == (11,)
    joined = layout.join(aggregates, {"households": (backward, distribution)})
    np.testing.assert_array_equal(joined, x)
