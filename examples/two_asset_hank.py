"""The two-asset HANK economy of Auclert, Bardoczy, Rognlie and Straub (2021,
Econometrica; SSJ below), solved by their two-asset endogenous grid method.

Households hold liquid bonds (return r_b = r - omega) and illiquid assets
(return r_a) with a convex cost of adjusting the illiquid position, and face
AR(1) log income. Firms have sticky prices and capital adjustment costs,
unions sticky wages; the central bank follows a Taylor rule, and the
government finances spending with debt and labor taxes. Shocks: TFP, the
Taylor rule's intercept rstar, and government spending.

The calibration is SSJ's (`sequence_jacobian/examples/two_asset.py`), on their
grid: 50 liquid points up to 50, 70 illiquid points up to 4000, 3 income
states, 50 multipliers up to 1. The discount factor and the adjustment cost's
scale are calibrated as SSJ do, to r = 0.0125 and liquid wealth B = 1.04, and
the labor disutility to N = 1; markup, capital share and TFP come from SSJ's
analytical calibration.

Timing: `K` is capital at the beginning of the period (SSJ's K(-1)) and
`capital` the capital chosen in it; `w_lag`, `p_lag` and `i_lag` are last
period's wage, equity price and nominal rate.
"""

import jax
import jax.numpy as jnp
import numpy as np

import pymamo

N_INCOME, N_LIQUID, N_ILLIQUID, N_MULTIPLIER = 3, 50, 70, 50

DISCOUNT_FACTOR = 0.9762739039313334
ADJUSTMENT_SCALE = 6.416418442564316
"""chi1. Both calibrated as SSJ do (r = 0.0125, B = 1.04) on this grid."""

LABOR_DISUTILITY = 1.7134761505207932
"""vphi: the wage Phillips curve holds at N = 1."""

MARKUP = 1.015228426395939
CAPITAL_SHARE = 0.3299492385786802
TFP_LEVEL = 0.4677898145312322
"""SSJ's analytical calibration to r = 0.0125, K = 10, Y = 1 and total wealth 14."""

STEADY_STATE = {
    "r": 0.0125,
    "w": 0.66,
    "Y": 1.0,
    "pi": 0.0,
    "p": 11.2,
    "capital": 10.0,
    "Q": 1.0,
    "K": 10.0,
    "w_lag": 0.66,
    "p_lag": 11.2,
    "i_lag": 0.0125,
}
"""The steady state, as the starting point of the solver."""


def ssj_grid(top, n_points):
    """SSJ's `agrid`: equidistant in log(x + 0.25), from 0."""
    points = np.geomspace(0.25, top + 0.25, n_points) - 0.25
    points[0] = 0.0
    return pymamo.IrregSpacedGrid(points=tuple(float(x) for x in points))


# --------------------------------------------------------------------------------------
# Households
# --------------------------------------------------------------------------------------


def utility(consumption):
    """CRRA with SSJ's elasticity of intertemporal substitution, 1/2."""
    return -1 / consumption


def inverse_marginal_utility(marginal_utility):
    return jax.lax.rsqrt(marginal_utility)


def labor_income(income, tax, w, N, mean_income):
    return (1 - tax) * w * N * jnp.exp(income) / mean_income


def adjustment_cost(next_illiquid, illiquid, ra, chi0, chi1):
    """SSJ's Psi with chi2 = 2."""
    with_return = (1 + ra) * illiquid
    return chi1 / 2 * (next_illiquid - with_return) ** 2 / (with_return + chi0)


def weighted_marginal_utility(consumption, income, mean_income):
    """Income times marginal utility, for the wage Phillips curve."""
    return jnp.exp(income) / mean_income / consumption**2


def illiquid_wealth_held(next_illiquid, distribution):
    return jnp.sum(next_illiquid * distribution)


def liquid_wealth_held(next_liquid, distribution):
    return jnp.sum(next_liquid * distribution)


def aggregate_consumption(consumption, distribution):
    return jnp.sum(consumption * distribution)


def aggregate_marginal_utility(weighted_marginal_utility, distribution):
    return jnp.sum(weighted_marginal_utility * distribution)


def aggregate_adjustment_cost(adjustment_cost, distribution):
    return jnp.sum(adjustment_cost * distribution)


def households() -> pymamo.Agents:
    return pymamo.Agents(
        states={
            "liquid": ssj_grid(50.0, N_LIQUID),
            "illiquid": ssj_grid(4000.0, N_ILLIQUID),
            "income": pymamo.RouwenhorstAR1Process(n_points=N_INCOME),
        },
        actions={"consumption": None},
        functions={
            "utility": utility,
            "inverse_marginal_utility": inverse_marginal_utility,
            "labor_income": labor_income,
            "adjustment_cost": adjustment_cost,
            "weighted_marginal_utility": weighted_marginal_utility,
        },
        state_transitions={},
        aggregates={
            "A": illiquid_wealth_held,
            "B": liquid_wealth_held,
            "C": aggregate_consumption,
            "UCE": aggregate_marginal_utility,
            "CHI": aggregate_adjustment_cost,
        },
        portfolio=pymamo.PortfolioMargin(
            liquid="liquid",
            illiquid="illiquid",
            action="consumption",
            income="labor_income",
            liquid_return="rb",
            illiquid_return="ra",
            adjustment_cost="adjustment_cost",
        ),
        solver=pymamo.TwoAssetEGM(multiplier_grid=ssj_grid(1.0, N_MULTIPLIER)),
    )


# --------------------------------------------------------------------------------------
# Firms, unions, policy and markets
# --------------------------------------------------------------------------------------


def labor(Y, Z, K, alpha, Z_level):
    return (Y / (Z_level * jnp.exp(Z)) / K**alpha) ** (1 / (1 - alpha))


def marginal_cost(w, N, Y, alpha):
    return w * N / (1 - alpha) / Y


def price_adjustment_cost(pi, Y, mup, kappap):
    return mup / (mup - 1) / 2 / kappap * jnp.log(1 + pi) ** 2 * Y


def investment(capital, K, delta, epsI):
    return capital - (1 - delta) * K + K * (capital / K - 1) ** 2 / (2 * delta * epsI)


def dividends(Y, w, N, investment, psip):
    return Y - w * N - investment - psip


def nominal_rate(rstar, pi, phi):
    return rstar + phi * pi


def tax_rate(r, Bg, G, w, N):
    return (r * Bg + G) / (w * N)


def liquid_return(r, omega):
    return r - omega


def illiquid_return(div, p, p_lag, r, illiquid_wealth):
    """The illiquid fund holds equity and the government bonds households do
    not hold directly, equity in its steady-state share p / illiquid_wealth."""
    return (div + p) / illiquid_wealth + (1 - p_lag / illiquid_wealth) * (1 + r) - 1


def wage_inflation(pi, w, w_lag):
    return (1 + pi) * w / w_lag - 1


def asset_market(p, Bg, A, B):
    return p + Bg - A - B


def fisher(i_lag, r, pi):
    return 1 + i_lag - (1 + r) * (1 + pi)


def wage_phillips_curve(
    kappaw, vphi, N, frisch, tax, w, UCE, muw, discount_factor, piw, next_piw
):
    return (
        kappaw * (vphi * N ** (1 + 1 / frisch) - (1 - tax) * w * N * UCE / muw)
        + discount_factor * jnp.log(1 + next_piw)
        - jnp.log(1 + piw)
    )


def price_phillips_curve(kappap, mc, mup, Y, next_Y, pi, next_pi, next_r):
    return (
        kappap * (mc - 1 / mup)
        + next_Y / Y * jnp.log(1 + next_pi) / (1 + next_r)
        - jnp.log(1 + pi)
    )


def equity_price(next_div, p, next_p, next_r):
    return next_div + next_p - p * (1 + next_r)


def investment_demand(capital, K, delta, epsI, Q):
    return (capital / K - 1) / (delta * epsI) + 1 - Q


def capital_valuation(
    alpha,
    Z_level,
    next_Z,
    next_N,
    next_mc,
    capital,
    next_capital,
    delta,
    epsI,
    Q,
    next_Q,
    next_r,
):
    growth = next_capital / capital
    return (
        alpha * Z_level * jnp.exp(next_Z) * (next_N / capital) ** (1 - alpha) * next_mc
        - (growth - (1 - delta) + (growth - 1) ** 2 / (2 * delta * epsI))
        + growth * next_Q
        - (1 + next_r) * Q
    )


def model() -> pymamo.Model:
    return pymamo.Model(
        agents={"households": households()},
        functions={
            "N": labor,
            "mc": marginal_cost,
            "psip": price_adjustment_cost,
            "investment": investment,
            "div": dividends,
            "i": nominal_rate,
            "tax": tax_rate,
            "rb": liquid_return,
            "ra": illiquid_return,
            "piw": wage_inflation,
        },
        laws_of_motion={
            "Z": pymamo.RouwenhorstAR1Process(),
            "rstar": pymamo.RouwenhorstAR1Process(),
            "G": pymamo.RouwenhorstAR1Process(),
            "K": lambda capital: capital,
            "w_lag": lambda w: w,
            "p_lag": lambda p: p,
            "i_lag": lambda i: i,
        },
        unknowns=("r", "w", "Y", "pi", "p", "capital", "Q"),
        equilibrium_conditions={
            "asset_mkt": asset_market,
            "fisher": fisher,
            "wnkpc": wage_phillips_curve,
            "nkpc": price_phillips_curve,
            "equity": equity_price,
            "inv": investment_demand,
            "val": capital_valuation,
        },
    )


def params(
    rho_Z=0.9, sigma_Z=0.01, rho_rstar=0.6, sigma_rstar=0.0025, rho_G=0.9, sigma_G=0.01
) -> dict:
    rho, cross_sectional_sd = 0.966, 0.92
    sigma = cross_sectional_sd * np.sqrt(1 - rho**2)
    process = pymamo.RouwenhorstAR1Process(n_points=N_INCOME)
    z = np.asarray(
        process.gridpoints(jnp.asarray(rho), jnp.asarray(sigma), jnp.asarray(0.0))
    )
    Pi = np.asarray(process.transition_matrix(jnp.asarray(rho)))
    stationary = np.linalg.matrix_power(Pi, 5000)[0]
    r, G = STEADY_STATE["r"], 0.2
    return {
        "discount_factor": DISCOUNT_FACTOR,
        "alpha": CAPITAL_SHARE,
        "Z_level": TFP_LEVEL,
        "mup": MARKUP,
        "delta": 0.02,
        "epsI": 4.0,
        "kappap": 0.1,
        "kappaw": 0.1,
        "muw": 1.1,
        "frisch": 1.0,
        "vphi": LABOR_DISUTILITY,
        "phi": 1.5,
        "omega": 0.005,
        "Bg": 2.8,
        "illiquid_wealth": 14.0 - 1.04,
        "Z": {"rho": rho_Z, "sigma": sigma_Z, "mu": 0.0},
        "rstar": {"rho": rho_rstar, "sigma": sigma_rstar, "mu": r * (1 - rho_rstar)},
        "G": {"rho": rho_G, "sigma": sigma_G, "mu": G * (1 - rho_G)},
        "households": {
            "chi0": 0.25,
            "chi1": ADJUSTMENT_SCALE,
            "mean_income": float(stationary @ np.exp(z)),
            "income": {"rho": rho, "sigma": float(sigma), "mu": 0.0},
        },
    }


def steady_state(model_=None, params_=None) -> pymamo.SteadyState:
    model_ = model() if model_ is None else model_
    return model_.steady_state(
        params() if params_ is None else params_, initial_guess=STEADY_STATE
    )


def main() -> None:
    """The steady state, and the responses of output and inflation to a 25 basis
    point cut of the Taylor rule's intercept with persistence 0.6."""
    model_, params_ = model(), params(rho_rstar=0.6, sigma_rstar=0.0025)
    ss = steady_state(model_, params_)
    print(
        "Steady state:",
        ", ".join(f"{k} = {float(ss.values[k]):.4f}" for k in ("r", "Y", "A", "B")),
    )
    system = model_.sequence_space(params_, ss, periods=300)
    response = pymamo.solve_sequence_space(system).impulse_response(
        "rstar", 8, size=-1.0
    )
    names = system.var_names
    print("Quarter   output (%)   inflation (pp)")
    for t in range(8):
        y = 100 * float(response[t, names.index("Y")]) / float(ss.values["Y"])
        pi = 100 * float(response[t, names.index("pi")])
        print(f"{t:7d}   {y:10.4f}   {pi:14.4f}")


if __name__ == "__main__":
    main()
