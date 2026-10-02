import jax.numpy as jnp
import numpy as np
import pytest
from krusell_smith_model import (
    build_households,
    build_model,
    consumption,
    default_params,
    interest_rate,
    wage,
)
from numpy.testing import assert_allclose

import pymamo as pm


def _model_with(**changes):
    model = build_model()
    kwargs = {
        "agents": dict(model.agents),
        "functions": dict(model.functions),
        "laws_of_motion": dict(model.laws_of_motion),
        "unknowns": model.unknowns,
        "equilibrium_conditions": dict(model.equilibrium_conditions),
    } | changes
    return pm.Model(**kwargs)


def _households_with(**changes):
    households = build_households()
    kwargs = {
        "states": dict(households.states),
        "actions": dict(households.actions),
        "functions": dict(households.functions),
        "state_transitions": dict(households.state_transitions),
        "constraints": dict(households.constraints),
        "aggregates": dict(households.aggregates),
        "taste_shocks": households.taste_shocks,
    } | changes
    return pm.Agents(**kwargs)


# ======================================================================================
# Parameters
# ======================================================================================


@pytest.fixture(scope="module")
def model():
    return build_model()


def test_missing_params_are_reported(model):
    params = default_params()
    del params["alpha"]
    del params["households"]["income"]["rho"]
    with pytest.raises(
        ValueError, match=r"Missing parameters: \['alpha', 'households.income.rho'\]"
    ):
        model.steady_state(params)


def test_param_at_two_levels_is_ambiguous(model):
    params = default_params()
    params["risk_aversion"] = 2.0
    with pytest.raises(ValueError, match=r"more than one level.*risk_aversion"):
        model.steady_state(params)


def test_unknown_params_are_reported(model):
    params = default_params()
    params["beta"] = 0.9
    params["households"]["alpah"] = 0.3
    with pytest.raises(
        ValueError, match=r"Unknown parameters: \['beta', 'households.alpah'\]"
    ):
        model.steady_state(params)


def test_model_params_must_be_at_the_top_level(model):
    params = default_params()
    params["households"]["alpha"] = params.pop("alpha")
    with pytest.raises(ValueError, match=r"Missing parameters: \['alpha'\]"):
        model.steady_state(params)


# ======================================================================================
# Validation
# ======================================================================================


def test_agent_processes_need_n_points():
    with pytest.raises(ValueError, match="'income' needs n_points"):
        _households_with(
            states={
                "assets": build_households().states["assets"],
                "income": pm.RouwenhorstAR1Process(),
            }
        )


def test_names_must_be_unique():
    with pytest.raises(ValueError, match="'r' is defined more than once"):
        _model_with(unknowns=("r",), equilibrium_conditions={"c": lambda r: r})


def test_agent_names_may_not_clash_with_model_names():
    with pytest.raises(
        ValueError, match="'consumption' is defined in agents 'households'"
    ):
        _model_with(functions={"r": interest_rate, "w": wage, "consumption": wage})


def test_leads_only_in_equilibrium_conditions():
    def bad_wage(next_K, Z, alpha, labor):
        return wage(next_K, Z, alpha, labor)

    with pytest.raises(ValueError, match="only equilibrium conditions may use leads"):
        _model_with(functions={"r": interest_rate, "w": bad_wage})


def test_lead_must_name_a_variable():
    with pytest.raises(ValueError, match="'next_Y', but 'Y' is not a model variable"):
        _model_with(
            unknowns=("T",), equilibrium_conditions={"c": lambda T, next_Y: T - next_Y}
        )


def test_number_of_unknowns_must_match_conditions():
    with pytest.raises(ValueError, match=r"1 unknown.* need as many equilibrium"):
        _model_with(unknowns=("T",))


def test_law_of_motion_must_be_function_or_process():
    with pytest.raises(ValueError, match="must be a function or a process"):
        _model_with(laws_of_motion={"K": 1.0, "Z": pm.RouwenhorstAR1Process()})


def test_loop_within_a_period_is_rejected():
    def interest_rate_with_savings(K, Z, A, alpha, delta, labor):
        return interest_rate(K, Z, alpha, delta, labor) + 0 * A

    with pytest.raises(ValueError, match="depend on each other within a period"):
        _model_with(functions={"r": interest_rate_with_savings, "w": wage})


# ======================================================================================
# A loop through an agent block, broken by an unknown
# ======================================================================================


def consumption_with_transfers(assets, income, savings, r, w, T, tau):
    return consumption(assets, income, savings, r, w) + T - tau * savings


def transfers(A, tau):
    return tau * A


def balanced_budget(T, A, tau):
    return T - transfers(A, tau)


def test_unknown_breaks_loop_through_agents():
    """Households pay a tax on savings that is rebated lump-sum in the same
    period: T depends on aggregate savings A, which depend on T."""
    households = _households_with(
        functions={"utility": build_households().functions["utility"]}
        | {"consumption": consumption_with_transfers}
    )
    with pytest.raises(ValueError, match="depend on each other within a period"):
        _model_with(
            agents={"households": households},
            functions={"r": interest_rate, "w": wage, "T": transfers},
        )

    model = _model_with(
        agents={"households": households},
        unknowns=("T",),
        equilibrium_conditions={"budget": balanced_budget},
    )
    # tau is used by the model's condition and by the households, so it is a
    # top-level parameter.
    assert "tau" in model.get_params_template()
    assert "tau" not in model.get_params_template()["households"]
    params = default_params() | {"tau": 0.01}
    steady_state = model.steady_state(params, initial_guess={"K": 5.0, "T": 0.05})
    values = steady_state.values
    assert float(values["T"]) == pytest.approx(0.01 * float(values["A"]), abs=1e-9)

    system = model.linearize(params, steady_state)
    assert system.var_names[:3] == ("Z", "next_K", "T")
    solution = pm.solve(system)
    assert bool(solution.solved)
    assert_allclose(solution.P, pm.solve_qz(system).P, atol=1e-8)


# ======================================================================================
# Several agent blocks
# ======================================================================================


def _two_blocks_model():
    return pm.Model(
        agents={
            "patient": build_households(aggregate="A_patient"),
            "impatient": build_households(aggregate="A_impatient"),
        },
        functions={"r": interest_rate, "w": wage},
        laws_of_motion={
            "K": lambda A_patient, A_impatient: (A_patient + A_impatient) / 2,
            "Z": pm.RouwenhorstAR1Process(),
        },
    )


def _shared_params():
    """All household parameters at the top level, shared by both blocks."""
    params = default_params()
    households = params.pop("households")
    return params | households


def test_two_identical_blocks_equal_one_block():
    one = build_model()
    one_params = default_params()
    one_ss = one.steady_state(one_params, initial_guess={"K": 5.0})
    one_irf = pm.solve(one.linearize(one_params, one_ss)).impulse_response(
        "Z", periods=200
    )

    two = _two_blocks_model()
    two_params = _shared_params()
    two_ss = two.steady_state(two_params, initial_guess={"K": 5.0})
    two_system = two.linearize(two_params, two_ss)
    two_irf = pm.solve(two_system).impulse_response("Z", periods=200)

    assert float(two_ss.values["K"]) == pytest.approx(
        float(one_ss.values["K"]), rel=1e-9
    )
    assert "impatient.V[0,0]" in two_system.var_names
    # Z and next_K are the first two variables in both systems.
    assert_allclose(two_irf[:, :2], one_irf[:, :2], atol=1e-9)


def test_blocks_can_have_their_own_params():
    model = _two_blocks_model()
    params = _shared_params()
    beta = params.pop("discount_factor")
    params["patient"] = {"discount_factor": beta}
    params["impatient"] = {"discount_factor": beta - 0.05}

    assert model.get_params_template()["impatient"]["discount_factor"] is None
    steady_state = model.steady_state(params, initial_guess={"K": 5.0})
    values = {k: float(v) for k, v in steady_state.values.items()}
    assert values["A_impatient"] < values["A_patient"]


# ======================================================================================
# Representative agent: RBC with log utility and full depreciation
# ======================================================================================


def output(K, Z, alpha):
    return jnp.exp(Z) * K**alpha


def marginal_product(K, Z, alpha):
    return alpha * jnp.exp(Z) * K ** (alpha - 1)


def next_capital(output, C):
    return output - C


def euler(C, next_C, next_marginal_product, beta):
    return beta * next_marginal_product * C / next_C - 1


def test_rbc_matches_closed_form():
    """Policy: K' = alpha beta exp(Z) K^alpha and C = (1 - alpha beta) Y."""
    model = pm.Model(
        functions={"output": output, "marginal_product": marginal_product},
        laws_of_motion={"K": next_capital, "Z": pm.RouwenhorstAR1Process()},
        unknowns=("C",),
        equilibrium_conditions={"euler": euler},
    )
    alpha, beta, rho, sigma = 0.36, 0.96, 0.9, 0.01
    params = {"alpha": alpha, "beta": beta, "Z": {"rho": rho, "sigma": sigma, "mu": 0}}
    assert model.get_params_template() == {
        "Z": {"rho": None, "sigma": None, "mu": None},
        "alpha": None,
        "beta": None,
    }

    steady_state = model.steady_state(params, initial_guess={"K": 0.2, "C": 0.3})
    K = (alpha * beta) ** (1 / (1 - alpha))
    C = (1 - alpha * beta) * K**alpha
    assert float(steady_state.values["K"]) == pytest.approx(K, rel=1e-10)
    assert float(steady_state.values["C"]) == pytest.approx(C, rel=1e-10)

    system = model.linearize(params, steady_state)
    assert system.var_names == ("Z", "next_K", "C", "marginal_product")
    solution = pm.solve(system)
    P, Q = np.asarray(solution.P), np.asarray(solution.Q)
    # Z_t = rho Z_{t-1} + sigma eps_t; dK_{t+1} = alpha dK_t + K dZ_t;
    # dC_t = C (dZ_t + alpha dK_t / K).
    assert_allclose(P[1, :3], [K * rho, alpha, 0], atol=1e-10)
    assert_allclose(P[2, :3], [C * rho, C * alpha / K, 0], atol=1e-10)
    assert_allclose(Q[:3, 0], [sigma, K * sigma, C * sigma], atol=1e-12)
