import importlib
from functools import partial

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
from numpy.testing import assert_allclose

from pymamo import (
    BlanchardKahnError,
    LinearSystem,
    SolutionStatus,
    SolverError,
    SolverMethod,
    UnitRootError,
    linearize,
    solve,
    solve_cyclic_reduction,
    solve_newton,
    solve_qz,
)

METHODS = ["newton", "cyclic_reduction", "qz"]
GPU_SOLVERS = {"newton": solve_newton, "cyclic_reduction": solve_cyclic_reduction}


@pytest.fixture
def qz_calls(monkeypatch):
    """Records each call of QZ made by `solve`."""
    calls = []

    def counting_solve_qz(*args, **kwargs):
        calls.append(1)
        return solve_qz(*args, **kwargs)

    # `pymamo.solve` is the function; the module lives in sys.modules.
    monkeypatch.setattr(
        importlib.import_module("pymamo.solve"), "solve_qz", counting_solve_qz
    )
    return calls


# ======================================================================================
# Three-equation New Keynesian model (Gali, 2015, ch. 3) with a monetary policy shock
# ======================================================================================

NK_PARAMS = {
    "sigma": 1.0,
    "beta": 0.99,
    "kappa": 0.1,
    "phi_pi": 1.5,
    "phi_y": 0.125,
    "rho": 0.5,
}
NK_VARS = ("y", "pi", "i", "v")


def nk_residuals(x_lag, x, x_lead, eps, sigma, beta, kappa, phi_pi, phi_y, rho):
    y, pi, i, v = x
    y_lead, pi_lead, _, _ = x_lead
    v_lag = x_lag[3]
    return jnp.array(
        [
            y - y_lead + (i - pi_lead) / sigma,  # dynamic IS curve
            pi - beta * pi_lead - kappa * y,  # New Keynesian Phillips curve
            i - phi_pi * pi - phi_y * y - v,  # Taylor rule
            v - rho * v_lag - eps[0],  # AR(1) monetary policy shock
        ]
    )


def nk_analytical_impact(sigma, beta, kappa, phi_pi, phi_y, rho):
    """x_t = c * v_t for the NK model; Gali (2015), eq. (3.18) ff."""
    lam = 1 / ((1 - beta * rho) * (sigma * (1 - rho) + phi_y) + kappa * (phi_pi - rho))
    c_y = -(1 - beta * rho) * lam
    c_pi = -kappa * lam
    c_i = phi_pi * c_pi + phi_y * c_y + 1
    return np.array([c_y, c_pi, c_i, 1.0])


@pytest.fixture
def nk_system():
    return linearize(
        partial(nk_residuals, **NK_PARAMS),
        steady_state=jnp.zeros(4),
        var_names=NK_VARS,
        shock_names=("eps_v",),
    )


@pytest.mark.parametrize("method", METHODS)
def test_nk_model_matches_analytical_solution(nk_system, method):
    solution = solve(nk_system, method=method)

    c = nk_analytical_impact(**NK_PARAMS)
    P_expected = np.zeros((4, 4))
    P_expected[:, 3] = NK_PARAMS["rho"] * c

    assert bool(solution.solved)
    assert solution.method == SolverMethod[method.upper()]
    assert solution.var_names == NK_VARS
    assert_allclose(solution.P, P_expected, atol=1e-12)
    assert_allclose(solution.Q[:, 0], c, atol=1e-12)


# ======================================================================================
# Scalar hybrid model: x_t = a E_t[x_{t+1}] + b x_{t-1} + eps_t
# ======================================================================================


@pytest.mark.parametrize("method", METHODS)
def test_scalar_hybrid_model_selects_stable_root(method):
    a, b = 0.5, 0.3
    system = LinearSystem(
        A=jnp.array([[-a]]),
        B=jnp.array([[1.0]]),
        C=jnp.array([[-b]]),
        D=jnp.array([[-1.0]]),
        var_names=("x",),
        shock_names=("eps",),
    )
    p = (1 - np.sqrt(1 - 4 * a * b)) / (2 * a)

    solution = solve(system, method=method)

    assert_allclose(solution.P, [[p]], rtol=1e-12)
    assert_allclose(solution.Q, [[1 / (1 - a * p)]], rtol=1e-12)
    assert_allclose(solution.spectral_radius_estimate, p, rtol=1e-4)


# ======================================================================================
# Random determinate systems with a known solution
# ======================================================================================


def random_determinate_system(n, n_shocks=2, seed=0):
    """Build (A, B, C) with a known stable solvent P and n unstable roots.

    A l^2 + B l + C = (A l + M)(l I - P) with M = A P + B. Choosing A = -M S^{-1} puts
    the remaining roots at the eigenvalues of S, which we place outside the unit
    circle, so P is the unique stable solution.

    """
    rng = np.random.default_rng(seed)
    P = rng.normal(size=(n, n))
    P *= 0.9 / np.abs(np.linalg.eigvals(P)).max()

    V = rng.normal(size=(n, n))
    unstable = rng.uniform(1.5, 3.0, size=n) * rng.choice([-1, 1], size=n)
    S = V @ np.diag(unstable) @ np.linalg.inv(V)
    M = rng.normal(size=(n, n)) + 3 * np.sqrt(n) * np.eye(n)

    A = -M @ np.linalg.inv(S)
    B = M - A @ P
    C = -(A @ P @ P + B @ P)
    D = rng.normal(size=(n, n_shocks))
    system = LinearSystem(
        A=jnp.asarray(A),
        B=jnp.asarray(B),
        C=jnp.asarray(C),
        D=jnp.asarray(D),
        var_names=tuple(f"x{j}" for j in range(n)),
        shock_names=tuple(f"eps{j}" for j in range(n_shocks)),
    )
    return system, P


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [5, 40])
def test_random_determinate_system(method, n):
    system, P_expected = random_determinate_system(n)

    solution = solve(system, method=method)

    assert_allclose(solution.P, P_expected, atol=1e-8)
    assert solution.residual < 1e-12
    assert solution.is_stable


@pytest.mark.parametrize("solver", GPU_SOLVERS)
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("n", [5, 40])
def test_cold_start_converges_to_stable_solvent(solver, n, seed):
    system, P_expected = random_determinate_system(n, seed=seed)

    solution = GPU_SOLVERS[solver](system)

    assert bool(solution.solved)
    assert solution.n_iter <= 30
    assert_allclose(solution.P, P_expected, atol=1e-10)


def test_newton_converges_quadratically_near_solution():
    system, P_expected = random_determinate_system(40)
    rng = np.random.default_rng(0)
    P0 = P_expected + 1e-4 * rng.normal(size=P_expected.shape)

    solution = solve_newton(system, jnp.asarray(P0))

    assert solution.n_iter <= 4
    assert_allclose(solution.P, P_expected, atol=1e-12)


def test_newton_from_zero_can_miss_the_stable_solvent():
    """Documents why cold starts go through cyclic reduction."""
    system, _ = random_determinate_system(5)
    assert not bool(solve_newton(system, jnp.zeros((5, 5))).converged)
    assert bool(solve_newton(system).solved)


def test_newton_warm_start_needs_at_most_one_iteration():
    system, P_expected = random_determinate_system(10)

    cold = solve_newton(system)
    warm = solve_newton(system, jnp.asarray(P_expected))

    assert bool(cold.converged)
    assert bool(warm.converged)
    assert warm.n_iter <= 1 < cold.n_iter


# ======================================================================================
# Batches and fallback
# ======================================================================================


def stack_systems(*systems):
    return LinearSystem(
        A=jnp.stack([s.A for s in systems]),
        B=jnp.stack([s.B for s in systems]),
        C=jnp.stack([s.C for s in systems]),
        D=jnp.stack([s.D for s in systems]),
        var_names=systems[0].var_names,
        shock_names=systems[0].shock_names,
    )


def backward_looking_system(P, D):
    """x_t = P x_{t-1} + ... : Newton from P0 = 0 solves it in one step."""
    n = P.shape[0]
    return LinearSystem(
        A=jnp.zeros((n, n)),
        B=jnp.eye(n),
        C=-jnp.asarray(P),
        D=D,
        var_names=tuple(f"x{j}" for j in range(n)),
        shock_names=tuple(f"eps{j}" for j in range(D.shape[1])),
    )


def test_only_undecided_members_go_to_qz(qz_calls):
    forward, P_forward = random_determinate_system(40, seed=1)
    _, P_backward = random_determinate_system(40, seed=2)
    backward = backward_looking_system(P_backward, forward.D)
    batch = stack_systems(backward, forward)
    # max_iter=0 skips the Newton polish. Cyclic reduction solves the backward-looking
    # system exactly, but leaves a residual above machine epsilon for the forward
    # one, which therefore counts as not converged and undecided.
    cyclic_reduction_only = solve_newton(forward, max_iter=0)
    assert cyclic_reduction_only.residual > jnp.finfo(jnp.float64).eps
    assert cyclic_reduction_only.status == SolutionStatus.INCONCLUSIVE

    solution = solve(batch, max_iter=0)

    assert solution.method.tolist() == [SolverMethod.NEWTON, SolverMethod.QZ]
    assert solution.solved.tolist() == [True, True]
    assert qz_calls == [1]
    assert_allclose(solution.P[0], P_backward, atol=1e-12)
    assert_allclose(solution.P[1], P_forward, atol=1e-8)


def test_failed_warm_start_is_retried_cold_on_gpu(qz_calls):
    """Newton from P0 = 0 misses the stable solution of these systems; the cold
    retry (cyclic reduction + Newton) finds it without QZ."""
    forward, P_forward = random_determinate_system(5, seed=0)
    assert not bool(solve_newton(forward, jnp.zeros((5, 5))).converged)
    batch = stack_systems(forward, forward)

    solution = solve(batch, P0=jnp.zeros((2, 5, 5)))

    assert solution.method.tolist() == [SolverMethod.NEWTON] * 2
    assert qz_calls == []
    assert_allclose(solution.P, np.stack([P_forward] * 2), atol=1e-10)


def test_batch_without_fallback_reports_failure():
    forward, _ = random_determinate_system(40, seed=1)
    batch = stack_systems(forward, forward)

    solution = solve(batch, max_iter=0, fallback=None, raise_on_failure=False)
    assert solution.converged.tolist() == [False, False]
    assert solution.status.tolist() == [SolutionStatus.INCONCLUSIVE] * 2

    with pytest.raises(SolverError, match="fallback='qz'"):
        solve(batch, max_iter=0, fallback=None)


# ======================================================================================
# Blanchard-Kahn failures
# ======================================================================================


def explosive_system():
    """x_t = 2 x_{t-1}: no stable solution."""
    return backward_looking_system(np.array([[2.0]]), jnp.ones((1, 1)))


def indeterminate_system():
    """x_t = 2 E_t[x_{t+1}]: both roots (0 and 1/2) are stable."""
    return LinearSystem(
        A=jnp.array([[-2.0]]),
        B=jnp.array([[1.0]]),
        C=jnp.array([[0.0]]),
        D=jnp.array([[1.0]]),
        var_names=("x",),
        shock_names=("eps",),
    )


def test_qz_detects_missing_stable_solution():
    with pytest.raises(BlanchardKahnError, match="too few stable roots"):
        solve_qz(explosive_system())


def test_qz_detects_indeterminacy():
    with pytest.raises(BlanchardKahnError, match="too many stable roots"):
        solve_qz(indeterminate_system())


def test_missing_stable_solution_is_established_on_gpu(qz_calls):
    newton = solve_newton(explosive_system())
    assert newton.residual < 1e-14  # P = 2 solves the quadratic ...
    assert not bool(newton.converged)  # ... but is not stable,
    assert newton.status == SolutionStatus.NO_STABLE_SOLUTION  # ... conclusively.

    with pytest.raises(SolverError, match=r"no stable solution.*QZ skipped"):
        solve(explosive_system())
    assert qz_calls == []

    with pytest.raises(SolverError, match="too few stable roots"):
        solve(explosive_system(), fallback="qz_always")
    assert qz_calls == [1]


def test_newton_detects_indeterminacy(qz_calls):
    # Newton converges to P = 0, one of infinitely many stable solutions ...
    newton = solve_newton(indeterminate_system())
    assert bool(newton.converged)
    assert_allclose(newton.P, [[0.0]])
    # ... but the other root, 1/2, is stable too: rho(K) = 2.
    assert not bool(newton.determinate)
    assert newton.status == SolutionStatus.INDETERMINATE
    assert_allclose(newton.dual_spectral_radius_estimate, 2.0, rtol=1e-6)

    with pytest.raises(SolverError, match=r"not unique.*QZ skipped"):
        solve(indeterminate_system())
    with pytest.raises(SolverError, match="not unique"):
        solve(indeterminate_system(), fallback=None)
    assert qz_calls == []
    with pytest.raises(SolverError, match="too many stable roots"):
        solve(indeterminate_system(), fallback="qz_always")


def nk_system_with(**params):
    return linearize(
        partial(nk_residuals, **(NK_PARAMS | params)),
        steady_state=jnp.zeros(4),
        var_names=NK_VARS,
        shock_names=("eps_v",),
    )


@pytest.mark.parametrize(
    ("phi_pi", "phi_y", "determinate"),
    [
        (1.5, 0.125, True),
        (1.01, 0.0, True),
        (0.99, 0.0, False),
        (0.5, 0.0, False),
        # kappa (phi_pi - 1) + (1 - beta) phi_y = 0.1 * -0.01 + 0.01 * 0.2 > 0.
        (0.99, 0.2, True),
    ],
)
@pytest.mark.parametrize("solver", GPU_SOLVERS)
def test_nk_determinacy_follows_taylor_principle(solver, phi_pi, phi_y, determinate):
    """Determinate iff kappa (phi_pi - 1) + (1 - beta) phi_y > 0 (Bullard & Mitra)."""
    system = nk_system_with(phi_pi=phi_pi, phi_y=phi_y)

    solution = GPU_SOLVERS[solver](system)

    assert bool(solution.converged)  # A stable solution is found either way ...
    assert bool(solution.determinate) == determinate  # ... but is it unique?
    if determinate:
        solve_qz(system)
    else:
        with pytest.raises(BlanchardKahnError, match="too many stable roots"):
            solve_qz(system)


def test_batch_across_determinacy_boundary(qz_calls):
    """As in estimation: one draw violates the Taylor principle. The GPU verdict is
    conclusive, so QZ is not run."""
    batch = stack_systems(
        nk_system_with(phi_pi=1.5), nk_system_with(phi_pi=0.8, phi_y=0.0)
    )

    solution = solve(batch, raise_on_failure=False)

    assert solution.status.tolist() == [
        SolutionStatus.SOLVED,
        SolutionStatus.INDETERMINATE,
    ]
    assert solution.method.tolist() == [SolverMethod.NEWTON] * 2
    assert qz_calls == []

    with pytest.raises(SolverError, match=r"Failed batch indices: \[1\]"):
        solve(batch)

    checked = solve(batch, fallback="qz_always", raise_on_failure=False)
    assert checked.method.tolist() == [SolverMethod.NEWTON, SolverMethod.QZ]
    assert checked.status.tolist() == [
        SolutionStatus.SOLVED,
        SolutionStatus.INDETERMINATE,
    ]
    assert np.isnan(checked.P[1]).all()


def test_batched_qz_marks_failed_members_with_nan():
    batch = stack_systems(
        explosive_system(), backward_looking_system(np.array([[0.5]]), jnp.ones((1, 1)))
    )

    solution = solve(batch, method="qz", raise_on_failure=False)

    assert solution.converged.tolist() == [False, True]
    assert solution.status.tolist() == [
        SolutionStatus.NO_STABLE_SOLUTION,
        SolutionStatus.SOLVED,
    ]
    assert np.isnan(solution.P[0]).all()
    assert_allclose(solution.P[1], [[0.5]])


# ======================================================================================
# Input validation
# ======================================================================================


def test_linearize_rejects_wrong_steady_state():
    with pytest.raises(ValueError, match="does not satisfy the residuals"):
        linearize(
            partial(nk_residuals, **NK_PARAMS),
            steady_state=jnp.ones(4),
            var_names=NK_VARS,
            shock_names=("eps_v",),
        )


def test_solve_rejects_inconsistent_shapes(nk_system):
    bad = LinearSystem(
        A=nk_system.A,
        B=nk_system.B,
        C=nk_system.C[:, :3],
        D=nk_system.D,
        var_names=nk_system.var_names,
        shock_names=nk_system.shock_names,
    )
    with pytest.raises(ValueError, match=r"LinearSystem\.C has shape"):
        solve(bad)


# ======================================================================================
# Numerical failure modes of QZ
# ======================================================================================


def test_exact_unit_root_is_reported():
    random_walk = backward_looking_system(np.array([[1.0]]), jnp.ones((1, 1)))

    with pytest.raises(UnitRootError, match="1 unit root"):
        solve_qz(random_walk)
    # Newton finds P = 1 but hands the borderline case to QZ, which reports it.
    with pytest.raises(SolverError, match="unit root"):
        solve(random_walk)


# With these seeds, LAPACK computes the unit root as 1 - 2e-16 (seed 1) and
# 1 + 2e-15 (seed 3). Across 20 seeds it came out below 1 nine times, above 1 seven
# times and exactly 1 four times, so a strict |root| < 1 test is a coin flip.
@pytest.mark.parametrize("seed", [1, 3])
def test_unit_root_blurred_by_rounding_is_reported(seed):
    rng = np.random.default_rng(seed)
    V = rng.normal(size=(3, 3))
    P = V @ np.diag([1.0, 0.2, 0.6]) @ np.linalg.inv(V)

    with pytest.raises(UnitRootError) as exc_info:
        solve_qz(backward_looking_system(P, jnp.ones((3, 1))))

    assert_allclose(exc_info.value.moduli, [1.0], atol=1e-12)


def test_distribution_mass_unit_root_and_its_normalization():
    """A HANK-style law of motion D' = W D has a unit root: total mass is constant.
    Substituting out the last cell (d_last = -sum of the others) removes it."""
    rng = np.random.default_rng(0)
    W = rng.random((30, 30)) ** 4
    W /= W.sum(axis=0)  # column-stochastic

    with pytest.raises(SolverError, match="distribution whose total mass"):
        solve(backward_looking_system(W, jnp.ones((30, 1))))

    W_reduced = W[:-1, :-1] - W[:-1, -1:] @ np.ones((1, 29))
    solution = solve(backward_looking_system(W_reduced, jnp.ones((29, 1))))
    assert bool(solution.solved)


def test_near_unit_root_outside_tolerance_band_is_solved():
    P = np.diag([1 - 1e-4, 0.5])
    system = backward_looking_system(P, jnp.ones((2, 1)))

    for method in METHODS:
        solution = solve(system, method=method)
        assert_allclose(solution.P, P, atol=1e-14)


def test_newton_sends_root_inside_tolerance_band_to_qz():
    system = backward_looking_system(np.diag([1 - 1e-7, 0.5]), jnp.ones((2, 1)))

    assert not bool(solve_newton(system).converged)
    assert not bool(solve_cyclic_reduction(system).converged)
    with pytest.raises(SolverError, match="unit root"):
        solve(system)
    # A tighter band accepts it.
    assert bool(solve(system, unit_root_tol=1e-9).solved)


def test_singular_pencil_is_reported():
    """Both rows state the same equation, so one equation is missing."""
    system = LinearSystem(
        A=jnp.zeros((2, 2)),
        B=jnp.array([[1.0, 1.0], [1.0, 1.0]]),
        C=jnp.array([[-0.5, 0.0], [-0.5, 0.0]]),
        D=jnp.ones((2, 1)),
        var_names=("x", "y"),
        shock_names=("eps",),
    )
    with pytest.raises(SolverError, match="pencil is singular"):
        solve_qz(system)


def test_inaccurate_qz_solution_is_reported():
    system, _ = random_determinate_system(5)
    with pytest.raises(SolverError, match="inaccurate"):
        solve_qz(system, residual_tol=0.0)


def test_lapack_reordering_failure_becomes_solver_error(monkeypatch):
    def failing_ordqz(*args, **kwargs):  # noqa: ARG001
        raise np.linalg.LinAlgError("Reordering failed in <s,d,c,z>tgsen")

    monkeypatch.setattr(scipy.linalg, "ordqz", failing_ordqz)
    system, _ = random_determinate_system(5)

    with pytest.raises(SolverError, match="Reordering failed"):
        solve_qz(system)
    # In a batch, the failure no longer aborts the other members.
    batch = stack_systems(system, system)
    solution = solve(batch, method="qz", raise_on_failure=False)
    assert solution.converged.tolist() == [False, False]


# ======================================================================================
# Roots close to the unit circle on both sides (the HANK regime)
# ======================================================================================


def system_with_roots(n, max_stable, min_unstable, seed=0):
    """Like `random_determinate_system`, with prescribed extreme roots."""
    rng = np.random.default_rng(seed)

    def with_spectrum(eigenvalues):
        V = rng.normal(size=(n, n))
        return V @ np.diag(eigenvalues) @ np.linalg.inv(V)

    P = with_spectrum(np.r_[max_stable, rng.uniform(0, max_stable, n - 1)])
    S = with_spectrum(np.r_[min_unstable, rng.uniform(min_unstable, 3, n - 1)])
    M = rng.normal(size=(n, n)) + 3 * np.sqrt(n) * np.eye(n)
    A = -M @ np.linalg.inv(S)
    B = M - A @ P
    C = -(A @ P @ P + B @ P)
    system = LinearSystem(
        A=jnp.asarray(A),
        B=jnp.asarray(B),
        C=jnp.asarray(C),
        D=jnp.ones((n, 1)),
        var_names=tuple(f"x{j}" for j in range(n)),
        shock_names=("eps",),
    )
    return system, P


@pytest.mark.parametrize("solver", GPU_SOLVERS)
@pytest.mark.parametrize(("max_stable", "min_unstable"), [(0.99, 1.05), (0.999, 1.002)])
def test_gpu_solvers_handle_roots_near_unit_circle(solver, max_stable, min_unstable):
    system, P_expected = system_with_roots(60, max_stable, min_unstable)

    solution = GPU_SOLVERS[solver](system)

    assert bool(solution.solved)
    # Cyclic reduction needs ~log2(log(eps) / log(ratio)) steps: 11 and 15 here.
    assert solution.n_iter <= 20
    assert_allclose(solution.P, P_expected, atol=1e-8)


def test_newton_does_not_mistake_stalled_line_search_for_convergence():
    """From P0 = 0 Newton heads for an unstable solution; wherever it stops, it must
    not claim convergence unless it actually found the stable solution."""
    system, P_expected = system_with_roots(60, 0.998, 1.01)

    solution = solve_newton(system, jnp.zeros((60, 60)))

    if bool(solution.converged):
        assert_allclose(solution.P, P_expected, atol=1e-8)


# ======================================================================================
# Conclusive vs. undecided Blanchard-Kahn failures
# ======================================================================================


def test_no_stable_solution_with_all_roots_away_from_unit_circle(qz_calls):
    """Roots sorted by modulus: the n-th is 1.2, the (n+1)-th is 2. Cyclic reduction
    still converges to the solution built from the n smallest roots, whose spectral
    radius 1.2 establishes that no stable solution exists."""
    system, _ = system_with_roots(30, max_stable=1.2, min_unstable=2.0)

    solution = solve(system, raise_on_failure=False)

    assert solution.status == SolutionStatus.NO_STABLE_SOLUTION
    assert_allclose(solution.spectral_radius_estimate, 1.2, rtol=1e-4)
    assert qz_calls == []
    with pytest.raises(BlanchardKahnError, match="too few stable roots"):
        solve_qz(system)


def test_failure_within_margin_is_left_to_qz(qz_calls):
    """rho(P) = 1.005 is above 1 but within bk_margin = 0.01: QZ decides."""
    system = backward_looking_system(np.diag([1.005, 0.5]), jnp.ones((2, 1)))

    solution = solve(system, raise_on_failure=False)

    assert qz_calls == [1]
    assert solution.method == SolverMethod.QZ
    assert solution.status == SolutionStatus.NO_STABLE_SOLUTION


@pytest.mark.parametrize(
    ("phi_pi", "decided_on_gpu"),
    [
        (0.5, True),  # rho(K) = 1.21
        (0.99, False),  # rho(K) = 1.0085, within the margin
    ],
)
def test_indeterminacy_is_decided_on_gpu_only_outside_margin(
    qz_calls, phi_pi, decided_on_gpu
):
    system = nk_system_with(phi_pi=phi_pi, phi_y=0.0)

    solution = solve(system, raise_on_failure=False)

    assert solution.status == SolutionStatus.INDETERMINATE
    assert qz_calls == ([] if decided_on_gpu else [1])
    assert solution.method == (
        SolverMethod.NEWTON if decided_on_gpu else SolverMethod.QZ
    )


def test_failed_warm_start_is_not_conclusive():
    """A warm start far from the solution can land on an unstable solution of a
    determinate model; that must not be reported as 'no stable solution'."""
    system, _ = random_determinate_system(5)

    warm = solve_newton(system, jnp.zeros((5, 5)))

    assert not bool(warm.converged)
    assert warm.status == SolutionStatus.INCONCLUSIVE
