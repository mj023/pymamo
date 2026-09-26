"""Turn a candidate P from a GPU solver into a checked `StateSpaceSolution`."""

import jax
import jax.numpy as jnp
from jax import Array

from pymamo.linear_system import LinearSystem
from pymamo.solution import SolutionStatus, SolverMethod, StateSpaceSolution
from pymamo.solvers._diagnostics import relative_residual, spectral_radius_estimate


def finalize_solution(
    system: LinearSystem,
    P: Array,
    *,
    iteration_converged: Array,
    informative: Array | bool,
    n_iter: Array,
    method: SolverMethod,
    residual_tol: float,
    unit_root_tol: float,
    bk_margin: float,
) -> StateSpaceSolution:
    """Compute Q and the stability / determinacy diagnostics for a candidate P.

    From A l^2 + B l + C = (A l + A P + B)(l I - P), the roots not in P's spectrum
    are the reciprocals of the eigenvalues of -K, K = (A P + B)^{-1} A. Hence P is
    the unique stable solution (Blanchard-Kahn) iff rho(P) < 1 and rho(K) < 1.
    Radii within `unit_root_tol` of 1 count as failures, so that borderline systems
    go to QZ, which classifies the roots exactly.

    A failure is *conclusive* only if P is `informative`, i.e. it is (a Newton
    polish of) the cyclic reduction result, which is built from the n smallest
    roots; it converged accurately; and the radius that fails is more than
    `bk_margin` above 1. Then rho(P) > 1 means fewer than n stable roots, and
    rho(P) < 1 < rho(K) means more than n. The margin must exceed the error of the
    spectral radius estimates, which overestimate in exact arithmetic. A failed
    Newton warm start is never informative: it may have found the wrong solution
    of a perfectly determinate model.

    """
    A, B, C = system.A, system.B, system.C
    lu_and_piv = jax.scipy.linalg.lu_factor(A @ P + B)
    K = jax.scipy.linalg.lu_solve(lu_and_piv, A)
    residual = relative_residual(A, B, C, P)
    rho = spectral_radius_estimate(P)
    rho_dual = spectral_radius_estimate(K)
    converged = (
        iteration_converged & (residual <= residual_tol) & (rho < 1.0 - unit_root_tol)
    )
    determinate = converged & (rho_dual < 1.0 - unit_root_tol)
    reliable = informative & iteration_converged & (residual <= residual_tol)
    status = jnp.select(
        [
            determinate,
            reliable & (rho > 1.0 + bk_margin),
            reliable & (rho < 1.0 - unit_root_tol) & (rho_dual > 1.0 + bk_margin),
        ],
        [
            SolutionStatus.SOLVED,
            SolutionStatus.NO_STABLE_SOLUTION,
            SolutionStatus.INDETERMINATE,
        ],
        default=SolutionStatus.INCONCLUSIVE,
    )
    return StateSpaceSolution(
        P=P,
        Q=-jax.scipy.linalg.lu_solve(lu_and_piv, system.D),
        converged=converged,
        determinate=determinate,
        n_iter=n_iter,
        residual=residual,
        spectral_radius_estimate=rho,
        dual_spectral_radius_estimate=rho_dual,
        method=jnp.asarray(method, dtype=jnp.int32),
        status=status.astype(jnp.int32),
        var_names=system.var_names,
        shock_names=system.shock_names,
    )
