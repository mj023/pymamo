"""QZ (generalized Schur) solver on the CPU; the robust fallback for Newton.

The second-order system is stacked into the first-order companion form with
z_t = [x_{t-1}, x_t]:

    [0  A] z_{t+1} = [-C  -B] z_t
    [I  0]           [ 0   I]

The generalized eigenvalues of the pencil (G, F) are the roots of
det(A l^2 + B l + C) = 0, plus infinite ones where A is singular. A unique stable
solution requires exactly n of the 2n roots inside the unit circle (Blanchard-Kahn).
On the stable deflating subspace spanned by the first n columns of Z,
x_{t-1} = Z11 w and x_t = Z21 w, hence P = Z21 Z11^{-1}.

QZ selects the stable roots explicitly, so it cannot return an unstable solution.
What can go wrong is numerical, and each case raises:

- roots within `unit_root_tol` of the unit circle cannot be classified reliably
  (`UnitRootError`);
- a singular pencil (alpha = beta = 0, i.e. dependent equations) makes the root
  count meaningless (`SolverError`);
- LAPACK's reordering can fail for nearly equal roots (`SolverError`);
- an ill-conditioned Z11 gives an inaccurate P, caught by a residual check
  (`SolverError`).

"""

from functools import partial

import jax.numpy as jnp
import numpy as np
import scipy.linalg

from pymamo.exceptions import BlanchardKahnError, SolverError, UnitRootError
from pymamo.linear_system import LinearSystem
from pymamo.solution import SolutionStatus, SolverMethod, StateSpaceSolution
from pymamo.solvers._diagnostics import impact_matrix, relative_residual


def solve_qz(
    system: LinearSystem,
    *,
    unit_root_tol: float = 1e-6,
    residual_tol: float = 1e-8,
) -> StateSpaceSolution:
    """Solve `system` by QZ decomposition on the CPU (not jittable, no batches).

    Args:
        system: The linear system, without batch dimensions.
        unit_root_tol: Roots with 1 - tol <= |root| <= 1 + tol count as unit roots.
        residual_tol: Maximum relative residual of the returned P.

    Raises:
        UnitRootError: If some root lies within `unit_root_tol` of the unit circle.
        BlanchardKahnError: If the system does not have exactly one stable solution.
        SolverError: If the pencil is singular, the decomposition fails, or the
            resulting P is inaccurate or not stable.

    """
    A, B, C = (np.asarray(m, dtype=np.float64) for m in (system.A, system.B, system.C))
    if A.ndim != 2:  # noqa: PLR2004
        raise ValueError(
            f"solve_qz takes a single system, got batch shape {system.batch_shape}."
        )
    n = A.shape[0]

    eye, zero = np.eye(n), np.zeros((n, n))
    F = np.block([[zero, A], [eye, zero]])
    G = np.block([[-C, -B], [zero, eye]])
    is_stable = partial(_is_stable, unit_root_tol=unit_root_tol)
    try:
        _, _, alpha, beta, _, Z = scipy.linalg.ordqz(
            G, F, sort=is_stable, output="complex"
        )
    except (np.linalg.LinAlgError, ValueError) as e:
        raise SolverError(f"QZ decomposition failed: {e}") from e

    _fail_if_singular_pencil(
        alpha, beta, scale=max(np.linalg.norm(G), np.linalg.norm(F))
    )
    abs_alpha, abs_beta = np.abs(alpha), np.abs(beta)
    near_unit = (abs_alpha >= (1 - unit_root_tol) * abs_beta) & (
        abs_alpha <= (1 + unit_root_tol) * abs_beta
    )
    if near_unit.any():
        raise UnitRootError(
            moduli=sorted((abs_alpha[near_unit] / abs_beta[near_unit]).tolist()),
            unit_root_tol=unit_root_tol,
        )
    stable = is_stable(alpha, beta)
    n_stable = int(stable.sum())
    if n_stable != n:
        raise BlanchardKahnError(n_stable=n_stable, n_required=n)

    Z11, Z21 = Z[:n, :n], Z[n:, :n]
    cond_Z11 = np.linalg.cond(Z11)
    if not cond_Z11 < 1 / np.finfo(np.float64).eps:
        raise SolverError(
            "QZ: the stable subspace is not spanned by the lagged variables "
            "(Z11 is singular); the system is not in a solvable form."
        )
    P = np.linalg.solve(Z11.T, Z21.T).T
    if np.abs(P.imag).max(initial=0.0) > 1e-8 * max(1.0, np.abs(P.real).max()):
        raise SolverError(
            "QZ: the transition matrix has a non-negligible imaginary part."
        )
    P = P.real

    residual = float(relative_residual(A, B, C, P))
    if not residual <= residual_tol:
        raise SolverError(
            f"QZ: the solution is inaccurate, relative residual {residual:.1e} > "
            f"residual_tol={residual_tol:.0e} (condition number of Z11: "
            f"{cond_Z11:.1e}). Consider rescaling the variables."
        )
    # In exact arithmetic the eigenvalues of P are the selected roots; check that
    # the computed P honors this.
    rho = float(np.abs(np.linalg.eigvals(P)).max(initial=0.0))
    if not rho < 1 - unit_root_tol:
        raise SolverError(
            f"QZ: the computed P is not stable (spectral radius {rho:.10f}) although "
            "only stable roots were selected; the problem is numerically ill-posed."
        )

    # Reciprocals of the unstable roots, |beta / alpha|; infinite roots give 0.
    unstable_alpha, unstable_beta = abs_alpha[~stable], abs_beta[~stable]
    inverse_unstable = unstable_beta / np.where(unstable_alpha > 0, unstable_alpha, 1)

    P = jnp.asarray(P)
    return StateSpaceSolution(
        P=P,
        Q=impact_matrix(system.A, system.B, system.D, P),
        converged=jnp.asarray(True),  # noqa: FBT003
        determinate=jnp.asarray(True),  # noqa: FBT003
        n_iter=jnp.asarray(0),
        residual=jnp.asarray(residual),
        spectral_radius_estimate=jnp.asarray(rho),
        dual_spectral_radius_estimate=jnp.asarray(inverse_unstable.max(initial=0.0)),
        method=jnp.asarray(SolverMethod.QZ, dtype=jnp.int32),
        status=jnp.asarray(SolutionStatus.SOLVED, dtype=jnp.int32),
        var_names=system.var_names,
        shock_names=system.shock_names,
    )


def _is_stable(alpha: np.ndarray, beta: np.ndarray, unit_root_tol: float) -> np.ndarray:
    """|alpha / beta| < 1 - tol, robust to beta = 0 (infinite roots are unstable)."""
    return np.abs(alpha) < (1 - unit_root_tol) * np.abs(beta)


def _fail_if_singular_pencil(alpha: np.ndarray, beta: np.ndarray, scale: float) -> None:
    """alpha = beta = 0 means det(A l^2 + B l + C) vanishes for every l."""
    tiny = len(alpha) * np.finfo(np.float64).eps * scale
    singular = (np.abs(alpha) <= tiny) & (np.abs(beta) <= tiny)
    if singular.any():
        raise SolverError(
            f"QZ: the pencil is singular ({int(singular.sum())} root(s) with "
            "alpha = beta = 0), so det(A l^2 + B l + C) = 0 for every l. The "
            "equations are not independent: an equation is missing or redundant."
        )
