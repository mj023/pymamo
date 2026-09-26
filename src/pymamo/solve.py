"""Entry point for solving a `LinearSystem`: GPU solver first, CPU fallback second.

Default strategy:

- cold start (no P0): cyclic reduction, which reliably targets the stable
  solution even with roots close to the unit circle, then Newton to polish;
- warm start (P0 given, e.g. the previous estimation draw): Newton alone. Members
  where the warm start fails are retried with a cold start, still on the GPU;
- fallback: QZ on the CPU, only for members whose outcome the GPU could not
  decide (`SolutionStatus.INCONCLUSIVE`). A Blanchard-Kahn failure that the GPU
  established conclusively is not re-checked: QZ could not solve it either, and
  in an estimation, where such draws are routine, it would dominate the run time.
  `fallback="qz_always"` sends every unsolved member to QZ, for an exact root
  count when debugging a model.

The fallback lives here, outside of `jit`: the jitted GPU solvers only report
per-member flags, and members that need it are re-solved one by one. This keeps
the batched GPU path free of host round trips when all is well.

"""

from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from pymamo.exceptions import (
    BlanchardKahnError,
    PymamoError,
    SolverError,
    UnitRootError,
)
from pymamo.linear_system import LinearSystem, validate_linear_system
from pymamo.solution import SolutionStatus, SolverMethod, StateSpaceSolution
from pymamo.solvers.cyclic_reduction import solve_cyclic_reduction
from pymamo.solvers.newton import solve_newton
from pymamo.solvers.qz import solve_qz

_MAX_LISTED_FAILURES = 10
_CONCLUSIVE_FAILURES = [SolutionStatus.NO_STABLE_SOLUTION, SolutionStatus.INDETERMINATE]


def solve(
    system: LinearSystem,
    *,
    method: Literal["newton", "cyclic_reduction", "qz"] = "newton",
    fallback: Literal["qz", "qz_always"] | None = "qz",
    P0: Array | None = None,
    raise_on_failure: bool = True,
    tol: float = 1e-10,
    max_iter: int = 50,
    unit_root_tol: float = 1e-6,
    bk_margin: float = 1e-2,
) -> StateSpaceSolution:
    """Solve a linear system, optionally batched over one leading axis.

    Args:
        system: The linear system. A single leading batch axis on its matrices
            (e.g. one system per parameter draw) is solved with `vmap`.
        method: Primary solver. "newton" (cyclic reduction start, or warm start
            from P0, then Newton) and "cyclic_reduction" (without polishing) run
            jitted on the default device, the GPU if available; "qz" runs on the
            CPU.
        fallback: "qz" re-solves members whose outcome the GPU solver could not
            decide with QZ; "qz_always" also re-checks members for which the GPU
            established a Blanchard-Kahn failure; None disables the fallback.
        P0: Warm start for Newton, shape (n, n) or (batch, n, n).
        raise_on_failure: Raise `SolverError` if any member is not solved. Pass
            False inside estimation loops and inspect `solution.solved` and
            `solution.status` instead. Unsolved members hold NaNs if QZ failed on
            them, and the rejected GPU candidate otherwise.
        tol: Newton tolerance on the relative step size.
        max_iter: Maximum number of Newton iterations.
        unit_root_tol: Roots within this distance of the unit circle are unit
            roots. GPU solvers leave such systems undecided; QZ raises
            `UnitRootError` for them.
        bk_margin: A GPU verdict of Blanchard-Kahn failure is conclusive only if
            the failing spectral radius exceeds 1 + bk_margin. Must exceed the
            error of the spectral radius estimates.

    """
    _validate_arguments(system, method=method, fallback=fallback, P0=P0)
    errors: dict[int | None, str] = {}

    def qz(system: LinearSystem) -> StateSpaceSolution:
        return solve_qz(system, unit_root_tol=unit_root_tol)

    def gpu_solver(system: LinearSystem, P0: Array | None) -> StateSpaceSolution:
        if method == "newton":
            return solve_newton(
                system,
                P0,
                tol=tol,
                max_iter=max_iter,
                unit_root_tol=unit_root_tol,
                bk_margin=bk_margin,
            )
        return solve_cyclic_reduction(
            system, unit_root_tol=unit_root_tol, bk_margin=bk_margin
        )

    if method == "qz":
        solution = _solve_all_with_qz(system, qz, errors)
    else:
        solution = _solve_on_gpu(system, P0, gpu_solver)
        if fallback is not None:
            if fallback == "qz_always":
                to_qz = ~np.asarray(solution.solved)
            else:
                to_qz = np.asarray(solution.status) == SolutionStatus.INCONCLUSIVE
            solution = _update_members(
                solution,
                {
                    i: _qz_or_nan(qz, _member(system, i), errors, i)
                    for i in _indices(to_qz)
                },
            )

    if raise_on_failure and not bool(np.all(solution.solved)):
        raise SolverError(_failure_message(solution, errors, method, fallback))
    return solution


def _validate_arguments(
    system: LinearSystem, method: str, fallback: str | None, P0: Array | None
) -> None:
    validate_linear_system(system)
    if len(system.batch_shape) > 1:
        raise ValueError(
            f"solve supports at most one batch axis, got batch shape "
            f"{system.batch_shape}."
        )
    if method not in {"newton", "cyclic_reduction", "qz"}:
        raise ValueError(
            f"Unknown method {method!r}; use 'newton', 'cyclic_reduction' or 'qz'."
        )
    if fallback not in {"qz", "qz_always", None}:
        raise ValueError(
            f"Unknown fallback {fallback!r}; use 'qz', 'qz_always' or None."
        )
    if P0 is not None and method != "newton":
        raise ValueError(f"P0 is only used by method='newton', not {method!r}.")


def _solve_on_gpu(
    system: LinearSystem,
    P0: Array | None,
    gpu_solver: Callable[[LinearSystem, Array | None], StateSpaceSolution],
) -> StateSpaceSolution:
    """Batched GPU solve; members whose warm start failed are retried cold."""
    # vmap maps over P0's leading axis if given; None has no leaves to map.
    if _is_batched(system):
        solution = jax.vmap(gpu_solver)(system, P0)
    else:
        solution = gpu_solver(system, P0)
    if P0 is None:
        return solution
    failed_warm_starts = _indices(~np.asarray(solution.solved))
    return _update_members(
        solution,
        {i: gpu_solver(_member(system, i), None) for i in failed_warm_starts},
    )


def _solve_all_with_qz(
    system: LinearSystem,
    qz: Callable[[LinearSystem], StateSpaceSolution],
    errors: dict[int | None, str],
) -> StateSpaceSolution:
    members = [
        _qz_or_nan(qz, _member(system, i), errors, i)
        for i in _indices(np.ones(system.batch_shape, dtype=bool))
    ]
    if _is_batched(system):
        return jax.tree.map(lambda *xs: jnp.stack(xs), *members)
    return members[0]


def _is_batched(system: LinearSystem) -> bool:
    return len(system.batch_shape) == 1


def _indices(mask: np.ndarray) -> list[int | None]:
    """Members where `mask` holds: batch indices, or [None] for a single system."""
    if mask.ndim == 0:
        return [None] if bool(mask) else []
    return [int(i) for i in np.flatnonzero(mask)]


def _member[T: (LinearSystem, StateSpaceSolution)](tree: T, i: int | None) -> T:
    return tree if i is None else jax.tree.map(lambda x: x[i], tree)


def _update_members(
    solution: StateSpaceSolution, updates: dict[int | None, StateSpaceSolution]
) -> StateSpaceSolution:
    for i, member in updates.items():
        if i is None:
            return member
        solution = jax.tree.map(
            lambda full, m, i=i: full.at[i].set(m), solution, member
        )
    return solution


def _qz_or_nan(
    qz: Callable[[LinearSystem], StateSpaceSolution],
    system: LinearSystem,
    errors: dict[int | None, str],
    index: int | None,
) -> StateSpaceSolution:
    try:
        return qz(system)
    except PymamoError as e:
        errors[index] = str(e)
        return _nan_solution(system, _status_of(e))


def _status_of(error: PymamoError) -> SolutionStatus:
    if isinstance(error, BlanchardKahnError):
        if error.n_stable > error.n_required:
            return SolutionStatus.INDETERMINATE
        return SolutionStatus.NO_STABLE_SOLUTION
    if isinstance(error, UnitRootError):
        return SolutionStatus.UNIT_ROOT
    return SolutionStatus.SOLVER_FAILURE


def _nan_solution(system: LinearSystem, status: SolutionStatus) -> StateSpaceSolution:
    nan = jnp.asarray(jnp.nan, dtype=system.A.dtype)
    return StateSpaceSolution(
        P=jnp.full_like(system.A, jnp.nan),
        Q=jnp.full_like(system.D, jnp.nan),
        converged=jnp.asarray(False),  # noqa: FBT003
        determinate=jnp.asarray(False),  # noqa: FBT003
        n_iter=jnp.asarray(0),
        residual=nan,
        spectral_radius_estimate=nan,
        dual_spectral_radius_estimate=nan,
        method=jnp.asarray(SolverMethod.QZ, dtype=jnp.int32),
        status=jnp.asarray(status, dtype=jnp.int32),
        var_names=system.var_names,
        shock_names=system.shock_names,
    )


def _gpu_verdict(member: StateSpaceSolution) -> str:
    status = SolutionStatus(int(member.status))
    rho = float(member.spectral_radius_estimate)
    rho_dual = float(member.dual_spectral_radius_estimate)
    if status == SolutionStatus.NO_STABLE_SOLUTION:
        return (
            f"no stable solution: rho(P) = {rho:.6f} > 1 for the solution built from "
            "the n smallest roots (established on the GPU; QZ skipped)."
        )
    if status == SolutionStatus.INDETERMINATE:
        return (
            "indeterminate: a stable solution exists but is not unique, "
            f"rho((A P + B)^{{-1}} A) = {rho_dual:.6f} > 1 (established on the GPU; "
            "QZ skipped)."
        )
    return (
        "the GPU solver could not decide: not converged, inaccurate, or a spectral "
        f"radius near 1 (rho(P) = {rho:.6f}, rho(K) = {rho_dual:.6f})."
    )


def _failure_message(
    solution: StateSpaceSolution,
    errors: dict[int | None, str],
    method: str,
    fallback: str | None,
) -> str:
    failed = _indices(~np.asarray(solution.solved))
    lines = [
        (
            f"{len(failed)} system(s) could not be solved (method={method!r}, "
            f"fallback={fallback!r})."
        )
    ]
    if solution.converged.ndim > 0:
        lines.append(f"Failed batch indices: {failed}.")
    for i in failed[:_MAX_LISTED_FAILURES]:
        label = "system" if i is None else f"index {i}"
        lines.append(
            f"  {label}: {errors.get(i) or _gpu_verdict(_member(solution, i))}"
        )
    if len(failed) > _MAX_LISTED_FAILURES:
        lines.append(f"  ... and {len(failed) - _MAX_LISTED_FAILURES} more.")

    decided_on_gpu = np.isin(np.asarray(solution.status), _CONCLUSIVE_FAILURES) & (
        np.asarray(solution.method) != SolverMethod.QZ
    )
    if fallback is None and method != "qz":
        lines.append("Pass fallback='qz' to retry undecided systems with QZ.")
    elif decided_on_gpu.any():
        lines.append("Pass fallback='qz_always' for an exact root count from QZ.")
    return "\n".join(lines)
