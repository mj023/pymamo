"""Steady states across parameters from a reduced basis (Maday, Patera and
others): solved in full once per training draw (offline), then for any
parameters by a few Gauss-Newton steps in a handful of coefficients per agent
block (online).

Per agent block:

- **Policy.** The coordinates the block's kernel reduces its solution in
  (`AgentKernel.policy`: savings for EGM, the next illiquid and liquid
  positions with two assets, the value function for grid search) are the
  training mean plus a combination of their leading principal directions.
  One period from the backward variable those coordinates imply
  (`AgentKernel.backward_from_policy`) gives the residual: the policy it
  produces less the policy it started from.
- **Distribution.** A combination of the leading principal directions of the
  training distributions, tested with the leading principal directions of the
  aggregates' adjoints: (Lambda - I) D = 0 projected on them, and mass one, of
  least norm. phi_o solves the Poisson equation phi - Lambda' phi = y_o - Y_o
  of an aggregate Y_o = y_o' D, so that Y_o - y_o' D_hat = phi_o' (Lambda D_hat -
  D_hat) for any D_hat of mass one; if the adjoints are in the test space, the
  aggregates are exact even though D_hat is not. Galerkin or least squares on
  the distribution err by percents: Lambda has eigenvalues near one.

The online solve is Gauss-Newton on the searched aggregates (the endogenous
states and unknowns) and every block's policy coefficients together: least
squares on the policy residuals, with the aggregate residuals as constraints;
a fixed number of steps, so that `vmap` over parameter draws does not wait for
a slowest draw. It starts from a linear regression of the solution on the
parameters that vary across the training draws.

"""

import dataclasses
import functools
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from pymamo._agents import AgentGrid, AgentKernel, AgentPeriod
from pymamo._params import Params
from pymamo._structure import AGENT_INPUTS
from pymamo.steady_state._newton import evaluate_period
from pymamo.steady_state._types import AgentOutcome, SteadyState

if TYPE_CHECKING:
    from pymamo.model import Model

DEFAULT_MODES = (20, 60, 40)

_POISSON_MAX_ITER = 1_000_000
"""Principal directions per block: policy, distribution, adjoints."""


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class BlockSteadyStateBasis:
    policy_mean: Array
    """Training mean of the block's policy, flattened, (n_p,)."""

    policy: Array
    """Principal directions of the policy, (n_p, r_p)."""

    distribution: Array
    """Principal directions of the distribution, (n_d, r_d)."""

    adjoint: Array
    """Principal directions of the aggregates' adjoints, (n_d, r_phi)."""

    start: Array
    """Linear regression of the policy coefficients on (1, features),
    (1 + n_features, r_p)."""


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class SteadyStateBasis:
    """The reduced basis of a model's steady state; see `Model.steady_state_basis`."""

    blocks: dict[str, BlockSteadyStateBasis]

    start: Array
    """Linear regression of the searched aggregates on (1, features),
    (1 + n_features, n_x)."""

    features: tuple[int, ...] = dataclasses.field(metadata={"static": True})
    """Entries of the flattened parameters that vary across the training
    draws, the regressors of the starting point."""

    diagnostics: dict[str, Any] = dataclasses.field(
        default_factory=dict, metadata={"static": True}, compare=False
    )
    """Singular values and the like, from the offline stage."""


# --------------------------------------------------------------------------------------
# Offline
# --------------------------------------------------------------------------------------


def steady_state_basis(
    model: "Model",  # noqa: UP037 (jax.jit evaluates the annotations)
    params_draws: Sequence[Params],
    steady_state: SteadyState,
    *,
    modes: tuple[int, int, int] | Mapping[str, tuple[int, int, int]] = DEFAULT_MODES,
    perturbations: int = 4,
    perturbation_size: float = 0.02,
    seed: int = 0,
    tol: float = 1e-9,
    return_snapshots: bool = False,
) -> SteadyStateBasis | tuple[SteadyStateBasis, SteadyStateSnapshots]:
    """`Model.steady_state_basis`; with `return_snapshots`, also the snapshots."""
    structure = model._structure
    guess = {n: float(steady_state.values[n]) for n in model._searched}
    snapshots = {b: {"policy": [], "D": [], "phi": []} for b in model.agents}
    searched, features = [], []
    rng = np.random.default_rng(seed)
    collect = {b: _collector(k) for b, k in structure.kernels.items()}
    solve = {b: _block_solver(k) for b, k in structure.kernels.items()}
    for params in params_draws:
        solution = model.steady_state(params, initial_guess=guess, tol=tol)
        model_params, block_params = structure.params.resolve(params)
        searched.append([float(solution.values[n]) for n in model._searched])
        features.append(_flat_params(model_params, block_params))
        for block in structure.kernels:
            agents = solution.agents[block]
            external = {
                **block_params[block],
                **{v: solution.values[v] for v in structure.agent_variables[block]},
            }
            _append(
                snapshots[block],
                collect[block](
                    agents.grid, external, agents.backward, agents.distribution
                ),
            )
            # off the equilibrium: the block at perturbed aggregate inputs, so
            # that the basis also covers the Gauss-Newton iterates
            for _ in range(perturbations):
                shifted = dict(external)
                for v in structure.agent_variables[block]:
                    shifted[v] = external[v] * (
                        1 + perturbation_size * rng.uniform(-1, 1)
                    )
                V, D = solve[block](
                    agents.grid, shifted, agents.backward, agents.distribution
                )
                _append(snapshots[block], collect[block](agents.grid, shifted, V, D))

    collected = SteadyStateSnapshots(
        blocks={
            b: {
                k: np.asarray(v) if k != "phi" else np.concatenate(v)
                for k, v in d.items()
            }
            for b, d in snapshots.items()
        },
        searched=np.asarray(searched),
        features=np.asarray(features),
        perturbations=perturbations,
    )
    basis = basis_from_snapshots(collected, modes)
    return (basis, collected) if return_snapshots else basis


@dataclasses.dataclass(frozen=True, kw_only=True)
class SteadyStateSnapshots:
    """The offline solutions a `SteadyStateBasis` is built from, so that bases
    of other sizes need no new solves (`basis_from_snapshots`)."""

    blocks: dict[str, dict[str, np.ndarray]]
    """Per block: `policy` and `D`, one row per solution (equilibrium first,
    then its perturbations, per draw), and `phi`, the adjoints' rows."""

    searched: np.ndarray
    """The searched aggregates at each draw's equilibrium, (n_draws, n_x)."""

    features: np.ndarray
    """The flattened parameters of each draw, (n_draws, n_params)."""

    perturbations: int


def basis_from_snapshots(
    snapshots: SteadyStateSnapshots,
    modes: tuple[int, int, int] | Mapping[str, tuple[int, int, int]] = DEFAULT_MODES,
) -> SteadyStateBasis:
    """The basis of `steady_state_basis` from its snapshots."""
    features = snapshots.features
    perturbations = snapshots.perturbations
    searched = snapshots.searched
    varying = tuple(
        int(i)
        for i in np.flatnonzero(
            features.std(axis=0) > 1e-12 * (1 + np.abs(features).max(axis=0))
        )
    )
    regressors = np.c_[np.ones(len(features)), features[:, list(varying)]]
    blocks, diagnostics = {}, {}
    for block, data in snapshots.blocks.items():
        r_p, r_d, r_phi = modes[block] if isinstance(modes, Mapping) else modes
        if r_d < r_phi + 1:
            raise ValueError(
                f"The distribution needs more directions than the adjoints, plus "
                f"one: got {r_d} and {r_phi} for {block!r}."
            )
        policies = data["policy"]
        mean = policies.mean(axis=0)
        U, s_p = _principal(policies - mean, r_p)
        Psi, s_d = _principal(data["D"], r_d)
        Phi, s_phi = _principal(data["phi"], r_phi)
        # the equilibrium policies are the first of every 1 + perturbations
        equilibrium = policies[:: 1 + perturbations] - mean
        coefficients = equilibrium @ U
        blocks[block] = BlockSteadyStateBasis(
            policy_mean=jnp.asarray(mean),
            policy=jnp.asarray(U),
            distribution=jnp.asarray(Psi),
            adjoint=jnp.asarray(Phi),
            start=jnp.asarray(np.linalg.lstsq(regressors, coefficients, rcond=None)[0]),
        )
        diagnostics[block] = {
            "policy_singular_values": s_p,
            "distribution_singular_values": s_d,
            "adjoint_singular_values": s_phi,
            "snapshots": len(policies),
        }
    return SteadyStateBasis(
        blocks=blocks,
        start=jnp.asarray(np.linalg.lstsq(regressors, searched, rcond=None)[0]),
        features=varying,
        diagnostics=diagnostics,
    )


def _collector(kernel: AgentKernel) -> Callable:
    """The block's policy, distribution and aggregates' adjoints at a solution."""

    @jax.jit
    def collect(grid: AgentGrid, external: Mapping, V: Array, D: Array) -> tuple:
        period = kernel.period(grid, external, V)
        policy = kernel.policy(grid, period).ravel()

        def aggregate(name: str, D: Array) -> Array:
            return kernel.aggregates(period, D, external)[name]

        adjoints = jnp.stack(
            [
                _poisson(
                    lambda D: kernel.forward(grid, period, D),
                    D,
                    jax.grad(functools.partial(aggregate, name))(D),
                ).ravel()
                for name in kernel.agents.aggregates
            ]
        )
        return policy, D.ravel(), adjoints

    return collect


def _block_solver(kernel: AgentKernel) -> Callable:
    """The block's steady state at given aggregate inputs."""

    @jax.jit
    def solve(grid: AgentGrid, external: Mapping, V0: Array, D0: Array) -> tuple:
        V, _ = kernel.solve_backward(grid, external, V0, tol=1e-12)
        period = kernel.period(grid, external, V)
        D, _ = kernel.stationary_distribution(
            grid, period, D0, tol=1e-14, max_iter=1_000_000
        )
        return V, D

    return solve


def _poisson(
    forward: Callable[[Array], Array], D: Array, y: Array, tol: float = 1e-12
) -> Array:
    """phi with phi - Lambda' phi = y - y'D and D'phi = 0, by iteration."""
    expectation = jax.linear_transpose(forward, D)
    f = y - jnp.sum(D * y)
    scale = jnp.max(jnp.abs(f)) + 1e-300

    def not_done(state: tuple) -> Array:
        _, change, it = state
        return (change > tol * scale) & (it < _POISSON_MAX_ITER)

    def step(state: tuple) -> tuple:
        phi, _, it = state
        new = f + expectation(phi)[0]
        new = new - jnp.sum(D * new)
        return new, jnp.max(jnp.abs(new - phi)), it + 1

    phi, _, _ = jax.lax.while_loop(not_done, step, (jnp.zeros_like(D), jnp.inf, 0))
    return phi


def _append(snapshots: dict, collected: tuple) -> None:
    policy, D, adjoints = (np.asarray(x) for x in collected)
    snapshots["policy"].append(policy)
    snapshots["D"].append(D)
    snapshots["phi"].append(adjoints)


def _principal(X: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    """The r leading principal directions of the rows of X, and the singular
    values."""
    if r > X.shape[0]:
        raise ValueError(
            f"{r} directions need at least {r} snapshots, got {X.shape[0]}."
        )
    U, s, _ = np.linalg.svd(X.T, full_matrices=False)
    return U[:, :r], s


def _flat_params(model_params: Mapping, block_params: Mapping) -> np.ndarray:
    leaves = jax.tree.leaves((model_params, block_params))
    return np.concatenate([np.ravel(np.asarray(leaf, dtype=float)) for leaf in leaves])


def _flat_params_jax(model_params: Mapping, block_params: Mapping) -> Array:
    leaves = jax.tree.leaves((model_params, block_params))
    return jnp.concatenate(
        [jnp.ravel(jnp.asarray(leaf, dtype=float)) for leaf in leaves]
    )


# --------------------------------------------------------------------------------------
# Online
# --------------------------------------------------------------------------------------


def reduced_steady_state(
    model: "Model",  # noqa: UP037 (jax.jit evaluates the annotations)
    basis: SteadyStateBasis,
    model_params: Mapping,
    block_params: Mapping,
    grids: Mapping[str, AgentGrid],
    *,
    steps: int,
    polish: int = 0,
) -> dict[str, Any]:
    """The online solve; returns what `solve_steady_state` does, with
    `policy_residual`, the largest absolute policy residual per block.

    The aggregates are those of the adjoint-tested distribution, which are
    exact if the adjoints are in the test space; the distribution itself is
    only as good as its basis (percents). `polish` forward iterations from it,
    under the reduced policy, bring it closer to that policy's stationary
    distribution, for what uses it beyond the aggregates (the Jacobians of the
    sequence space); its error falls by the slowest rate of the transition per
    iteration."""
    structure = model._structure
    blocks = tuple(model.agents)
    n_x = len(model._searched)
    sizes = [basis.blocks[b].policy.shape[1] for b in blocks]
    regressors = jnp.concatenate(
        [
            jnp.ones(1),
            _flat_params_jax(model_params, block_params)[
                np.asarray(basis.features, dtype=int)
            ],
        ]
    )
    z0 = jnp.concatenate(
        [
            regressors @ basis.start,
            *(regressors @ basis.blocks[b].start for b in blocks),
        ]
    )

    def split(z: Array) -> tuple[Array, dict[str, Array]]:
        offsets = np.cumsum([n_x, *sizes])
        return z[:n_x], {
            b: z[o - n : o] for b, o, n in zip(blocks, offsets[1:], sizes, strict=True)
        }

    def evaluate(z: Array) -> tuple[dict, dict[str, AgentOutcome], Array, Array]:
        x, coefficients = split(z)
        agent_inputs = {
            b: {
                "coefficients": coefficients[b],
                "basis": basis.blocks[b],
                "params": block_params[b],
                "grid": grids[b],
            }
            for b in blocks
        }
        ns, outcomes, aggregate = evaluate_period(
            model, x, model_params, agent_inputs, reduced_node
        )
        policy = jnp.concatenate(
            [
                structure.kernels[b].policy(grids[b], outcomes[b].period).ravel()
                - _policy(basis.blocks[b], coefficients[b])
                for b in blocks
            ]
        )
        return ns, outcomes, aggregate, policy

    def policy_rows(z: Array) -> tuple[Array, Array]:
        rows = evaluate(z)[3]
        return rows, rows

    def aggregate_rows(z: Array) -> tuple[Array, Array]:
        rows = evaluate(z)[2]
        return rows, rows

    def step(z: Array, _: None) -> tuple[Array, None]:
        # forward mode for the many policy rows, reverse mode for the few
        # aggregate rows (they pass through the distribution's basis)
        J_p, policy = jax.jacfwd(policy_rows, has_aux=True)(z)
        J_a, aggregate = jax.jacrev(aggregate_rows, has_aux=True)(z)
        # least squares on the policy residuals, the aggregate residuals as
        # constraints: [J_p'J_p  J_a'; J_a  0] [dz; mu] = [-J_p'p; -a]
        n = z.shape[0]
        normal = J_p.T @ J_p
        normal = normal + 1e-12 * jnp.trace(normal) / n * jnp.eye(n)
        kkt = jnp.block([[normal, J_a.T], [J_a, jnp.zeros((J_a.shape[0],) * 2)]])
        rhs = jnp.concatenate([-J_p.T @ policy, -aggregate])
        return z + jnp.linalg.solve(kkt, rhs)[:n], None

    z, _ = jax.lax.scan(step, z0, None, length=steps)
    ns, outcomes, aggregate, policy = evaluate(z)
    distributions = {
        b: _polished(structure.kernels[b], grids[b], o.period, o.distribution, polish)
        for b, o in outcomes.items()
    }
    offsets = np.cumsum(
        [
            0,
            *[
                int(np.prod(structure.kernels[b].policy_shape(grids[b])))
                for b in blocks
            ],
        ]
    )
    true = jnp.asarray(True)  # noqa: FBT003
    return {
        "residuals": aggregate,
        "values": ns,
        "V": {b: o.backward for b, o in outcomes.items()},
        "choices": {b: o.period.choices for b, o in outcomes.items()},
        "D": distributions,
        "probabilities": {b: o.period.probabilities for b, o in outcomes.items()},
        "vfi_converged": dict.fromkeys(blocks, true),
        "distribution_converged": dict.fromkeys(blocks, true),
        "policy_residual": {
            b: jnp.max(jnp.abs(policy[offsets[i] : offsets[i + 1]]))
            for i, b in enumerate(blocks)
        },
        "n_iter": jnp.asarray(steps),
    }


def _polished(
    kernel: AgentKernel, grid: AgentGrid, period: AgentPeriod, D: Array, n: int
) -> Array:
    """n forward iterations of the distribution, each renormalized to mass one."""

    def step(D: Array, _: None) -> tuple[Array, None]:
        D = kernel.forward(grid, period, D)
        return D / D.sum(), None

    return jax.lax.scan(step, D, None, length=n)[0] if n else D


def _policy(basis: BlockSteadyStateBasis, coefficients: Array) -> Array:
    return basis.policy_mean + basis.policy @ coefficients


def reduced_node(block: str, kernel: AgentKernel) -> Callable[..., AgentOutcome]:
    """The block from its policy coefficients: the backward variable they
    imply, one period from it, and the adjoint-tested reduced distribution."""

    def node(**kwargs: Any) -> AgentOutcome:  # noqa: ANN401
        inputs = kwargs.pop(AGENT_INPUTS)[block]
        external = {**inputs["params"], **kwargs}
        grid, basis = inputs["grid"], inputs["basis"]
        policy = _policy(basis, inputs["coefficients"]).reshape(
            kernel.policy_shape(grid)
        )
        V = kernel.backward_from_policy(grid, external, policy)
        period = kernel.period(grid, external, V)
        D = _reduced_distribution(kernel, grid, period, basis)
        return AgentOutcome(
            period,
            kernel.aggregates(period, D, external),
            backward=V,
            distribution=D,
        )

    return node


def _reduced_distribution(
    kernel: AgentKernel,
    grid: AgentGrid,
    period: AgentPeriod,
    basis: BlockSteadyStateBasis,
) -> Array:
    """Psi g with Phi' (Lambda - I) Psi g = 0 and 1'Psi g = 1, of least norm."""
    Psi, Phi = basis.distribution, basis.adjoint
    applied = jax.vmap(
        lambda column: kernel.forward(grid, period, column.reshape(grid.shape)).ravel(),
        in_axes=1,
        out_axes=1,
    )(Psi)
    A = jnp.vstack([Phi.T @ (applied - Psi), Psi.sum(axis=0)[None]])
    rhs = jnp.zeros(A.shape[0]).at[-1].set(1.0)
    g = A.T @ jnp.linalg.solve(A @ A.T, rhs)
    return (Psi @ g).reshape(grid.shape)
