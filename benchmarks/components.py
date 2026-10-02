"""Time the parts of one household evaluation at fixed prices.

    pixi run -e cuda13 python benchmarks/components.py --solver egm --size hd

- step: one backward step (Bellman update for grid search, EGM step);
- backward cold / warm: the household's backward solve from the default start,
  and from the solution at 1% lower interest rate;
- distribution: the stationary distribution, warm-started likewise;
- evaluation with Jacobian: aggregate savings and their derivative with respect
  to r, warm-started, as one Newton step of the steady state needs.

With --dtype float32 only the step is timed (the solves need float64), which
shows how much of a step is double-precision arithmetic.
"""

import argparse
import json
import time

import jax

import pymamo  # noqa: F401  (enables float64, which --dtype float32 undoes)

parser = argparse.ArgumentParser()
parser.add_argument("--solver", choices=["egm", "grid-search"], default="egm")
parser.add_argument("--size", choices=["small", "hd"], default="small")
parser.add_argument(
    "--inverse", choices=["closed-form", "numeric"], default="closed-form"
)
parser.add_argument("--dtype", choices=["float64", "float32"], default="float64")
args = parser.parse_args()
if args.dtype == "float32":
    jax.config.update("jax_enable_x64", False)  # noqa: FBT003

import jax.numpy as jnp  # noqa: E402

from models import model, params  # noqa: E402

R, W = 0.01, 0.89
"""SSJ's steady-state prices."""


def timed(fn, *args, n=5):
    jax.block_until_ready(fn(*args))
    start = time.perf_counter()
    for _ in range(n):
        out = fn(*args)
    jax.block_until_ready(out)
    return round(1e3 * (time.perf_counter() - start) / n, 3)


def main() -> None:
    economy = model(
        args.solver, args.size, closed_form_inverse=args.inverse == "closed-form"
    )
    kernel = economy._structure.kernels["households"]  # noqa: SLF001
    _, block_params = economy._structure.params.resolve(params(args.size))  # noqa: SLF001
    block_params = block_params["households"]
    grid = kernel.build_grid(block_params)

    def external(r):
        return {**block_params, "r": r, "w": W}

    result = {"solver": args.solver, "size": args.size, "dtype": args.dtype}
    result["step_ms"] = timed(*_step(kernel, grid, external(R)))
    if args.dtype == "float32":
        print(json.dumps(result))
        return

    def backward(r, start):
        return kernel.solve_backward(grid, external(r), start, tol=1e-12)[0]

    def distribution(r, backward_start, start):
        period = kernel.period(grid, external(r), backward(r, backward_start))
        return kernel.stationary_distribution(
            grid, period, start, tol=1e-14, max_iter=1_000_000
        )[0]

    def savings(r, backward_start, start):
        period = kernel.period(grid, external(r), backward(r, backward_start))
        D = kernel.stationary_distribution(
            grid, period, start, tol=1e-14, max_iter=1_000_000
        )[0]
        return kernel.aggregates(period, D, external(r))["A"]

    cold = kernel.initial_backward(grid)
    uniform = jnp.full(grid.shape, 1 / (grid.shape[0] * grid.shape[1]))
    solved = jax.jit(backward)(R, cold)
    D = jax.jit(distribution)(R, solved, uniform)
    r_new = 1.01 * R
    result["backward_cold_ms"] = timed(jax.jit(backward), r_new, cold)
    result["backward_warm_ms"] = timed(jax.jit(backward), r_new, solved)
    period = jax.jit(
        lambda: kernel.period(grid, external(r_new), backward(r_new, solved))
    )()

    def stationary(start):
        return kernel.stationary_distribution(
            grid, period, start, tol=1e-14, max_iter=1_000_000
        )[0]

    result["distribution_uniform_start_ms"] = timed(jax.jit(stationary), uniform)
    result["distribution_warm_ms"] = timed(jax.jit(stationary), D)
    result["evaluation_ms"] = timed(jax.jit(savings), r_new, solved, D)
    result["evaluation_with_jacobian_ms"] = timed(
        jax.jit(jax.jacfwd(savings)), r_new, solved, D
    )
    print(json.dumps(result))


def _step(kernel, grid, external):
    """The backward step as a function of the backward variable, and a start."""
    if args.solver == "egm":
        prepared = kernel._prepare(grid, external)  # noqa: SLF001
        start = kernel._marginal_value(  # noqa: SLF001
            grid, external, prepared, 0.5 * prepared.resources
        )
        return jax.jit(lambda Va: kernel._step(grid, external, Va, prepared)[0]), start  # noqa: SLF001
    prepared = kernel.prepare(grid, external)
    scale = kernel.taste_shock_scale(external)
    return (
        jax.jit(lambda V: kernel.bellman(grid, prepared, V, scale=scale)[0]),
        jnp.zeros(grid.shape),
    )


if __name__ == "__main__":
    main()
