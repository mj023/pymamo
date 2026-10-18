"""Compare ways to compute the likelihood of the Krusell-Smith benchmark
economy (`small`) for a batch of parameter draws, value and gradient.

    pixi run -e cuda13 python benchmarks/likelihood.py --observables 1

The draws vary TFP's persistence and standard deviation and the measurement
error; the model is solved once (responses to TFP paths do not depend on its
process). Methods:

- `dense`: the dense Cholesky factorization, differentiated by JAX (as SSJ's
  likelihood, and `pymamo.estimation.log_likelihood`);
- `dense-vjp`: the same, with the gradient written by hand;
- `schur`: the exact likelihood by the generalized Schur algorithm;
- `whittle`: the debiased Whittle likelihood, an approximation.

Prints one JSON line per method: the time per batch of the value and of the
value with its gradient, and the largest errors against `dense`, in the
log-likelihood, in its differences across draws (what a sampler compares)
and in the gradient.
"""

import argparse
import copy
import json
import statistics
import time

import jax
import jax.numpy as jnp
import jax.scipy.linalg
import numpy as np
from jax import Array

import pymamo
from models import model, params
from pymamo import estimation

PERIODS = 300
OBSERVATIONS = 200


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--observables", type=int, choices=[1, 2], default=1)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    args = parser.parse_args()

    economy = model("egm", "small")
    calibration = params("small")
    steady_state = economy.steady_state(calibration, initial_guess={"K": 3.0})
    solution = pymamo.solve_sequence_space(
        economy.sequence_space(calibration, steady_state, periods=PERIODS)
    )
    names = ["next_K"] if args.observables == 1 else ["Z", "next_K"]
    observed = [solution.var_names.index(n) for n in names]

    def responses(rho, sigma):
        draw = copy.deepcopy(calibration)
        draw["Z"] = {"rho": rho, "sigma": sigma, "mu": 0.0}
        impulses = economy.exogenous_impulses(draw, PERIODS)
        return solution.impulse_responses(impulses)[:, observed]

    data, error_sd = simulate(responses)
    draws = jnp.stack(
        [
            jnp.linspace(0.6, 0.9, args.draws),
            jnp.linspace(0.007, 0.013, args.draws)[::-1],
            jnp.linspace(0.8, 1.2, args.draws),  # scales the measurement error
        ],
        axis=1,
    )

    def make(method):
        def likelihood(theta):
            gamma = estimation.autocovariances(
                responses(theta[0], theta[1]), OBSERVATIONS
            )
            return METHODS[method](data, gamma, (theta[2] * error_sd) ** 2)

        return likelihood

    reference = None
    for method in args.methods:
        likelihood = make(method)
        value = jax.jit(jax.vmap(likelihood))
        both = jax.jit(jax.vmap(jax.value_and_grad(likelihood)))
        values, value_s = timed(value, draws)
        (_, grads), both_s = timed(both, draws)
        values, grads = np.asarray(values), np.asarray(grads)
        row = {
            "observables": args.observables,
            "method": method,
            "draws": args.draws,
            "value_ms": round(value_s * 1e3, 2),
            "value_and_gradient_ms": round(both_s * 1e3, 2),
        }
        if reference is None:
            reference = values, grads
        else:
            ref_values, ref_grads = reference
            row |= {
                "error_value": float(np.abs(values - ref_values).max()),
                "error_differences": float(
                    np.abs((values - values[0]) - (ref_values - ref_values[0])).max()
                ),
                "range_of_values": float(np.ptp(ref_values)),
                "error_gradient": float(
                    (
                        np.abs(grads - ref_grads).max(axis=0)
                        / np.abs(ref_grads).max(axis=0)
                    ).max()
                ),
            }
        print(json.dumps(row), flush=True)


def simulate(responses):
    """Observations from the moving average at the calibration, with
    measurement error of 0.2 standard deviations of each variable."""
    rng = np.random.default_rng(0)
    m = np.asarray(responses(0.8, 0.01))[:, :, 0]  # (T, n_obs)
    innovations = rng.standard_normal(PERIODS + OBSERVATIONS)
    path = np.stack(
        [np.convolve(innovations, m[:, i]) for i in range(m.shape[1])], axis=1
    )[PERIODS - 1 : PERIODS - 1 + OBSERVATIONS]
    error_sd = 0.2 * np.sqrt((m**2).sum(axis=0))
    noise = error_sd * rng.standard_normal(path.shape)
    return jnp.asarray(path + noise), jnp.asarray(error_sd)


def timed(f, x):
    out = f(x)
    jax.block_until_ready(out)
    times = []
    for _ in range(5):
        start = time.perf_counter()
        out = f(x)
        jax.block_until_ready(out)
        times.append(time.perf_counter() - start)
    return out, statistics.median(times)


# ======================================================================================
# The candidates
# ======================================================================================


def covariance(data: Array, gamma: Array, variance: Array) -> Array:
    """The covariance of the stacked observations, (T_obs n_obs, T_obs n_obs)."""
    periods, n_obs = data.shape
    t = jnp.arange(periods)
    lag = t[:, None] - t[None, :]
    blocks = gamma[jnp.abs(lag)]
    blocks = jnp.where(
        (lag >= 0)[:, :, None, None], blocks, jnp.swapaxes(blocks, -1, -2)
    )
    covariance = jnp.moveaxis(blocks, 2, 1).reshape(periods * n_obs, -1)
    return covariance + jnp.diag(jnp.tile(variance, periods))


@jax.custom_vjp
def dense_vjp(data: Array, gamma: Array, variance: Array) -> Array:
    """The dense Cholesky likelihood with a hand-written gradient; `gamma` has
    shape (T_obs, n_obs, n_obs), `variance` holds the measurement-error
    variances."""
    return _dense_forward(data, gamma, variance)[0]


def _dense_forward(data: Array, gamma: Array, variance: Array) -> tuple:
    factor = jnp.linalg.cholesky(covariance(data, gamma, variance))
    alpha = jax.scipy.linalg.cho_solve((factor, True), data.ravel())
    value = -0.5 * (
        data.size * jnp.log(2 * jnp.pi)
        + 2 * jnp.log(jnp.diag(factor)).sum()
        + data.ravel() @ alpha
    )
    return value, (factor, alpha)


def _dense_fwd(data: Array, gamma: Array, variance: Array) -> tuple:
    value, (factor, alpha) = _dense_forward(data, gamma, variance)
    return value, (factor, alpha, data)


def _dense_bwd(residuals: tuple, cotangent: Array) -> tuple:
    """d log L / dV = (alpha alpha' - V^-1) / 2, summed over the entries of V
    that hold each Gamma_k (block (t, s) holds Gamma_(t-s) for t >= s and its
    transpose above the diagonal) and each measurement-error variance."""
    factor, alpha, data = residuals
    periods, n_obs = data.shape
    size = periods * n_obs
    inverse = jax.scipy.linalg.cho_solve((factor, True), jnp.eye(size))
    g = 0.5 * (jnp.outer(alpha, alpha) - inverse)
    blocks = g.reshape(periods, n_obs, periods, n_obs).transpose(0, 2, 1, 3)
    t = jnp.arange(periods)
    lag = t[:, None] - t[None, :]
    oriented = jnp.where(
        (lag >= 0)[:, :, None, None], blocks, jnp.swapaxes(blocks, -1, -2)
    )
    d_gamma = jnp.zeros((periods, n_obs, n_obs)).at[jnp.abs(lag)].add(oriented)
    d_variance = jnp.diag(g).reshape(periods, n_obs).sum(axis=0)
    d_data = -alpha.reshape(periods, n_obs)
    return cotangent * d_data, cotangent * d_gamma, cotangent * d_variance


dense_vjp.defvjp(_dense_fwd, _dense_bwd)


def schur(data: Array, gamma: Array, variance: Array) -> Array:
    """The exact likelihood by the generalized Schur algorithm (Kailath and
    Sayed 1995): the Cholesky factor of the block-Toeplitz covariance V, one
    block column per period, from its generator V - Z V Z' = x x' - y y'
    (Z shifts by one block), in O(T_obs^2 n_obs^3). Each step makes y's first
    block zero by a block hyperbolic rotation; x's first block d is then the
    diagonal block of the factor (d d' is the covariance of the one-step
    prediction error), x the factor's column. The log determinant and the
    forward substitution for the quadratic form accumulate along the way."""
    periods, n_obs = data.shape
    column = gamma.at[0].add(jnp.diag(variance))  # first block column of V
    first = jnp.linalg.cholesky(column[0])
    # u_t = column_t first^-T, so that u u' reproduces the first block column.
    u = jax.scipy.linalg.solve_triangular(
        first, column.reshape(-1, n_obs).T, lower=True
    )
    x = u.T.reshape(periods, n_obs, n_obs)
    y = x.at[0].set(0.0)
    eye = jnp.eye(n_obs)

    def inverse_root(m: Array) -> Array:
        """P with P P' = m^-1, for symmetric positive definite m."""
        c = jnp.linalg.cholesky(m)
        return jax.scipy.linalg.solve_triangular(c, eye, lower=True).T

    def rotate(carry: tuple, _: None) -> tuple:
        x, y, r, logdet, quadratic = carry
        k = jnp.linalg.solve(x[0], y[0])  # makes y's first block zero
        p = inverse_root(eye - k @ k.T)
        q = inverse_root(eye - k.T @ k)
        x, y = (x - y @ k.T) @ p, (y - x @ k) @ q
        d = x[0]
        w = jnp.linalg.solve(d, r[0])
        logdet = logdet + jnp.linalg.slogdet(d)[1]
        quadratic = quadratic + w @ w
        r = r - x @ w
        # The Schur complement's generator: x unshifted, y and r one block up.
        y = jnp.roll(y, -1, axis=0).at[-1].set(0.0)
        r = jnp.roll(r, -1, axis=0).at[-1].set(0.0)
        return (x, y, r, logdet, quadratic), None

    zero = jnp.zeros((), data.dtype)
    (_, _, _, logdet, quadratic), _ = jax.lax.scan(
        rotate, (x, y, data, zero, zero), None, length=periods
    )
    return -0.5 * (data.size * jnp.log(2 * jnp.pi) + 2 * logdet + quadratic)


def whittle(data: Array, gamma: Array, variance: Array) -> Array:
    """The debiased Whittle likelihood (Sykulski et al. 2019): at the Fourier
    frequencies, the periodogram's expectation (the autocovariances weighted
    by 1 - |k| / T_obs and transformed) replaces the spectral density in
    Whittle's approximation, sum_j log det f_j + d_j* f_j^-1 d_j / T_obs."""
    periods = data.shape[0]
    column = gamma.at[0].add(jnp.diag(variance))
    weights = 1 - jnp.arange(periods) / periods
    a = jnp.fft.fft(weights[:, None, None] * column, axis=0)
    expected = a + jnp.conj(jnp.swapaxes(a, 1, 2)) - column[0]
    d = jnp.fft.fft(data, axis=0)
    logdet = jnp.linalg.slogdet(expected)[1].sum()
    quadratic = (
        jnp.real(
            jnp.einsum(
                "fi,fi->", jnp.conj(d), jnp.linalg.solve(expected, d[..., None])[..., 0]
            )
        )
        / periods
    )
    return -0.5 * (data.size * jnp.log(2 * jnp.pi) + logdet + quadratic)


METHODS = {
    "dense": lambda data, gamma, variance: estimation.log_likelihood(
        data, gamma, jnp.sqrt(variance)
    ),
    "dense-vjp": dense_vjp,
    "schur": schur,
    "whittle": whittle,
}


if __name__ == "__main__":
    main()
