"""Likelihood of aggregate time series from the sequence-space solution.

With innovations i.i.d. standard normal, the aggregate variables follow the
moving average of their impulse responses M_j (truncated at T),

    y_t = sum_j M_j eps_{t-j},

so the observed series are Gaussian with autocovariances
Gamma_k = E[y_{t+k} y_t'] = sum_j M_{j+k} M_j'. As in Auclert, Bardóczy,
Rognlie and Straub (2021, Section 5), these follow from the impulse responses
by FFT, and the likelihood of T_obs observations from the Cholesky
factorization of their covariance, a block-Toeplitz matrix of size
T_obs * n_obs. Everything here is a pure JAX function, so it can be compiled,
batched over parameter draws with `vmap` and differentiated.

    impulses = model.exogenous_impulses(params, solution.periods)
    responses = solution.impulse_responses(impulses)[:, observed]
    gamma = autocovariances(responses, len(data))
    log_likelihood(data, gamma, measurement_error)

"""

import jax.numpy as jnp
import jax.scipy.linalg
from jax import Array


def autocovariances(responses: Array, lags: int) -> Array:
    """Gamma_k for k = 0 .. lags-1, shape (lags, n_obs, n_obs).

    Args:
        responses: Shape (T, n_obs, n_eps): the impulse responses of the
            observed variables to unit innovations, e.g. from
            `SequenceSpaceSolution.impulse_responses`.
        lags: At most T.

    """
    periods = responses.shape[0]
    # Padding to 2T makes the circular correlation of the FFT a linear one.
    spectrum = jnp.fft.rfft(responses, n=2 * periods, axis=0)
    cross = jnp.einsum("fie,fje->fij", spectrum, jnp.conj(spectrum))
    return jnp.fft.irfft(cross, n=2 * periods, axis=0)[:lags]


def log_likelihood(
    data: Array, autocovariances: Array, measurement_error: Array | None = None
) -> Array:
    """Gaussian log-likelihood of the observations.

    Args:
        data: Shape (T_obs, n_obs): deviations of the observed variables from
            their steady state.
        autocovariances: Shape (L, n_obs, n_obs) with L >= T_obs, from
            `autocovariances`.
        measurement_error: Shape (n_obs,): standard deviations of independent
            measurement errors. Default: none.

    """
    periods, n_obs = data.shape
    gamma = autocovariances[:periods]
    t = jnp.arange(periods)
    lag = t[:, None] - t[None, :]  # Cov(y_t, y_s) = Gamma_(t-s) for t >= s
    blocks = gamma[jnp.abs(lag)]  # (T_obs, T_obs, n_obs, n_obs)
    blocks = jnp.where(
        (lag >= 0)[:, :, None, None], blocks, jnp.swapaxes(blocks, -1, -2)
    )
    covariance = jnp.moveaxis(blocks, 2, 1).reshape(periods * n_obs, -1)
    if measurement_error is not None:
        variance = jnp.tile(jnp.asarray(measurement_error) ** 2, periods)
        covariance = covariance + jnp.diag(variance)
    factor = jnp.linalg.cholesky(covariance)
    whitened = jax.scipy.linalg.solve_triangular(factor, data.ravel(), lower=True)
    return -0.5 * (
        data.size * jnp.log(2 * jnp.pi)
        + 2 * jnp.log(jnp.diag(factor)).sum()
        + whitened @ whitened
    )
