"""Bayesian estimation of the TFP process of the Krusell-Smith economy with
PyMC and sequential Monte Carlo (SMC) on the GPU.

    pixi run -e examples python examples/estimate_shocks.py

The data are 200 periods of capital, simulated from the model with TFP
persistence 0.8 and innovation standard deviation 0.01, plus measurement
error. We estimate the persistence, the standard deviation and the
measurement error.

pymamo solves the model once: the steady state and the sequence-space
solution, whose responses to paths of TFP do not depend on its process. Each
likelihood evaluation then only computes the TFP impulse for the drawn
parameters, the implied impulse response of capital, its autocovariances and
the Gaussian likelihood (`pymamo.estimation`). This JAX function enters the
PyMC model as a `Potential` through PyTensor's `wrap_jax`.

The sampler is BlackJAX's adaptive tempered SMC on the prior and likelihood
that PyMC compiles to JAX. Every step moves all particles at once, so the
likelihood is evaluated for all of them in one batched call on the GPU. The
particles are moved by random-walk Metropolis-Hastings, whose proposal
covariance is that of the particles, rescaled: no gradients are needed, as in
the random-walk estimation of SSJ.
"""

import argparse
import copy
import time

import arviz as az
import blackjax
import jax
import jax.numpy as jnp
import numpy as np
import pymc as pm
from blackjax.mcmc import random_walk
from blackjax.smc import extend_params, resampling
from blackjax.smc.tuning.from_particles import particles_covariance_matrix
from pymc_extras.inference.smc.sampling import (
    arviz_from_particles,
    blackjax_particles_from_pymc_population,
    get_jaxified_loglikelihood,
    get_jaxified_logprior,
    initialize_population,
)
from pytensor import wrap_jax

import krusell_smith
import pymamo
from pymamo.estimation import autocovariances, log_likelihood

PERIODS = 300  # T of the sequence space
OBSERVATIONS = 200
TRUTH = {"rho": 0.8, "sigma": 0.01}
MEASUREMENT_SHARE = 0.2
"""Standard deviation of the measurement error, relative to that of capital."""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--particles", type=int, default=2000)
    parser.add_argument("--mcmc-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    start = time.perf_counter()
    economy = krusell_smith.model()
    calibration = krusell_smith.params(TRUTH["rho"], TRUTH["sigma"])
    steady_state = economy.steady_state(calibration, initial_guess={"K": 3.0})
    system = economy.sequence_space(calibration, steady_state, periods=PERIODS)
    solution = pymamo.solve_sequence_space(system)
    capital = solution.var_names.index("next_K")
    print(f"Model solved in {time.perf_counter() - start:.1f} s on {jax.devices()[0]}.")

    def capital_response(rho, sigma):
        """Impulse response of capital to a unit TFP innovation, (T, 1, 1)."""
        draw = copy.deepcopy(calibration)
        draw["Z"] = {"rho": rho, "sigma": sigma, "mu": 0.0}
        impulses = economy.exogenous_impulses(draw, PERIODS)
        return solution.impulse_responses(impulses)[:, capital : capital + 1]

    data, sd_capital = simulate(capital_response, args.seed)

    def likelihood(rho, sigma, sigma_me):
        gamma = autocovariances(capital_response(rho, sigma), OBSERVATIONS)
        return log_likelihood(data, gamma, sigma_me[None])

    with pm.Model() as model:
        rho = pm.Beta("rho", alpha=2.0, beta=2.0)
        sigma = pm.InverseGamma("sigma", alpha=2.0, beta=0.01)
        sigma_me = pm.HalfNormal("sigma_me", sigma=sd_capital)
        pm.Potential("likelihood", wrap_jax(likelihood)(rho, sigma, sigma_me))

        sample = make_smc(model, args.particles, args.mcmc_steps)
        seconds = []
        for seed in (args.seed, args.seed + 1):  # the first call compiles
            start = time.perf_counter()
            particles, stages = sample(seed)
            seconds.append(time.perf_counter() - start)
        trace = arviz_from_particles(model, particles)

    print(
        f"\nSMC with {args.particles} particles: {stages} stages of "
        f"{args.mcmc_steps} random-walk steps in {seconds[1]:.1f} s "
        f"({seconds[0]:.1f} s on the first call, with compiling)."
    )
    summary = az.summary(
        trace, var_names=["rho", "sigma", "sigma_me"], kind="stats", round_to=4
    )
    print(summary.to_string())
    truth = TRUTH | {"sigma_me": MEASUREMENT_SHARE * sd_capital}
    print("\nTruth: " + ", ".join(f"{k} = {v:.4g}" for k, v in truth.items()))


def make_smc(model, n_particles, num_mcmc_steps):
    """Adaptive tempered SMC with random-walk Metropolis-Hastings moves on the
    model's unconstrained coordinates, compiled once: `sample(seed)` returns
    equally weighted posterior draws and the number of tempering stages."""
    logprior = get_jaxified_logprior(model)
    loglikelihood = get_jaxified_loglikelihood(model)
    move = random_walk.build_additive_step()

    def mcmc_step(rng_key, state, logdensity_fn, covariance):
        return move(rng_key, state, logdensity_fn, random_walk.normal(covariance))

    def proposal(particles):
        """The covariance of the particles, rescaled for a random walk."""
        rows = particles_covariance_matrix(particles)
        return extend_params({"covariance": 2.38**2 / rows.shape[0] * rows})

    @jax.jit
    def run(key, initial):
        sampler = blackjax.inner_kernel_tuning(
            smc_algorithm=blackjax.adaptive_tempered_smc,
            logprior_fn=logprior,
            loglikelihood_fn=loglikelihood,
            mcmc_step_fn=mcmc_step,
            mcmc_init_fn=random_walk.init,
            resampling_fn=resampling.systematic,
            # Before each stage, from the particles after the last one.
            mcmc_parameter_update_fn=lambda _key, state, _info: proposal(
                state.particles
            ),
            initial_parameter_value=proposal(initial),
            num_mcmc_steps=num_mcmc_steps,
            target_ess=0.5,
        )

        def not_done(carry):
            return carry[1].sampler_state.tempering_param < 1

        def step(carry):
            stages, state, key = carry
            key, subkey = jax.random.split(key)
            state, _ = sampler.step(subkey, state)
            return stages + 1, state, key

        key, final_key = jax.random.split(key)
        stages, state, _ = jax.lax.while_loop(
            not_done, step, (0, sampler.init(initial), key)
        )
        # The last step reweights the particles after moving them, so they are
        # a sample of the posterior only with their weights: resample by them.
        final = state.sampler_state
        index = resampling.systematic(final_key, final.weights, n_particles)
        return jax.tree.map(lambda p: p[index], final.particles), stages

    def sample(seed):
        rng = np.random.default_rng(seed)
        initial = blackjax_particles_from_pymc_population(
            model, initialize_population(model, n_particles, rng)
        )
        particles, stages = run(jax.random.key(seed), [jnp.asarray(p) for p in initial])
        jax.block_until_ready(particles)
        return particles, int(stages)

    return sample


def simulate(capital_response, seed):
    """OBSERVATIONS periods of capital (deviations from the steady state) from
    the moving average of its impulse response, plus measurement error."""
    rng = np.random.default_rng(seed)
    response = np.asarray(capital_response(TRUTH["rho"], TRUTH["sigma"]))[:, 0, 0]
    innovations = rng.standard_normal(PERIODS + OBSERVATIONS)
    # Each observation has a full history of PERIODS innovations.
    path = np.convolve(innovations, response)[PERIODS - 1 : PERIODS - 1 + OBSERVATIONS]
    sd_capital = float(np.sqrt(response @ response))
    noise = MEASUREMENT_SHARE * sd_capital * rng.standard_normal(OBSERVATIONS)
    return jnp.asarray((path + noise)[:, None]), sd_capital


if __name__ == "__main__":
    main()
