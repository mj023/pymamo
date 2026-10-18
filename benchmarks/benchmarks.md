# Benchmarks

How fast pymamo computes the steady state of a heterogeneous-agent model, its
linearized dynamics, in the state space (reduced) and in the sequence space,
its nonlinear perfect-foresight responses and the likelihood over parameter
draws, and how accurate they are. Steady state and sequence-space Jacobians
are compared with the Sequence-Space Jacobian (SSJ) toolkit of Auclert,
Bardóczy, Rognlie and Straub (2021, *Econometrica*). Analysis, the
history of the speed-ups and open ideas are in [notes.md](notes.md).

## Setup

**Economy.** The Krusell-Smith model of the SSJ paper, calibrated as in their
Table B.1 (`models.py`):

- log utility, zero borrowing limit;
- AR(1) log income with persistence 0.966 and cross-sectional standard deviation
  0.5 (Rouwenhorst);
- SSJ's asset grid up to 200, equidistant in log(a + 0.25);
- aggregate TFP follows an AR(1) process with persistence 0.8 (for the
  linearization).

SSJ calibrates β and TFP so that r = 0.01 and Y = 1. We take their calibrated
values (β = 0.98195, Z = 0.88165) as parameters, so the steady state must have
K = αY/(r + δ) = 3.142857.

| Model | Asset points | Income states | Grid states | Variables of the full linear system |
|---|---|---|---|---|
| `100x7` | 100 | 7 | 700 | 1,401 |
| `200x7` | 200 | 7 | 1,400 | 2,801 |
| `small` | 500 | 7 | 3,500 | 7,001 |
| `hd` (high-dimensional) | 5,000 | 50 | 250,000 | 500,001 |

`small` and `hd` are the SSJ paper's two versions. On `100x7` and `200x7` the
full linear system still fits on the GPU, so reductions can be compared with
it.

**Machine.** All pymamo timings are on the GPU, in float64:

- NVIDIA GeForce RTX 3050 with 8 GB, a consumer Ampere card whose float64 rate
  is 1/64 of its float32 rate;
- driver 595.91.07, CUDA 13;
- JAX 0.11.2;
- Intel i5-12400 host.

**Running.**

```console
$ pixi run -e cuda13 benchmarks [--only steady-state|linearization|perfect-foresight|estimation]
$ pixi run -e cuda13 python benchmarks/steady_state.py --solver egm --size hd
$ pixi run -e cuda13 python benchmarks/linearization.py --size hd --method bpod --chunk-size 32
$ pixi run -e cuda13 python benchmarks/linearization.py --size hd --method sequence-space
$ pixi run -e cuda13 python benchmarks/accuracy.py --size 200x7
$ pixi run -e cuda13 python benchmarks/perfect_foresight.py --size hd
$ pixi run -e cuda13 python benchmarks/estimation.py --size small --batches 1 4 16
$ pixi run -e cuda13 python benchmarks/likelihood.py --observables 1
```

Every timing runs in its own process, so that its first call includes
compiling.

## Steady state

**What is timed.** One call of `Model.steady_state`, from the guess K = 3.0
until the aggregate residual is below 1e-9. In each evaluation:

- households are solved to a tolerance of 1e-12 (value function or marginal
  value);
- the distribution is solved to a tolerance of 1e-14.

These tolerances are stricter than SSJ's 1e-8 and 1e-10. "Compiled" is the
median of three calls after the first; the first call also compiles the
solver, once per model.

**Solvers.**

- `egm`: the endogenous grid method, which is exactly SSJ's household
  algorithm. The inverse of marginal utility is either the closed form
  (u′)⁻¹(m) = 1/m, as SSJ hard-codes it, or found numerically from `utility`
  alone.
- `grid-search`: savings chosen on the 500-point asset grid, with
  extreme-value taste shocks of scale 0.01. The taste shocks change the model,
  so its K differs from SSJ's. Grid search on `hd` would evaluate 5,000 choices
  at 250,000 states per Bellman step, which is infeasible.

**SSJ reference.** The paper's Table 1, measured on an i7-10750H laptop CPU:
0.42 s (`small`) and 52.08 s (`hd`).

### Results

| Solver | Model | (u′)⁻¹ | First call | Compiled | Newton steps | K − K_SSJ | SSJ (paper) |
|---|---|---|---|---|---|---|---|
| grid-search | small | – | 8.14 s | 1.06 s | 4 | −2.2e−01 | 0.42 s |
| egm | small | numeric | 10.43 s | 0.64 s | 4 | −1.4e−08 | 0.42 s |
| egm | small | closed-form | 9.69 s | **0.47 s** | 4 | −1.4e−08 | 0.42 s |
| egm | hd | numeric | 26.27 s | 10.95 s | 4 | 9.2e−03 | 52.08 s |
| egm | hd | closed-form | 21.79 s | **7.32 s** | 4 | 9.2e−03 | 52.08 s |

- EGM reproduces SSJ's steady state: K agrees to 1.4e−8, within SSJ's own
  tolerance on the marginal value. On `hd`, K differs from 3.142857 because β
  and Z are SSJ's values for 7 income states.
- Once compiled, pymamo takes 12% longer than SSJ's paper time on `small` and
  about a seventh of it on `hd`.
- Scatter-adds on the GPU are not deterministic, so a final residual just
  above 1e-9 can occasionally cost one more Newton step (one `hd` run took 5
  steps and 8.5 s).

## Linearization

**What is timed.** At the steady state (closed-form (u′)⁻¹), in the state
space, three stages:

1. `Model.reduce`: the reduced bases of the household block (skipped for the
   full system);
2. `Model.linearize`: the Jacobians of the (reduced) residuals, in chunks of
   64 columns (32 on `hd`);
3. `pymamo.solve`: the state-space solution (cyclic reduction and Newton).

In the sequence space, with T = 300 periods as in the SSJ paper, two stages,
shown in the columns "Linearize" and "Solve":

1. `Model.sequence_space`: the sequence-space Jacobians of the aggregate rows,
   with the household block eliminated (fake-news algorithm);
2. `pymamo.solve_sequence_space`: the responses of the aggregates to TFP
   innovations in each of the 300 periods, announced at period 0, from the
   stacked system of 600 equations, and the winding number (determinacy).

Each stage is timed on the first call, which includes compiling, and on a
second call with everything compiled.

**Reductions.**

- `BL`: `pymamo.BayerLuetticke()` with its defaults, the method of Bayer and
  Luetticke (2020): DCT coefficients of the log marginal value, and a fixed
  copula with a moving asset marginal.
- `BPOD tol`: `pymamo.BPOD(tol=...)`, a projection of the marginal value on its
  impulse responses and a balanced truncation of the distribution, with
  directions dropped below `tol` times the largest singular value.

The sequence space is not a reduction: up to the truncation at T it is exact,
but gives only the aggregates.

**Accuracy.** The impulse responses of capital, the marginal value and the
distribution over 300 periods after a TFP innovation, expanded back to the
grid. The error is the largest absolute difference from the reference over
all periods and grid cells, relative to the largest absolute response. On
`100x7` and `200x7` the reference is the full linear system's solution
(`accuracy.py`); on `small` and `hd`, where the full system does not fit, it
is the sequence space, for capital only.

### Accuracy against the full solution

| Model | Method | Variables (full) | Error K | Error Va | Error distribution |
|---|---|---|---|---|---|
| 100x7 | Sequence space | 600 (1,401) | 4.8e−09 | – | – |
| 100x7 | BL | 414 (1,401) | 1.2e−02 | 1.3e−02 | 2.9e−01 |
| 100x7 | BPOD 1e−4 | 51 (1,401) | 1.2e−04 | 1.0e−05 | 1.5e−01 |
| 100x7 | BPOD 1e−6 | 92 (1,401) | 9.7e−07 | 8.2e−08 | 9.7e−02 |
| 100x7 | BPOD 1e−8 | 131 (1,401) | 1.2e−08 | 1.0e−09 | 6.1e−02 |
| 200x7 | Sequence space | 600 (2,801) | 3.8e−09 | – | – |
| 200x7 | BL | 671 (2,801) | 9.9e−03 | 2.4e−02 | 2.1e−01 |
| 200x7 | BPOD 1e−4 | 60 (2,801) | 1.2e−04 | 1.1e−05 | 3.0e−01 |
| 200x7 | BPOD 1e−6 | 113 (2,801) | 9.2e−07 | 7.8e−08 | 1.7e−01 |
| 200x7 | BPOD 1e−8 | 172 (2,801) | 6.4e−08 | 5.4e−09 | 1.4e−01 |

For the sequence space, "Variables" counts the stacked unknowns: 2 aggregates
in 300 periods.

- The sequence space reproduces the full solution to about 5e−9 over all 300
  periods, including those near T.
- BPOD's error in the aggregates follows its tolerance, except at 1e−8 on
  `200x7`, where it stays near 1e−7 (6.4e−8 in this run).
- BPOD keeps the directions of the distribution that the aggregates respond
  to, not every cell, so the distribution's own response is reproduced less
  closely. BL's fixed copula leaves an error of about 1% in capital whatever
  its size.

### Timings on the SSJ models

| Model | Method | Variables | Reduce | Linearize | Solve | Error K (vs. sequence space) |
|---|---|---|---|---|---|---|
| small | Sequence space | 600 | – | 6.3 / 0.06 s | 0.29 / 0.013 s | – |
| small | BL | 996 | 14.0 / 0.1 s | 6.9 / 0.3 s | 11.3 / 2.8 s | 9.5e−03 |
| small | BPOD 1e−4 | 67 | 17.1 / 0.9 s | 5.0 / 0.0 s | 7.6 / 0.0 s | 1.2e−04 |
| small | BPOD 1e−6 | 135 | 19.4 / 1.6 s | 5.0 / 0.0 s | 8.3 / 0.0 s | 1.4e−06 |
| small | BPOD 1e−7 | 171 | 21.6 / 2.4 s | 5.4 / 0.0 s | 8.5 / 0.0 s | 1.4e−07 |
| hd | Sequence space | 600 | – | 13.5 / 2.0 s | 0.26 / 0.011 s | – |
| hd | BPOD 1e−4 | 69 | 44.3 / 18.0 s | 4.7 / 0.4 s | 7.1 / 0.0 s | 3.6e−05 |
| hd | BPOD 1e−6 | 137 | 50.7 / 23.0 s | 5.9 / 1.0 s | 8.0 / 0.0 s | 1.6e−07 |
| hd | BPOD 1e−7 | 181 | 58.0 / 27.7 s | 7.0 / 1.3 s | 7.2 / 0.0 s | 1.2e−06 |

Times are first call / compiled call; "0.0 s" is below 0.05 s.

- The full system of `small` (7,001 variables) and `hd` (about 500,000) does not
  fit in the GPU's 8 GB; reduced, both solve.
- Compiled, the sequence space computes the impulse responses of `small` in
  0.07 s and of `hd` in 2.0 s. BPOD at its default tolerance (1e−6) takes 1.7 s
  and 24 s, almost all of it the reduction, and is accurate to about 1e−6.
- On `hd`, BPOD at 1e−7 is less accurate than at 1e−6.

### Sequence space against SSJ

SSJ's times from Table 1 of the paper (i7-10750H laptop CPU, T = 300), against
pymamo's compiled calls:

| Model | Household Jacobians: SSJ | `sequence_space`: pymamo | All impulse responses (G): SSJ | `solve_sequence_space`: pymamo |
|---|---|---|---|---|
| small | 0.09 s | 0.06 s | 0.0033 s | 0.013 s |
| hd | 10.47 s | 2.0 s | 0.0033 s | 0.011 s |

- pymamo's Jacobians include all aggregate rows' dependence on every
  aggregate variable (2 × 2 blocks of 300 × 300); SSJ's are the household
  block's outputs with respect to its inputs.
- `solve_sequence_space` gives the responses to innovations at every date, as
  SSJ's G, and checks determinacy. On a 600 × 600 system it is bound by the
  GPU's latency, not its arithmetic.

## Perfect foresight

**What is timed.** One call of `Model.perfect_foresight`: the nonlinear
response to a 1% TFP shock (an innovation of one standard deviation),
announced at period 0, over T = 300 periods, until every aggregate row is
below 1e−8, as in the SSJ paper. The quasi-Newton steps use the
sequence-space Jacobian, computed beforehand and not timed (see above).
"Compiled" is the median of three calls after the first.

**SSJ reference.** The paper's Table 1, "Nonlinear impulse responses", for
the same shock: 0.32 s (`small`) and 27.85 s (`hd`).

### Results

| Model | First call | Compiled | Quasi-Newton steps | SSJ (paper) |
|---|---|---|---|---|
| small | 1.83 s | 0.92 s | 3 | 0.32 s |
| hd | 6.24 s | **5.28 s** | 3 | 27.85 s |

- Each step evaluates the aggregate rows along the path: the households
  backward over 301 periods, the distribution forward over 300. Four
  evaluations take 2,400 sequential residual calls.
- On `small`, a residual call takes about 0.4 ms, mostly latency, and pymamo
  is about three times slower than SSJ's paper time; on `hd` about five times
  faster.

## Estimation

**What is timed.** Likelihood evaluations over draws of the discount factor
(±0.2% around the calibration), batched with `vmap` over the pure function
from `Model.sequence_space_function`. Each draw solves its steady state
(starting from the calibrated one), computes the sequence-space Jacobian
(T = 300), solves the stacked system and evaluates the Gaussian likelihood of
200 periods of capital and TFP. "Compiled" is the median of three calls
after the first.

### Results

| Model | Batch | First call | Compiled, per batch | Per draw |
|---|---|---|---|---|
| small | 1 | 15.7 s | 0.52 s | 0.52 s |
| small | 4 | 15.6 s | 1.04 s | **0.26 s** |
| small | 16 | 20.6 s | 5.65 s | 0.35 s |

- Four draws in a batch cost about as much as one. Larger batches are slower
  per draw: every steady-state loop runs until its slowest draw has
  converged.
- `hd` is not measured: each draw needs about 600 MB for the expectation
  vectors.

## Likelihood

**What is timed.** The Gaussian likelihood of 200 periods for 1,000 draws of
TFP's persistence and standard deviation and the measurement error, batched
with `vmap` on `small` (the model is solved once): the value, and the value
with its gradient. Observables: capital, or TFP and capital.
"Error" is the largest error, against the dense Cholesky factorization, in
the differences of the log-likelihood across draws.

**Methods.** `dense`: the dense Cholesky factorization, differentiated by JAX
(`pymamo.estimation.log_likelihood`, as SSJ); `dense-vjp`: the same with the
gradient written by hand; `schur`: the generalized Schur algorithm for the
block-Toeplitz covariance; `whittle`: the debiased Whittle approximation.

### Results

| Method | 1 observable | 2 observables | Error |
|---|---|---|---|
| dense | 67 / 540 ms | 306 / 3,330 ms | – |
| dense-vjp | 72 / 411 ms | 332 / 2,300 ms | 6e−14 |
| schur | 47 / 163 ms | – (gradient out of memory) | 3e−12 |
| whittle | 6 / 12 ms | – | 2.1 (range of values 4.2) |

Times are value / value with gradient.
