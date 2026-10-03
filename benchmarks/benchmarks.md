# Benchmarks

How fast pymamo computes the steady state of a heterogeneous-agent model and
its linearized dynamics, and how accurate the reduced linearizations are. The
steady state is compared with the Sequence-Space Jacobian (SSJ) toolkit of
Auclert, Bardóczy, Rognlie and Straub (2021, *Econometrica*). Analysis, the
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
$ pixi run -e cuda13 benchmarks [--only steady-state|linearization]
$ pixi run -e cuda13 python benchmarks/steady_state.py --solver egm --size hd
$ pixi run -e cuda13 python benchmarks/linearization.py --size hd --method bpod --chunk-size 32
$ pixi run -e cuda13 python benchmarks/accuracy.py --size 200x7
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

**What is timed.** At the steady state (closed-form (u′)⁻¹), three stages:

1. `Model.reduce`: the reduced bases of the household block (skipped for the
   full system);
2. `Model.linearize`: the Jacobians of the (reduced) residuals, in chunks of
   64 columns (32 on `hd`);
3. `pymamo.solve`: the state-space solution (cyclic reduction and Newton).

Each stage is timed on the first call, which includes compiling, and on a
second call with everything compiled.

**Reductions.**

- `BL`: `pymamo.BayerLuetticke()` with its defaults, the method of Bayer and
  Luetticke (2020): DCT coefficients of the log marginal value, and a fixed
  copula with a moving asset marginal.
- `BPOD tol`: `pymamo.BPOD(tol=...)`, a projection of the marginal value on its
  impulse responses and a balanced truncation of the distribution, with
  directions dropped below `tol` times the largest singular value.

**Accuracy.** The impulse responses of capital, the marginal value and the
distribution over 300 periods after a TFP innovation, expanded back to the
grid. The error is the largest absolute difference from the reference over
all periods and grid cells, relative to the largest absolute response. On
`100x7` and `200x7` the reference is the full linear system's solution
(`accuracy.py`); on `small` and `hd`, where the full system does not fit, it
is the tightest BPOD.

### Accuracy against the full solution

| Model | Method | Variables (full) | Error K | Error Va | Error distribution |
|---|---|---|---|---|---|
| 100x7 | BL | 414 (1,401) | 1.2e−02 | 1.3e−02 | 2.9e−01 |
| 100x7 | BPOD 1e−4 | 51 (1,401) | 1.2e−04 | 1.0e−05 | 1.5e−01 |
| 100x7 | BPOD 1e−6 | 92 (1,401) | 9.7e−07 | 8.2e−08 | 9.7e−02 |
| 100x7 | BPOD 1e−8 | 131 (1,401) | 2.0e−08 | 1.7e−09 | 6.1e−02 |
| 200x7 | BL | 671 (2,801) | 9.9e−03 | 2.4e−02 | 2.1e−01 |
| 200x7 | BPOD 1e−4 | 60 (2,801) | 1.2e−04 | 1.1e−05 | 3.0e−01 |
| 200x7 | BPOD 1e−6 | 113 (2,801) | 9.2e−07 | 7.8e−08 | 1.7e−01 |
| 200x7 | BPOD 1e−8 | 172 (2,801) | 2.3e−07 | 2.0e−08 | 1.4e−01 |

- BPOD's error in the aggregates follows its tolerance, except at 1e−8 on
  `200x7`, where it stays at 2.3e−7.
- BPOD keeps the directions of the distribution that the aggregates respond
  to, not every cell, so the distribution's own response is reproduced less
  closely. BL's fixed copula leaves an error of about 1% in capital whatever
  its size.

### Timings on the SSJ models

| Model | Method | Variables | Reduce | Linearize | Solve | Error K (vs. tightest BPOD) |
|---|---|---|---|---|---|---|
| small | BL | 996 | 12.8 / 0.1 s | 6.8 / 0.3 s | 10.2 / 2.6 s | 9.5e−03 |
| small | BPOD 1e−4 | 67 | 16.1 / 0.8 s | 5.2 / 0.0 s | 7.3 / 0.0 s | 1.2e−04 |
| small | BPOD 1e−6 | 135 | 18.0 / 1.5 s | 5.0 / 0.0 s | 7.7 / 0.0 s | 1.4e−06 |
| small | BPOD 1e−7 | 171 | 19.4 / 2.2 s | 5.3 / 0.0 s | 7.1 / 0.0 s | – |
| hd | BPOD 1e−4 | 69 | 43.1 / 17.9 s | 5.0 / 0.5 s | 7.4 / 0.0 s | 3.6e−05 |
| hd | BPOD 1e−6 | 137 | 49.2 / 22.3 s | 6.5 / 0.9 s | 7.7 / 0.0 s | 3.6e−07 |
| hd | BPOD 1e−7 | 181 | 56.5 / 26.7 s | 7.1 / 1.2 s | 7.4 / 0.0 s | – |

Times are first call / compiled call; "0.0 s" is below 0.05 s.

- The full system of `small` (7,001 variables) and `hd` (about 500,000) does not
  fit in the GPU's 8 GB; reduced, both solve.
- Compiled, `small` reduces, linearizes and solves in 1.5 s with BPOD at its
  default tolerance (1e−6); `hd` in 23 s, almost all of it the reduction.
