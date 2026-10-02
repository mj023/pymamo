# Benchmarks

How fast pymamo solves the steady state of a heterogeneous-agent model, compared
with the Sequence-Space Jacobian (SSJ) toolkit of Auclert, Bardóczy, Rognlie and
Straub (2021, *Econometrica*), and how we got there.

## Setup

**Economy.** The Krusell-Smith model of the SSJ paper, calibrated as in their
Table B.1 (`models.py`):

- log utility, zero borrowing limit;
- AR(1) log income with persistence 0.966 and cross-sectional standard deviation
  0.5 (Rouwenhorst);
- SSJ's asset grid up to 200, equidistant in log(a + 0.25).

There are two sizes:

| Model | Asset points | Income states | States |
|---|---|---|---|
| `small` | 500 | 7 | 3,500 |
| `hd` (high-dimensional) | 5,000 | 50 | 250,000 |

SSJ calibrates β and TFP so that r = 0.01 and Y = 1. We take their calibrated
values (β = 0.98195, Z = 0.88165) as parameters, so the steady state must have
K = αY/(r + δ) = 3.142857.

**What is timed.** One call of `Model.steady_state`, from the guess K = 3.0
until the aggregate residual is below 1e-9. In each evaluation:

- households are solved to a tolerance of 1e-12 (value function or marginal
  value);
- the distribution is solved to a tolerance of 1e-14.

These tolerances are stricter than SSJ's 1e-8 and 1e-10.

"Compiled" is the median of three calls after the first. The first call also
compiles the solver, once per model.

**Solvers.**

- `egm`: the endogenous grid method, which is exactly SSJ's household
  algorithm. The inverse of marginal utility is either the closed form
  (u′)⁻¹(m) = 1/m, as SSJ hard-codes it, or found numerically from `utility`
  alone.
- `grid-search`: savings chosen on the 500-point asset grid, with
  extreme-value taste shocks of scale 0.01. The taste shocks change the model,
  so its K differs from SSJ's. Grid search on `hd` would evaluate 5,000 choices
  at 250,000 states per Bellman step, which is infeasible.

**Machine.** All pymamo timings are on the GPU, in float64:

- NVIDIA GeForce RTX 3050 with 8 GB, a consumer Ampere card whose float64 rate
  is 1/64 of its float32 rate;
- driver 595.91.07, CUDA 13;
- JAX 0.11.2;
- Intel i5-12400 host.

The SSJ reference is the paper's Table 1, measured on an i7-10750H laptop CPU:
0.42 s (`small`) and 52.08 s (`hd`). Early in this work we ran SSJ once on this
machine's CPU for the `small` model: 0.50 s, with 21 household solves of 24 ms
each.

**Running.**

```console
$ pixi run -e cuda13 benchmarks                      # all steady-state configurations
$ pixi run -e cuda13 python benchmarks/steady_state.py --solver egm --size hd
$ pixi run -e cuda13 python benchmarks/components.py --solver egm --size hd [--dtype float32]
```

## Results

| Solver | Model | (u′)⁻¹ | First call | Compiled | Newton steps | K − K_SSJ | SSJ (paper) |
|---|---|---|---|---|---|---|---|
| grid-search | small | – | 8.14 s | 1.06 s | 4 | −2.2e−01 | 0.42 s |
| egm | small | numeric | 10.43 s | 0.64 s | 4 | −1.4e−08 | 0.42 s |
| egm | small | closed-form | 9.69 s | **0.47 s** | 4 | −1.4e−08 | 0.42 s |
| egm | hd | numeric | 26.27 s | 10.95 s | 4 | 9.2e−03 | 52.08 s |
| egm | hd | closed-form | 21.79 s | **7.32 s** | 4 | 9.2e−03 | 52.08 s |

- **EGM reproduces SSJ's steady state:** K agrees to 1.4e−8, within SSJ's own
  tolerance on the marginal value.
- **The `hd` K differs from 3.142857 because of the calibration, not accuracy.**
  β and Z are SSJ's values for 7 income states; SSJ would recalibrate them for
  50.
- **`small`:** pymamo is 12% slower than SSJ's paper time, once compiled.
- **`hd`:** pymamo is about 7 times faster than SSJ's paper time.
- **Run-to-run variation.** Scatter-adds on the GPU are not deterministic. A
  final residual just above 1e-9 can occasionally cost one more Newton step
  (one `hd` run took 5 steps and 8.5 s), so rerun outliers.
- **Compiling takes 8–13 s.** It is paid once per model; later calls with new
  parameters reuse the compiled solver.

### Where the time goes

These component timings were measured before the predicted warm start (see
below), which changes only where a solve starts. All rows are on the GPU at
SSJ's prices.

- "Warm" starts from the solution at a 1% lower interest rate.
- "Evaluation" is what one Newton step on K costs: households, distribution
  and aggregation, at a warm start.

| | grid-search small | egm small | egm hd | egm hd, numeric (u′)⁻¹ |
|---|---|---|---|---|
| One backward step | 1.08 ms | 0.13 ms | 1.23 ms | 2.61 ms |
| Backward solve, cold | 230 ms | 58 ms | 844 ms | 1,564 ms |
| Backward solve, warm | 111 ms | 43 ms | 676 ms | 1,244 ms |
| Distribution, from uniform | 61 ms | 14 ms | 345 ms | 348 ms |
| Distribution, warm | 38 ms | 9 ms | 288 ms | 334 ms |
| Evaluation | 147 ms | 53 ms | 972 ms | 1,578 ms |
| Evaluation with Jacobian | 219 ms | 101 ms | 1,669 ms | 2,435 ms |

**The household's backward solve dominates.**

- Plain EGM iteration shrinks the error by a factor of about 0.955 per step. A
  solve to 1e-12 therefore takes about 580 steps cold and 460 warm.
- On `small` each step costs about 0.13 ms, which is mostly kernel-launch
  latency.
- The numeric inverse of marginal utility doubles the cost of an EGM step on
  `hd`.
- The Jacobian adds about 50–70% to an evaluation. It comes from implicit
  differentiation: one linear solve each for the backward variable and the
  distribution.

## How we got here

The `small` model on the GPU, once compiled. The first five rows are grid
search (with taste shocks), the last four EGM.

| Change | Steady state |
|---|---|
| Starting point: value function iteration and forward iteration of the distribution until convergence, scipy's `root` (hybr) on K, one jitted evaluation per root-finder call | 130 s |
| Agent kernel: choice functions evaluated once per solve; expectation over income taken before interpolating; the value function by Newton's method (policy iteration, linear systems by GMRES); the distribution by a lottery matrix built once | 6.8 s |
| Whole steady state in one jit: Newton on K with the exact Jacobian (`jax.jacfwd`) and a line search, warm starts between evaluations | 6.7 s |
| BiCGStab instead of GMRES for the Newton systems; warm-started distribution | 2.8 s |
| Implicit differentiation: `custom_jvp` for the value function, `custom_root` for the distribution, which is now solved directly by BiCGStab | 1.35 s |
| EGM, first version | 2.3 s |
| EGM: step invariants (next-period assets on the savings grid, cash on hand and its derivative) computed once per solve; the numeric (u′)⁻¹ stops when converged instead of after 50 Newton steps | 0.76 s |
| EGM with the closed-form (u′)⁻¹ | 0.51 s |
| Predicted warm starts: each trial point of the Newton step on K starts its household solves at their first-order prediction | 0.47 s |

On `hd`, EGM takes 12.1 s with the numeric inverse and 8.2 s with the closed
form; the predicted warm starts bring these to 10.95 s and 7.32 s.

**What each step removed:**

- **Starting point (130 s).** Each of 13 household solves took about 15 s:
  - 1,450 Bellman steps at 7.7 ms each, every one evaluating all 1.75M (state,
    choice) pairs and interpolating V for each of the 7 next-period income
    states;
  - 900 distribution steps at 4.9 ms, each scattering all 1.75M pairs.
- **Newton's method on the value function.** With taste shocks the Bellman
  operator is smooth, so Newton converges in about 10 steps instead of 1,450.
- **GMRES to BiCGStab.** Restarted GMRES checks convergence only once per
  restart cycle. It needed up to 560 matrix-vector products per Newton step,
  and once stalled at 385,000. BiCGStab was 3.5–4 times faster.
- **Implicit differentiation.** Before it, `jacfwd` pushed derivatives through
  every iteration, which doubled each evaluation.
  - We use `custom_jvp` for V rather than `custom_root`. `custom_root` gives
    its tangent solve only a black-box linearized Bellman operator, at 4–5 ms
    per product (450 ms per derivative). Our jvp rule builds the explicit
    choice-probability matrix instead, at 0.13 ms per product.
  - BiCGStab can break down without notice. It did on the transposed systems
    of reverse mode, so implicit solves fall back to GMRES when the residual
    is too large.
- **EGM.** It computes the optimal savings choice directly at 3,500 states,
  instead of evaluating 500 choices at each, and needs no taste shocks.
- **Predicted warm starts.** The Jacobian of the aggregate Newton step already
  contains dVa/dK and dD/dK, so each trial point starts from
  Va + (dVa/dK) ΔK and D + (dD/dK) ΔK instead of the last solution. The
  starting error becomes O(ΔK²) instead of O(ΔK).
  - The last solve needs 1–6 EGM steps instead of about 260.
  - The earlier ones still start far enough away that, at 0.955 per step, they
    need 260–470 steps.

  EGM steps per household solve (`small`, closed form):

  | | Solves | Total |
  |---|---|---|
  | Last solution as start | 647, 530, 485, 415, 276, 261, 261 | 2,975 |
  | Predicted start | 647, 473, 398, 259, 1 | 1,778 |

  Wall-clock gains are 8–31%: the cold first solve and the per-evaluation
  distribution and derivative solves don't shrink.

## What did not help

- **Dense direct solve of the distribution.** Building the 3,500 × 3,500
  transition and solving with LU took 268 ms, against 37 ms for BiCGStab, with
  the same result to 4e−15. It is O(N³), and impossible on `hd`.
- **Anderson acceleration of the EGM fixed point.** It roughly halves the
  number of steps but makes each step more expensive, so it gains nothing.
  - The error of plain iteration decays evenly at 0.955 per step and is spread
    over many states at the top of the asset grid, in every income state. A
    memory of 5–20 iterates cannot remove it.
  - The safeguard (falling back to a plain step) triggered only once, so it
    was not the cause.
  - Newton–Krylov would face the same problem in its linear solves.

  | Memory | small: steps (cold) | small: steady state | hd: steps (cold) | hd: steady state |
  |---|---|---|---|---|
  | 0 (plain) | 581 | 0.57 s | 602 | 8.4 s |
  | 5 | 326 | 0.59 s | 406 | 8.6 s |
  | 20 | 307 | 0.64 s | 386 | 14.6 s |

## Float64 and the GPU

The RTX 3050 runs float64 at 1/64 of its float32 rate. Timing the same step in
float32 (`components.py --dtype float32`) shows how much of it is
double-precision arithmetic:

| Step | float64 | float32 | Ratio |
|---|---|---|---|
| Grid search Bellman step, small | 1.08 ms | 0.36 ms | 3.0 |
| EGM step, small | 0.13 ms | 0.12 ms | 1.1 |
| EGM step, hd | 1.23 ms | 0.75 ms | 1.6 |

- **EGM on `small` is latency-bound.** A GPU with full float64 would barely
  change it. Only fewer sequential steps would.
- **EGM on `hd` is only partly float64-bound.** A data-centre GPU would still
  help through its memory bandwidth and core count.
- **Grid search is limited by float64 arithmetic** and would gain the most.

## Open ideas

- **Tolerances.** Ours are four orders of magnitude stricter than SSJ's. At
  SSJ's tolerances, EGM would need about 30% fewer steps.
- **Linearization of EGM blocks**, which is not supported yet.
