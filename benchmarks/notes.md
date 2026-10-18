# Benchmark notes

Analysis, the history of the speed-ups, what did not help, and open ideas.
The benchmarks themselves and their current results are in
[benchmarks.md](benchmarks.md).

## Steady state: where the time goes

These component timings (`components.py`) were measured before the predicted
warm start (see below), which changes only where a solve starts. All rows are
on the GPU at SSJ's prices.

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

## Steady state: how we got here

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

## Steady state: what did not help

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

## Linearization: how we got here

- **The full system does not fit.** Linearizing EGM blocks without reduction
  works up to a few thousand variables. On `small` (7,001 variables) the
  Jacobians fit once computed in chunks, but the solver runs out of the 8 GB;
  `hd` (about 500,000 variables) is out of reach.
- **Reduction before linearization.** The agent blocks' variables and rows
  are projected on bases before differentiating, so the full Jacobians are
  never formed. Bases large enough to matter (1.5 GB on `hd`) must be
  arguments of the compiled functions, not constants embedded in them, and
  `hd` needs the Jacobian computed in chunks of 32 columns.
- **Bayer–Luetticke first.** It made `small` (996 variables) and `hd` (382,
  with coarser settings) solvable, but its fixed copula costs about 1% of the
  peak response of capital, however many coefficients it keeps.
- **BPOD.** Balanced truncation of the distribution, from SSJ's objects,
  removes that floor: errors follow its tolerance, with about 135 variables on
  `small` and `hd`. Its first version took 164 s to reduce `hd`:
  - the Hankel matrix as products of the expectation vectors with the inputs,
    propagating one vector instead of 56 through the distribution's
    transition: 97 s to 29 s for the distribution;
  - the sketches of the impulse responses updated once per 64 horizons with
    one matrix product, instead of at every horizon: 61 s to 35 s.
- **Compiling once per model.** At first every call of `reduce` and
  `linearize` traced its functions anew, because each closed over a new
  residual function with the parameters as constants. The residual function
  is now a `Partial` of one function per model with the parameters as
  arguments, and every stage is a module-level compiled function, so a second
  call with new parameters compiles nothing. On the 50 × 3 test model a
  BPOD reduction, linearization and solve went from about 5 s to 0.7 s on the
  second call.

Later calls (first call excluded) before and after the recompilation fix:

| Model | Method | n | Reduce | Linearize | Solve |
|---|---|---|---|---|---|
| small | BL | 996 | 1.1 → 0.1 s | 1.5 → 0.3 s | 2.8 → 2.6 s |
| small | BPOD 1e-6 | 135 | 5.0 → 1.5 s | 1.1 → 0.0 s | 0.0 → 0.0 s |
| hd | BPOD 1e-6 | 137 | 33.3 → 22.3 s | 2.4 → 0.9 s | 0.0 → 0.0 s |

## Linearization: BPOD's accuracy floor

On `200x7`, BPOD's error in the response of capital stops following its
tolerance below 1e-6: it is 2.3e-7 at tol 1e-8 in one benchmark run and 6.4e-8
in the next (GPU scatter-adds are not deterministic, and the floor is made of
rounding). A
diagnosis (all on `200x7`, errors relative to the peak response):

- **Not the reference.** Two more Newton steps on the full solution change
  the response of capital by 7e-11.
- **Not the random sketch or the horizon.** With exact snapshots (a sketch as
  large as the snapshot matrix) and a 1,200-period horizon the error is still
  about 1e-7. Between seeds and sketch sizes it varies from 4e-8 to 4e-7 with
  the same number of directions.
- **Not the marginal value.** Its basis at tol 1e-11 combined with the
  distribution's at 1e-8 gives the same error as both at 1e-8.
- **The distribution's balanced basis.** Without the sketch:

  | tol | Distribution directions | Error K |
  |---|---|---|
  | 1e-8 | 35 | 2.2e-7 |
  | 1e-9 | 42 | 1.5e-7 |
  | 1e-10 | 49 | 3.0e-7 |
  | 1e-11 | 56 | 1.4e-5 |

  The distribution's basis at 1e-11 with the marginal value's at 1e-8 gives
  1.4e-5 as well.
- **The oblique projection is needed.** Projecting the distribution's rows on
  the basis itself (Galerkin) instead of on the observable directions gives
  errors of 5e-2 to 5e-1.

The likely explanation, not verified: directions whose Hankel singular values
are below about 1e-8 of the largest are computed from information near
rounding, and the oblique projection amplifies their errors. In float64 this
puts a floor of about 1e-7 under the error in the aggregates on `200x7`
(`100x7` reaches 2e-8), and asking for more directions makes it worse. The
default tol of 1e-6 is above it.

How Bayer, Born and Luetticke (2024) would compare: their first stage is our
`BayerLuetticke` with the copula perturbed on a sparse grid instead of fixed.
That removes the fixed copula's floor of about 1e-2 by an amount we have not
measured; their second stage (principal components of the first stage's
solution) can only make the model smaller, not more accurate. Their
projections are Galerkin, so better conditioned, but at a far larger error.

## Linearization: the sequence space

- **How.** `Model.sequence_space` computes the sequence-space Jacobian of the
  aggregate rows from the same residual function as everything else, by the
  fake-news algorithm: one backward sweep over T horizons (BPOD's, which now
  also returns the aggregate rows), with the expectation vectors of the
  distribution stored (T × 250,000 values on `hd`, 600 MB) and multiplied with
  each chunk of the distribution's inputs as the sweep produces them, so the
  inputs are never stored. With end-of-period storage, rows dated t depend on
  aggregates at t − 1, so the fake news has an extra column for an impulse one
  period before the first. The stacked system (600 × 600) is solved densely on
  the GPU.
- **Accuracy.** Against the full solution on `100x7` and `200x7`, 5e-9 over
  all 300 periods. On the 50 × 3 test model, T = 300 and T = 400 differ by
  4e-16 in the first 100 periods; what remains against the state space
  (2e-10) is the state-space solution's own error.
- **Speed.** Compiled, 0.06 s (`small`) and 2.0 s (`hd`) for the Jacobians.
  The solve took 5 ms for the responses to an innovation at period 0, and
  11–13 ms once it also gave those to innovations at every date (news) and
  the winding number; on this system that is latency, not arithmetic.
  The hd sweep is the same as BPOD's first sweep; BPOD does three of them plus
  the Hankel matrix.
- **A better reference for BPOD.** The tables used to compare BPOD on `small`
  and `hd` with BPOD at 1e-7. Against the sequence space, on `hd` BPOD at
  1e-7 (1.2e-6) is less accurate than at 1e-6 (1.6e-7), and BPOD at 1e-6 was
  more accurate than the old reference made it look (3.6e-7). On `small` the
  errors follow the tolerance down to 1e-7. Why `hd` at 1e-7 is worse is not
  diagnosed; candidates are BPOD's floor (above) and the sketch, whose 200
  columns are close to the directions the marginal value needs at 1e-7.

## Perfect foresight

- **How.** `Model.perfect_foresight` evaluates the aggregate rows along a path
  with the same residual function as everything else: each block's rows are
  its variable minus what the period implies, so evaluating them at the
  terminal steady state's values gives the backward variable (backward scan)
  and the distribution (forward scan, which also gives the aggregate rows).
  Quasi-Newton steps use the LU factorization of the steady state's
  sequence-space Jacobian. The whole solve is one compiled function.
- **Accuracy.** On the 50 × 3 test model: the central difference of ±0.01
  standard-deviation shocks matches the linear response to 9e-10; a 1% TFP
  shock is 0.7% asymmetric (3% at 5%); a transition after a 0.1% lower
  discount factor converges in 5 steps, and T = 300 and T = 500 agree to
  1e-9 of the change in capital over the first 100 periods.
- **Speed.** Latency-bound on `small` (0.4 ms per sequential residual call,
  2,400 calls), so a third of SSJ's speed; on `hd` five times faster.

## Estimation: batching over parameter draws

- **Shock parameters.** With the responses to exogenous paths
  (`SequenceSpaceSolution.exogenous_jacobian`), a draw of the shock processes
  needs no new solve: impulses, a matrix product, autocovariances by FFT and
  a Cholesky factorization. On the 50 × 3 test model (200 periods, 2
  observables) a likelihood takes 2.4 ms alone and 0.31 ms per draw in a
  `vmap` batch of 256: about 8× the throughput.
- **Model parameters.** `Model.sequence_space_function` makes the whole
  chain (steady state, Jacobians, solve) one pure function that `vmap` can
  batch. On `small`, over draws of the discount factor (±0.2%), steady state
  to likelihood per draw:

  | Batch | Per batch | Per draw |
  |---|---|---|
  | 1 | 0.52 s | 0.52 s |
  | 4 | 1.04 s | 0.26 s |
  | 16 | 5.65 s | 0.35 s |
  | 64 | stopped after 4.5 min | above 1 s |

  By stage, per draw (batch 4 → 16): steady state 215 → 505 ms, Jacobians
  21 → 19 ms (60 ms alone), solve 7.0 → 4.8 ms, likelihood 0.7 → 0.4 ms. The
  Jacobians, solve and likelihood batch well; the steady state does not.
- **Why, from a profile** (`jax.profiler` traces through CUPTI, one compiled
  call each; Nsight Compute's hardware counters are restricted to root on
  this machine). "Busy" is the share of the call during which a kernel runs;
  "fill" compares a kernel's threads with the 30,720 the GPU's 20 SMs hold.

  | `small` | Kernels per call | Busy | Fill while busy | Mean kernel |
  |---|---|---|---|---|
  | Steady state, batch 1 | 343,000 | 42% | 5% | 1.4 µs |
  | Steady state, batch 4 | 275,000 | 53% | 20% | 2.1 µs |
  | Steady state, batch 16 | 736,000 | 78% | 52% | 5.7 µs |
  | Jacobians, batch 1 | 11,000 | 93% | 21% | 3.2 µs |
  | Jacobians, batch 16 | 10,000 | 99% | 83% | 30 µs |

  - One draw's steady state uses about 2% of the GPU: hundreds of thousands
    of 1 µs kernels on 3,500 grid cells, with the GPU idle between them more
    than half the time. The largest items are reductions with 1% fill (23%
    of the GPU time) and device-to-device copies of loop variables (80,000,
    16%). They come from all the solver's loops: the EGM and distribution
    iterations, and above all the Krylov solves of the distribution and of
    the implicit derivatives (see the next section).
  - Four draws cost about as much as one.
  - Under `vmap` every loop runs until its slowest draw has converged
    (Newton, the EGM and distribution iterations, the Krylov solves of the
    implicit derivatives). Batch 16 launches 2.7 times as many kernels as
    batch 4, so its worst draw needs that many more iterations, although
    both batches span the same parameters; each kernel also takes 2.7 times
    as long, and the matrix of choice weights in the implicit derivatives
    becomes a batched float64 matrix product (16% of the time).
  - The Jacobians fill the GPU at batch 16.
  - Profiling adds overhead to every launch (batch 1: 1.15 s traced, about
    0.45 s untraced), so busy shares are understated; comparisons between
    configurations hold.
- **Checking convergence every 10 steps** (tried, dropped). The steps of a
  pass of the loop unrolled, with one check after the last:

  | `small`, one steady state | Compiled | First call |
  |---|---|---|
  | Every step (as is) | 0.48 s | 9.8 s |
  | Every 10 steps, EGM and distribution | 0.65 s | 11.2 s |
  | Every 10 steps, EGM only | 0.44 s | 11.1 s |

  On `hd` it changes nothing (7.46 s and 7.36 s). The distribution's forward
  iteration starts from a Krylov solution within about 1e-13, so it needed
  one or two steps, and forcing ten costs more than the checks save. For
  EGM alone the profile shows 27% fewer kernels (343,000 to 250,000) and
  27% less kernel time, but spread evenly over all kernel types: the loop's
  own checks and copies were a small part of the cost. 8% faster on `small`
  was not worth a longer compile.
- **Consequence.** On `small`, batch the steady state by about 4 draws and
  the Jacobians, solve and likelihood as widely as memory allows. `hd` is
  untested: each draw needs about 600 MB for the expectation vectors alone.

## Estimation with PyMC

- **The example** (`examples/estimate_shocks.py`) estimates TFP's persistence,
  its standard deviation and a measurement error from 200 simulated periods of
  capital on `small`. The model is solved once; the likelihood is a JAX
  function (exogenous impulses, sequence-space responses, autocovariances,
  the dense Gaussian likelihood) that enters a PyMC model as a `Potential`
  through PyTensor's `wrap_jax`.
- **Samplers tried** (posterior means and standard deviations against a 60^3
  grid of the posterior, whose edges carry at most 4e-4 of the mass: ρ 0.7655
  ± 0.0874, σ 0.0093 ± 0.0016, σ_me 0.0127 ± 0.0009):

  | Sampler | Device | Time | ρ |
  |---|---|---|---|
  | PyMC `sample_smc`, 4 chains × 2,000 | CPU | 123 s | 0.7654 ± 0.0893 |
  | pymc-extras `sample_smc_blackjax`, HMC, 1,000 particles | GPU | 455 s | 0.7344 ± 0.1190 (wrong) |
  | BlackJAX adaptive tempered SMC, random walk, 2,000 particles | GPU | 13.0 s (17.5 s first call) | 0.7639 ± 0.0866 |

  - PyMC's own SMC evaluates the likelihood one particle at a time in a
    Python loop (0.4–0.6 ms per call on the CPU, 1.4 ms on the GPU), so it
    cannot batch.
  - pymc-extras' BlackJAX SMC batches particles, but its HMC mutations need
    the gradient of the dense likelihood, eight times the cost of its value
    (below). Its result is also wrong: BlackJAX's tempered SMC reweights the
    particles after moving them, and `sample_smc_blackjax` returns the final
    particles without their weights. Both pymc-extras' HMC run and our first
    random-walk run were about 30% too wide for that reason; resampling by
    the final weights fixes it.
  - The example now calls BlackJAX directly on the prior and likelihood that
    PyMC compiles to JAX: adaptive tempered SMC, random-walk moves with the
    particles' covariance times 2.38^2 / d, no gradients, as in SSJ's
    random-walk estimation. About 90 batched likelihood evaluations of 2,000
    particles at about 130 ms.
- **The likelihood, batched** (`benchmarks/likelihood.py`, 1,000 draws, value
  / value with gradient):

  | Method | 1 observable | 2 observables | Error (differences across draws) |
  |---|---|---|---|
  | Dense Cholesky (as SSJ; `pymamo.estimation`) | 67 / 540 ms | 306 / 3,330 ms | – |
  | Dense, gradient written by hand | 72 / 411 ms | 332 / 2,300 ms | 2e-13 |
  | Generalized Schur algorithm, O(T² n³) | 47 / 163 ms | out of memory with gradient | 3e-12 |
  | Debiased Whittle, O(T log T) | 6 / 12 ms | – | 2.1 (of a 4.2 range) |

  - The exact Toeplitz recursion is 200 sequential steps of batched n × n
    linear algebra (cuSOLVER calls on 1 × 1 or 2 × 2 matrices), so it is
    launch-bound; reverse mode stores its generator at each step, O(T²)
    memory per draw.
  - Whittle approximations are fast but wrong for 200 periods of a series as
    persistent as capital.
  - Without gradients the dense likelihood is fast enough; the candidates
    live in the benchmark script, not in the library.
- **Model parameters** would need a steady state, Jacobians and solve per
  draw (0.5 s alone, 0.26 s in batches of 4 on `small`): 2,000 particles × 90
  evaluations is hours. Gradients (5b.4) or fewer particles and stages would
  be needed.

## Open ideas

- **Tolerances.** The steady state's are four orders of magnitude stricter
  than SSJ's. At SSJ's tolerances, EGM would need about 30% fewer steps.
- **Reducing `hd` faster.** Most of the time goes into products with the
  distribution's transition, a float64 scatter-add that is slow on this GPU,
  and into the sketches of the impulse responses.
- **Larger sketches on `hd`.** At tol 1e-8, BPOD needs nearly 200 directions
  for the marginal value, the limit of its default sketch; a larger sketch
  does not fit next to everything else in 8 GB.
- **A guard for BPOD's floor:** keep no distribution directions below a noise
  threshold (e.g. 1e-9 of the largest Hankel singular value) and warn when tol
  asks for more; confirm the explanation by measuring the angle between the
  reachable and observable subspaces.
- **A perturbed copula for `BayerLuetticke`,** as in Bayer, Born and Luetticke
  (2024), to measure how close it gets to BPOD.
- **Reusing a basis across parameters,** as Bayer, Born and Luetticke do for
  estimation: a basis whose size depends on the parameters changes the shapes
  of the linear system, which recompiles linearization and solve.
- **Determinacy beyond the winding number.** It is read off the middle
  column of H, so it assumes T is long enough for that column to be
  Toeplitz, and it does not flag unit roots (a determinant that nearly
  vanishes on the unit circle).
- **Faster perfect foresight on small grids.**
  - Start from the linear solution instead of the steady state, saving one
    of the four evaluations; the first step from the steady state is the
    linear solution up to the steady state's own residual.
  - Batch paths (several shocks or sizes) with `vmap`; on `small` a batch
    should cost about as much as one path.
  - Check that the backward scan does not compute the distribution and the
    aggregate rows it discards.
- **Parameter paths.** Announced or gradual parameter changes need parameters
  that vary over the path; today they are constant from period 0 on.
- **Fewer, larger operations in the steady state on small grids.** A single
  draw on `small` is hundreds of thousands of tiny kernels from every part of
  the solver; checking one loop's convergence less often gained 8% (above).
  A direct sparse solve for the distribution and its derivatives instead of
  Krylov iterations, or looser tolerances for estimation, would cut the
  number of sequential steps everywhere.
- **Separate batch sizes per stage** in `sequence_space_function`: the steady
  state in small batches, the rest in large ones.
- **Gradients for model parameters** (5b.4): through the steady state by
  implicit differentiation and through the Jacobians by forward mode.
