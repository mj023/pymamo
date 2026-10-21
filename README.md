# pymamo

Solution of macroeconomic (DSGE and HANK) models on GPUs with JAX.

The solution process is split into stages with well-defined inputs and outputs, so that
each stage can be used on its own. The first stage boundary is the linearized model:

```python
import pymamo

system = pymamo.linearize(residuals, steady_state, var_names=..., shock_names=...)
solution = pymamo.solve(system)  # cyclic reduction + Newton on the GPU, QZ fallback
solution.P, solution.Q  # x_t = P x_{t-1} + Q eps_t
```

Models are defined with Python functions wired by argument name, as in
[pylcm](https://github.com/OpenSourceEconomics/pylcm), and can contain any number of
heterogeneous agent blocks. A Krusell-Smith economy:

```python
households = pymamo.Agents(
    states={"assets": asset_grid, "income": pymamo.RouwenhorstAR1Process(n_points=7)},
    actions={"savings": asset_grid},
    functions={"utility": utility, "consumption": consumption},
    state_transitions={"assets": next_assets},
    constraints={"positive_consumption": positive_consumption},
    aggregates={"A": aggregate_savings},
    taste_shocks=pymamo.ExtremeValueTasteShocks(),
)
model = pymamo.Model(
    agents={"households": households},
    functions={"r": interest_rate, "w": wage},
    laws_of_motion={"K": next_K, "Z": pymamo.RouwenhorstAR1Process()},
    unknowns=(),  # variables pinned down by equilibrium_conditions
    equilibrium_conditions={},  # may use leads, e.g. next_C
)
steady_state = model.steady_state(params, initial_guess={"K": 5.0})
solution = pymamo.solve(model.linearize(params, steady_state))
```

With fine agent grids the full system is too large to solve. A `ReducedBasis` replaces
each block's variables by a few coefficients before linearization, so the full
Jacobians are never formed:

```python
basis = model.reduce(params, steady_state, pymamo.BPOD())
system = model.linearize(params, steady_state, basis=basis)
paths = basis.expand(pymamo.solve(system).impulse_response("Z", 40))  # on the grid
```

`pymamo.BPOD()` keeps what the aggregates respond to, by balanced truncation, with
errors of the order of its `tol`; `pymamo.BayerLuetticke()` is the method of Bayer and
Luetticke (2020), with a fixed copula.

Alternatively, the agent blocks are eliminated in the sequence space (Auclert,
Bardóczy, Rognlie and Straub 2021), which leaves a stacked system in the aggregates; it
also gives nonlinear perfect-foresight paths and the likelihood of aggregate data:

```python
solution = pymamo.solve_sequence_space(model.sequence_space(params, steady_state))
solution.impulse_response("Z", 40)
model.perfect_foresight(params, steady_state, innovations=[[1.0]])  # nonlinear
```

Households with a liquid and an illiquid asset, and a cost of adjusting the illiquid
one, are solved by the two-asset endogenous grid method of Auclert, Bardóczy, Rognlie
and Straub (`pymamo.TwoAssetEGM`, with the roles named by a `pymamo.PortfolioMargin`).
`examples/two_asset_hank.py` is their two-asset HANK economy.

`examples/estimate_shocks.py` estimates the TFP process of a Krusell-Smith economy: a
PyMC model, sampled by BlackJAX's sequential Monte Carlo with all particles batched on the
GPU (`pixi run -e examples python examples/estimate_shocks.py`).

Parameters are nested like in pylcm: `model.get_params_template()` lists each agent
block's parameters under its name; a value at the top level applies to every block.

## Developing

We use [pixi](https://pixi.sh/latest/) for the development environment:

```console
$ pixi run tests            # CPU
$ pixi run -e tests-cuda13 tests
```

Before committing, install the pre-commit hooks with `prek install`.

## License

This project is licensed under the Apache License, Version 2.0. See the
[LICENSE](LICENSE) file for details.

Copyright (c) 2026 The pymamo Authors
