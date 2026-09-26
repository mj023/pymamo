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

## Developing

We use [pixi](https://pixi.sh/latest/) for the development environment:

```console
$ pixi run tests            # CPU
$ pixi run -e tests-cuda13 tests
```

Before committing, install the pre-commit hooks with `prek install`.
