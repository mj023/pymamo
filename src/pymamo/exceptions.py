class PymamoError(Exception):
    """Base class for pymamo errors."""


class BlanchardKahnError(PymamoError):
    """The linear system has no unique stable solution."""

    def __init__(self, n_stable: int, n_required: int) -> None:
        self.n_stable = n_stable
        self.n_required = n_required
        if n_stable > n_required:
            reason = "the equilibrium is indeterminate (too many stable roots)"
        else:
            reason = "no stable equilibrium exists (too few stable roots)"
        super().__init__(
            f"Blanchard-Kahn conditions violated: found {n_stable} stable generalized "
            f"eigenvalues, need exactly {n_required}; {reason}."
        )


class SolverError(PymamoError):
    """A solver (including its fallback) failed to produce a stable solution."""


class UnitRootError(PymamoError):
    """The system has roots on (or numerically indistinguishable from) the unit
    circle, so the stable/unstable split and hence Blanchard-Kahn are undecidable."""

    def __init__(self, moduli: list[float], unit_root_tol: float) -> None:
        self.moduli = moduli
        self.unit_root_tol = unit_root_tol
        shown = ", ".join(f"{m:.10f}" for m in moduli[:5])
        more = f" (and {len(moduli) - 5} more)" if len(moduli) > 5 else ""  # noqa: PLR2004
        super().__init__(
            f"{len(moduli)} unit root(s) found: |root| = {shown}{more}, within "
            f"unit_root_tol={unit_root_tol:g} of 1. Common causes: a distribution "
            "whose total mass is not normalized (drop one grid cell or add the mass "
            "condition), or a nonstationary variable that should be detrended."
        )
