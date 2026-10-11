"""Run every benchmark, each timing in its own process, and print Markdown
tables (as in benchmarks.md).

    pixi run -e cuda13 benchmarks [--only <part>]

with <part> one of steady-state, linearization, perfect-foresight, estimation.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

STEADY_STATE = [
    ("grid-search", "small", "closed-form"),
    ("egm", "small", "numeric"),
    ("egm", "small", "closed-form"),
    ("egm", "hd", "numeric"),
    ("egm", "hd", "closed-form"),
]

ACCURACY = ["100x7", "200x7"]
"""Grids on which reductions are compared with the full solution (the methods
are in accuracy.py; one process per grid)."""

LINEARIZATION = [  # the full system does not fit; the sequence space is the reference
    ("small", "sequence-space", None),
    ("small", "bl", None),
    *(("small", "bpod", tol) for tol in (1e-4, 1e-6, 1e-7)),
    ("hd", "sequence-space", None),
    *(("hd", "bpod", tol) for tol in (1e-4, 1e-6, 1e-7)),
]
"""On hd, BPOD at tol 1e-8 needs nearly 200 directions for the marginal value,
the limit of its default sketch."""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        choices=["steady-state", "linearization", "perfect-foresight", "estimation"],
    )
    args = parser.parse_args()
    if args.only in {None, "steady-state"}:
        steady_state()
    if args.only in {None, "linearization"}:
        linearization()
    if args.only in {None, "perfect-foresight"}:
        perfect_foresight()
    if args.only in {None, "estimation"}:
        estimation()


def steady_state() -> None:
    rows = [
        _run("steady_state.py", "--solver", s, "--size", z, "--inverse", i)
        for s, z, i in STEADY_STATE
    ]
    print(
        "| Solver | Model | (u')^-1 | First call | Compiled | Newton steps | "
        "K - K_SSJ | SSJ (paper) |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['solver']} | {r['size']} | {r['inverse'] or '-'} | "
            f"{r['first_call_s']:.2f} s | {r['compiled_s']:.2f} s | "
            f"{r['newton_steps']} | {r['K_minus_ssj']:.1e} | {r['ssj_paper_s']} s |"
        )
    print(f"\nDevice: {rows[0]['device']}\n")


def linearization() -> None:
    accuracy = [r for size in ACCURACY for r in _run("accuracy.py", "--size", size)]
    print("| Model | Method | n (full) | Error K | Error Va | Error distribution |")
    print("|---|---|---|---|---|---|")
    for r in accuracy:
        print(
            f"| {r['size']} | {_label(r)} | {r['n']} ({r['n_full']}) | "
            f"{r['error_K']:.1e} | {_error(r['error_Va'])} | "
            f"{_error(r['error_distribution'])} |"
        )

    rows = [
        _run("linearization.py", *_options(size, method, tol))
        for size, method, tol in LINEARIZATION
    ]
    reference = {
        r["size"]: np.asarray(r["K"]) for r in rows if r["method"] == "sequence-space"
    }
    print(
        "\n| Model | Method | n | Reduce | Linearize | Solve | K vs. sequence space |"
    )
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        K, ref = np.asarray(r["K"]), reference[r["size"]]
        print(
            f"| {r['size']} | {_label(r)} | {r['n']} | "
            f"{_seconds(r, 'reduce')} | {_seconds(r, 'linearize')} | "
            f"{_seconds(r, 'solve')} | "
            f"{np.abs(K - ref).max() / np.abs(ref).max():.1e} |"
        )
    print(f"\nDevice: {rows[0]['device']}")


def perfect_foresight() -> None:
    rows = [_run("perfect_foresight.py", "--size", size) for size in ("small", "hd")]
    print("\n| Model | First call | Compiled | Quasi-Newton steps | SSJ (paper) |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['size']} | {r['first_call_s']:.2f} s | {r['compiled_s']:.2f} s | "
            f"{r['n_iter']} | {r['ssj_paper_s']} s |"
        )
    print(f"\nDevice: {rows[0]['device']}")


def estimation() -> None:
    rows = [
        _run("estimation.py", "--size", "small", "--batches", str(batch))
        for batch in (1, 4, 16)
    ]
    print("\n| Model | Batch | First call | Compiled, per batch | Per draw |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['size']} | {r['batch']} | {r['first_call_s']:.1f} s | "
            f"{r['compiled_s']:.2f} s | {r['per_draw_s']:.2f} s |"
        )
    print(f"\nDevice: {rows[0]['device']}")


def _options(size: str, method: str, tol: float | None) -> list[str]:
    options = ["--size", size, "--method", method]
    if tol is not None:
        options += ["--tol", str(tol)]
    if size == "hd":
        options += ["--chunk-size", "32"]
    return options


def _label(row: dict) -> str:
    if row["method"] == "sequence-space":
        return "Sequence space"
    return "BL" if row["method"] == "bl" else f"BPOD {row['tol'] or 1e-6:.0e}"


def _error(value: float | None) -> str:
    return "-" if value is None else f"{value:.1e}"


def _seconds(row: dict, stage: str) -> str:
    if f"{stage}_first_s" not in row:
        return "-"
    first, compiled = row[f"{stage}_first_s"], row.get(f"{stage}_compiled_s")
    return f"{first:.1f} s" if compiled is None else f"{first:.1f} / {compiled:.1f} s"


def _run(script: str, *options: str) -> dict | list[dict]:
    out = subprocess.run(
        [sys.executable, str(Path(__file__).with_name(script)), *options],
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(out.stdout.strip().splitlines()[-1])
    for row in result if isinstance(result, list) else [result]:
        print({k: v for k, v in row.items() if k != "K"}, file=sys.stderr, flush=True)
    return result


if __name__ == "__main__":
    main()
