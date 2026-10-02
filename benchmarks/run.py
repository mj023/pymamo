"""Run every steady-state benchmark, each in its own process, and print a
Markdown table (as in benchmarks.md).

    pixi run -e cuda13 benchmarks
"""

import json
import subprocess
import sys
from pathlib import Path

CONFIGURATIONS = [
    ("grid-search", "small", "closed-form"),
    ("egm", "small", "numeric"),
    ("egm", "small", "closed-form"),
    ("egm", "hd", "numeric"),
    ("egm", "hd", "closed-form"),
]


def main() -> None:
    script = Path(__file__).with_name("steady_state.py")
    rows = []
    for solver, size, inverse in CONFIGURATIONS:
        out = subprocess.run(
            [
                sys.executable,
                str(script),
                "--solver",
                solver,
                "--size",
                size,
                "--inverse",
                inverse,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        rows.append(json.loads(out.stdout.strip().splitlines()[-1]))
        print(rows[-1], file=sys.stderr, flush=True)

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
    print(f"\nDevice: {rows[0]['device']}")


if __name__ == "__main__":
    main()
