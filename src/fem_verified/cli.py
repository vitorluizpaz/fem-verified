"""Command line interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fem_verified.cases import CASES, get_case
from fem_verified.convergence import Row, fitted_rate, run_convergence
from fem_verified.output import write_vtx
from fem_verified.poisson import solve_poisson


def _format_rate(rate: float | None) -> str:
    return "     -" if rate is None else f"{rate:6.2f}"


def _print_rows(name: str, order: int, rows: list[Row]) -> None:
    print(f"\ncase: {name}   order: P{order}   (h = 1/n)")
    header = (
        f"{'n':>6}  {'h':>9}  {'dofs':>7}  "
        f"{'L2 error':>12}  {'rate':>6}  {'H1 error':>12}  {'rate':>6}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row.n:6d}  {row.h:9.4f}  {row.dofs:7d}  "
            f"{row.error_l2:12.4e}  {_format_rate(row.rate_l2)}  "
            f"{row.error_h1:12.4e}  {_format_rate(row.rate_h1)}"
        )
    print(
        f"fitted: L2 {fitted_rate(rows, 'error_l2'):.2f} "
        f"(theory {order + 1})   "
        f"H1 {fitted_rate(rows, 'error_h1'):.2f} (theory {order})"
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fem-verified",
        description=(
            "Verification-first finite element experiments on a manufactured "
            "Poisson problem."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list", help="list the available cases")

    solve = subparsers.add_parser("solve", help="solve one case on one mesh")
    solve.add_argument("--case", choices=sorted(CASES), default="square")
    solve.add_argument("--order", type=int, choices=(1, 2), default=1)
    solve.add_argument("--n", type=int, default=32, help="cells per side")
    solve.add_argument(
        "--output",
        type=Path,
        default=Path("results"),
        help="directory for the VTX/BP4 file",
    )

    converge = subparsers.add_parser(
        "converge", help="run a mesh-refinement study"
    )
    converge.add_argument("--case", choices=sorted(CASES), default="square")
    converge.add_argument(
        "--orders", type=int, nargs="+", choices=(1, 2), default=[1, 2]
    )
    converge.add_argument("--start", type=int, default=8)
    converge.add_argument("--levels", type=int, default=4)
    converge.add_argument("--json", type=Path, help="write results as JSON")
    converge.add_argument("--plot", type=Path, help="write a PNG plot")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "list":
        for name, case in sorted(CASES.items()):
            print(f"{name:8s} {case.description}")
        return 0

    if args.command == "solve":
        case = get_case(args.case)
        mesh = case.mesh(args.n)
        solution = solve_poisson(mesh, order=args.order, wave=case.wave)
        path = write_vtx(
            solution, args.output / f"{case.name}_p{args.order}_n{args.n}.bp"
        )
        print(f"case:   {case.name} (P{args.order}, n={args.n})")
        print(f"dofs:   {solution.dofs}")
        print(f"L2:     {solution.error_l2:.4e}")
        print(f"H1:     {solution.error_h1:.4e}")
        print(f"output: {path}")
        return 0

    if args.command == "converge":
        case = get_case(args.case)
        runs: list[tuple[str, int, list[Row]]] = []
        payload: list[dict[str, object]] = []

        for order in args.orders:
            rows = run_convergence(
                case, order, start=args.start, levels=args.levels
            )
            _print_rows(case.name, order, rows)
            runs.append((case.name, order, rows))
            payload.append(
                {
                    "case": case.name,
                    "order": order,
                    "rows": [row.__dict__ for row in rows],
                    "fitted": {
                        "l2": fitted_rate(rows, "error_l2"),
                        "h1": fitted_rate(rows, "error_h1"),
                    },
                }
            )

        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(
                json.dumps({"runs": payload}, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"\njson: {args.json}")

        if args.plot:
            from fem_verified.plots import plot_convergence

            plot_convergence(runs, args.plot)
            print(f"plot: {args.plot}")
        return 0

    return 1
