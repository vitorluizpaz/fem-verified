"""Log-log convergence plots."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fem_verified.convergence import Row


def plot_convergence(
    runs: list[tuple[str, int, list["Row"]]], path: Path
) -> Path:
    """Plot measured errors against h, with the theoretical reference slope."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.6, 4.4), dpi=160)
    colors = {1: "#2f6f9f", 2: "#b5443c"}

    for case_name, order, rows in runs:
        color = colors.get(order)
        hs = [row.h for row in rows]

        ax.loglog(
            hs, [row.error_l2 for row in rows], "o-",
            color=color, label=f"P{order}, L2 error",
        )
        ax.loglog(
            hs, [row.error_h1 for row in rows], "s--",
            color=color, alpha=0.65, label=f"P{order}, H1 error",
        )

        # Reference slope anchored at the first measurement, so the plot shows
        # the rate rather than an absolute prediction.
        anchor = rows[0].error_l2 / rows[0].h ** (order + 1)
        ax.loglog(
            hs, [anchor * h ** (order + 1) for h in hs], ":",
            color=color, alpha=0.45, linewidth=1.2,
            label=f"$h^{{{order + 1}}}$ reference",
        )

    ax.set_xlabel("$h$ (mesh size)")
    ax.set_ylabel("error")
    ax.set_title("Manufactured Poisson problem: error vs. h")
    ax.invert_xaxis()
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.5, ncol=2, frameon=False)
    fig.tight_layout()

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
