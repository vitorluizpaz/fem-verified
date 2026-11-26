"""Write a solution to a file ParaView can open."""

from __future__ import annotations

from pathlib import Path

from fem_verified.poisson import Solution


def write_vtx(solution: Solution, path: Path) -> Path:
    """Write mesh and solution as a VTX/BP4 directory.

    XDMF would be the obvious choice, but its writer requires the function
    degree to match the mesh geometry degree, so a P2 solution on a P1 mesh
    cannot be written. VTX keeps the higher-order representation and ParaView
    reads BP4 natively.
    """
    from dolfinx.io import VTXWriter

    path.parent.mkdir(parents=True, exist_ok=True)
    with VTXWriter(
        solution.mesh.comm, str(path), [solution.uh], engine="BP4"
    ) as handle:
        handle.write(0.0)
    return path
