"""Mesh factories.

The unit square uses DOLFINx's built-in mesher. The L-shape is generated with
the Gmsh Python API, which is the point of the second case: show that the
solver is not tied to a single, hand-made geometry.
"""

from __future__ import annotations

from collections.abc import Callable

from dolfinx.mesh import Mesh


def unit_square(n: int) -> Mesh:
    """Structured triangular mesh of (0, 1)^2 with about ``n`` cells per side."""
    from mpi4py import MPI

    from dolfinx import mesh

    if n < 1:
        raise ValueError("n must be a positive integer")
    return mesh.create_unit_square(
        MPI.COMM_WORLD, n, n, cell_type=mesh.CellType.triangle
    )


def l_shape(n: int) -> Mesh:
    """Unstructured triangular mesh of the L-shaped domain.

    The domain is the unit square minus the open upper-right quadrant,
    i.e. [0, 1]^2 \\ (1/2, 1] x (1/2, 1]. Its area is 3/4 and it has a
    re-entrant corner at (1/2, 1/2), which makes it a more interesting mesh
    than a square. Edge length is set to ``1 / n``.
    """
    import gmsh
    from mpi4py import MPI

    if n < 1:
        raise ValueError("n must be a positive integer")

    corners = [(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (1.0, 0.5), (1.0, 1.0), (0.0, 1.0)]
    lc = 1.0 / n

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("l_shape")

        points = [
            gmsh.model.geo.addPoint(x, y, 0.0, lc) for x, y in corners
        ]
        lines = [
            gmsh.model.geo.addLine(points[i], points[(i + 1) % len(points)])
            for i in range(len(points))
        ]
        loop = gmsh.model.geo.addCurveLoop(lines)
        surface = gmsh.model.geo.addPlaneSurface([loop])
        gmsh.model.geo.synchronize()

        # DOLFINx's Gmsh reader requires at least one physical group.
        gmsh.model.addPhysicalGroup(2, [surface], name="domain")
        boundary = gmsh.model.getBoundary([(2, surface)], oriented=False)
        gmsh.model.addPhysicalGroup(
            1, [tag for _, tag in boundary], name="boundary"
        )

        gmsh.model.mesh.generate(2)

        from fem_verified._compat import gmsh_model_to_mesh

        mesh = gmsh_model_to_mesh(gmsh.model, MPI.COMM_WORLD, gdim=2)
    finally:
        gmsh.finalize()
    return mesh


MeshFactory = Callable[[int], Mesh]

FACTORIES: dict[str, MeshFactory] = {
    "square": unit_square,
    "lshape": l_shape,
}
