"""Mesh factories.

The unit square uses DOLFINx's built-in mesher. The L-shape is generated with
the Gmsh Python API, which is the point of the second case: show that the
solver is not tied to a single, hand-made geometry.
"""

from __future__ import annotations

from collections.abc import Callable

from dolfinx.mesh import Mesh


def unit_square(n: int) -> Mesh:
    """Structured triangular mesh of (0, 1)^2 with ``n`` cells per side."""
    from mpi4py import MPI

    from dolfinx import mesh

    if n < 1:
        raise ValueError("n must be a positive integer")
    return mesh.create_unit_square(
        MPI.COMM_WORLD, n, n, cell_type=mesh.CellType.triangle
    )


def _add_rectangle(x0: float, y0: float, x1: float, y1: float) -> int:
    """Add a rectangular surface to the current Gmsh model and return its tag."""
    import gmsh

    points = [
        gmsh.model.geo.addPoint(x, y, 0.0)
        for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    ]
    lines = [
        gmsh.model.geo.addLine(points[i], points[(i + 1) % 4]) for i in range(4)
    ]
    loop = gmsh.model.geo.addCurveLoop(lines)
    return gmsh.model.geo.addPlaneSurface([loop])


def l_shape(n: int) -> Mesh:
    """Structured triangular mesh of the L-shaped domain.

    The domain is the unit square minus the open upper-right quadrant,
    i.e. [0, 1]^2 \\ (1/2, 1] x (1/2, 1]. Its area is 3/4 and it has a
    re-entrant corner at (1/2, 1/2).

    A hexagon cannot carry a transfinite mesh, so the domain is split into
    three rectangles. With ``n`` intervals per half-edge the longest edge
    has size ``h = 1 / n``, matching the unit square, which makes the two
    cases directly comparable.
    """
    import gmsh
    from mpi4py import MPI

    if n < 1:
        raise ValueError("n must be a positive integer")

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("l_shape")

        _add_rectangle(0.0, 0.0, 0.5, 0.5)
        _add_rectangle(0.0, 0.5, 0.5, 1.0)
        _add_rectangle(0.5, 0.5, 1.0, 1.0)
        gmsh.model.geo.synchronize()
        gmsh.model.geo.removeAllDuplicates()
        gmsh.model.geo.synchronize()

        intervals = max(1, n // 2)
        for _, tag in gmsh.model.getEntities(1):
            gmsh.model.mesh.setTransfiniteCurve(tag, intervals + 1)
        for _, tag in gmsh.model.getEntities(2):
            gmsh.model.mesh.setTransfiniteSurface(tag)
        gmsh.model.mesh.generate(2)

        # DOLFINx's Gmsh reader refuses a model without physical groups.
        surfaces = [tag for _, tag in gmsh.model.getEntities(2)]
        gmsh.model.addPhysicalGroup(2, surfaces, name="domain")
        boundary = gmsh.model.getBoundary(
            [(2, tag) for tag in surfaces], oriented=False
        )
        gmsh.model.addPhysicalGroup(
            1, sorted({tag for _, tag in boundary}), name="boundary"
        )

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
