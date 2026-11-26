"""Convert a Gmsh model into a DOLFINx mesh.

FEniCSx moved its Gmsh I/O between 0.8 and 0.9 and changed the return type
again in 0.11: dolfinx.io.gmshio became dolfinx.io.gmsh, and model_to_mesh
started returning a MeshData object instead of a tuple. The conda-forge
packages and the official Docker images are not always on the same release,
so both are handled here.
"""

from __future__ import annotations


def gmsh_model_to_mesh(model, comm, gdim: int = 2):
    try:  # DOLFINx >= 0.9
        from dolfinx.io import gmsh as gmsh_io
    except ImportError:  # DOLFINx <= 0.8
        from dolfinx.io import gmshio as gmsh_io  # type: ignore[no-redef]

    data = gmsh_io.model_to_mesh(model, comm, 0, gdim=gdim)
    if hasattr(data, "mesh"):  # DOLFINx >= 0.11: MeshData
        return data.mesh
    return data[0]  # older: (mesh, cell_tags, facet_tags)
