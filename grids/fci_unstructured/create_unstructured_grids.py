#!/usr/bin/env python3
"""Create the unstructured FCI grids used by the Hermes-3 tests.

Each grid is the unstructured counterpart of a structured grid made by
``grids/create_fci_grids.py``: same magnetic field, same domain, and
poloidal planes that are triangle meshes stored "nodes along x" (nz = 1).
See ``zoidberg.unstructured`` for the grid-file contract. All grids have
``wall_layout = 1``: wall nodes inside the x range, selected by the grid
variable ``wall_node``.

    python create_unstructured_grids.py              # Hermes-3 test grids
    python create_unstructured_grids.py --benchmark  # and the benchmark grids

Existing files are kept unless ``-f`` is given, they were written for
another grid-format version ``unstructured_version`` (absent: 1) than the
installed zoidberg writes, or they have another ``wall_placement`` (absent:
0) than the script would write now (the Dirichlet walls are spread along x,
``wall_placement = 1``, unless the grid has no walls: 0). Restarts of a grid
are refused on a grid with another ``wall_placement``. Every grid uses a fixed seed, so regenerating gives
identical data (only the random grid_id attribute differs).
"""

import argparse
import functools
import importlib.util
import inspect
import os
import sys
import uuid
from pathlib import Path
from unittest import mock

import netCDF4
import numpy as np
import zoidberg.unstructured as zu
from zoidberg.field import Slab
from zoidberg.unstructured import (
    UnstructuredGrid,
    UnstructuredPoloidalGrid,
    build_grid_data,
    gmsh_planes,
    make_test_grid,
    make_unstructured_grid,
    write_unstructured,
)
from zoidberg.unstructured_parallel import trace_maps


class ThisField(Slab):
    """Same field as ``ThisField`` in ``grids/create_fci_grids.py``.

    Copied here because that script parses its arguments at import time.
    """

    def __init__(self, By, Byprime, xcentre, Bz=0.0):
        self.By = By
        self.Byprime = Byprime
        self.xcentre = xcentre
        self.Bz = Bz

    def Bxfunc(self, x, z, phi):
        return np.full(x.shape, 0.0)

    def Bzfunc(self, x, z, phi):
        return np.full(x.shape, self.Bz)

    def Byfunc(self, x, z, phi):
        return np.full(x.shape, self.By) + self.Byprime * np.sin(
            (x - self.xcentre) * 2.0 * np.pi
        )


# Structured grids: RectangularPoloidalGrid(nx, nz, Lx=1, Lz=1, Rcentre=2)
RSHIFT = 2.0
LX = 1.0
LZ = 1.0


def field():
    return ThisField(By=1.0, xcentre=RSHIFT, Byprime=-0.1)


def z0(nz):
    """Z of the first point of the structured grid with nz points, so that
    BOUT++'s z = 2 pi (Z - z0) / Lz matches the structured grid."""
    return -0.5 * LZ + 0.5 * LZ / nz


def _slab(nR, nZ, seed, jitter_dirs, periodic_R=False, **kwargs):
    """Jittered nR x nZ node slab on R in [1.5, 2.5], Z in the structured
    grid's range, periodic in Z"""
    return UnstructuredPoloidalGrid.slab(
        nR,
        nZ,
        LX,
        LZ,
        R0=RSHIFT - 0.5 * LX,
        Z0=z0(nZ),
        jitter=0.2,
        jitter_dirs=jitter_dirs,
        periodic_R=periodic_R,
        periodic_Z=True,
        seed=seed,
        **kwargs,
    )


def slab_y_poloidal():
    """Counterpart of MMS_slab_y (nx = 6 with MXG = 2, nz = 4): 6 x 8 nodes
    on R in [1.5, 2.5], periodic in Z. The field is straight, so every
    parallel map is an injection."""
    return _slab(6, 8, 100, "z")


def slab_bc_poloidal():
    """Counterpart of slab_with_BC (4 x 4 interior cells): 5 x 4 nodes, the
    smallest mesh that supports the order-4 parallel stencils (19 nodes).
    The field is straight, so every node solves the same 1D problem; a small
    mesh keeps the 256-plane golden-answer test fast."""
    return _slab(5, 4, 100, "z")


def slab_xz_poloidal(n):
    """Counterpart of MMS_slab_xz (n x n interior points): n x n nodes,
    doubly periodic. The MMS solutions are periodic in x and z, and
    ThisField is periodic in R with period Lx = 1."""
    return _slab(n, n, 200 + n, "rz", periodic_R=True)


def slab_xz_walls_poloidal(n):
    """Counterpart of MMS_slab_xz with its Dirichlet x walls: n + 1 node
    layers from R = 1.5 to 2.5 (nodes on both walls), periodic in Z. The wall
    nodes become Dirichlet nodes (dirichlet_walls=True)."""
    return _slab(n + 1, n, 300 + n, "rz", r_on_walls=True)


def annulus_poloidal(mesh_size):
    """Annulus with two curved walls, meshed with gmsh: a perturbed ellipse
    (R in [1.55, 2.49]) around an off-centre elliptic hole. The MMS solution
    of 2D-density-anomalous-fci is defined everywhere, so the domain shape
    is free; the wall nodes become Dirichlet nodes."""
    th = np.linspace(0.0, 2.0 * np.pi, 200, endpoint=False)
    outer = np.column_stack(
        (RSHIFT + 0.45 * np.cos(th) + 0.04 * np.cos(3 * th), 0.38 * np.sin(th))
    )
    inner = np.column_stack(
        (RSHIFT + 0.05 + 0.15 * np.cos(th), 0.02 + 0.12 * np.sin(th))
    )
    (plane,) = gmsh_planes([outer], [inner], mesh_size=mesh_size)
    return plane


# Closed Dommaschk grids (no Dirichlet walls, no parallel boundaries) -------

# Field and domain of examples/stellarator-3D (one field period, y-periodic)
DOMMASCHK_SYMMETRY = 5
DOMMASCHK_A1 = 2.0 + 0.08  # inner flux surface at the outboard midplane [m]
DOMMASCHK_A2 = 2.0 + 0.1  # outer flux surface [m]
# Tolerance of the end-point test of the field-line maps (see
# ``zoidberg.unstructured.build_grid_data``): the traced end points of nodes
# on the curved boundary lie on the true flux surface, a sagitta (about
# 0.03 mesh sizes) outside the straight-edged mesh, and would otherwise be
# parallel boundary hits. Half a triangle of tolerance is ample; the largest
# distance outside the mesh is checked against DOMMASCHK_MAX_OUTSIDE.
DOMMASCHK_DOMAIN_TOL = 0.05
DOMMASCHK_MAX_OUTSIDE = 0.1  # largest end point distance outside, mesh sizes


def _dommaschk_example():
    """The field and flux-surface helpers of the stellarator example"""
    example = Path(__file__).resolve().parents[2] / "examples" / "stellarator-3D"
    if str(example) not in sys.path:
        sys.path.insert(0, str(example))
    import dommaschk_label as dl

    return dl


@functools.lru_cache(maxsize=None)
def _dommaschk_surfaces(ny):
    """Traced flux surface lines (inner, outer) of ``ny`` planes: the Poincare
    trace is the slow part of the grid, and shared by grids of equal ny"""
    dl = _dommaschk_example()
    field = dl.field()
    ycoords = np.linspace(0.0, dl.YPERIOD, ny, endpoint=False)
    return tuple(
        dl.flux_surface_lines(field, ycoords, a)
        for a in (DOMMASCHK_A1, DOMMASCHK_A2)
    )


def _distance_outside(plane, points):
    """Distance of ``points`` (outside the mesh) from the boundary edges of
    the triangulated ``plane``"""
    tri = plane.triangles
    edges = np.sort(
        np.concatenate((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]])), axis=1
    )
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    bnd = uniq[counts == 1]
    p, q = plane.points[bnd[:, 0]], plane.points[bnd[:, 1]]
    d = q - p
    t = np.einsum("ijk,jk->ij", points[:, None, :] - p[None], d) / np.sum(
        d * d, axis=1
    )
    t = np.clip(t, 0.0, 1.0)
    closest = p[None] + t[..., None] * d[None]
    return np.min(np.linalg.norm(points[:, None, :] - closest, axis=2), axis=1)


def dommaschk_grid(filename, mesh_size, ny):
    """Closed Dommaschk grid for the conservation tests: the region between two
    traced flux surfaces, one field period of ``ny`` planes, triangles of size
    ``mesh_size`` with the unknowns at the dual-cell centroids (K2 conduction),
    all nodes evolving (``dirichlet_walls=False``: the boundary is zero-flux
    for the perpendicular operator) and no field line leaving the domain.

    The traced end points of boundary nodes lie a sagitta outside the
    straight-edged mesh. With the default domain tolerance they would be
    parallel boundary hits (about half of the boundary nodes: the control
    count stored as ``default_tol_hits``); the larger tolerance of
    DOMMASCHK_DOMAIN_TOL makes them interior points whose stencils
    extrapolate slightly. The grid records the number of hits with the
    default tolerance (``default_tol_hits``), the largest distance of an end
    point outside the mesh in mesh sizes (``max_outside_mesh_sizes``) and
    ``mesh_size``, so that the tests can show that the closedness check can
    fail. ``filename`` None: only the (empty) probe of ``write``.
    """
    if filename is None:
        # No Dirichlet walls: wall_placement 0. Skip the meshing and tracing
        # that the probe of wall_placement does not need
        raise _Probe(0)
    import zoidberg

    dl = _dommaschk_example()
    field = dl.field()
    ycoords = np.linspace(0.0, dl.YPERIOD, ny, endpoint=False)
    lines = _dommaschk_surfaces(ny)
    inner = dl.flux_surface_curves(field, ycoords, DOMMASCHK_A1, 400, lines[0])
    outer = dl.flux_surface_curves(field, ycoords, DOMMASCHK_A2, 400, lines[1])
    planes = gmsh_planes(
        outer,
        inner,
        mesh_size=mesh_size,
        centroid_dofs=True,
        dirichlet_walls=False,
        progress=False,
    )
    grid = UnstructuredGrid(planes, ycoords, dl.YPERIOD, dirichlet_walls=False)

    # Control: field lines of the same planes with the default tolerance
    maps = trace_maps(grid, field, progress=False)
    default_hits = 0
    outside = 0.0
    for name, sign in (("forward", +1), ("backward", -1)):
        hit = maps[f"{name}_hit"] != 0
        default_hits += int(hit.sum())
        for j in range(ny):
            if hit[j].any():
                end = np.column_stack(
                    (maps[f"{name}_R"][j][hit[j]], maps[f"{name}_Z"][j][hit[j]])
                )
                d = _distance_outside(planes[(j + sign) % ny], end)
                outside = max(outside, float(d.max()))
    if default_hits == 0:
        raise RuntimeError(
            "no wall hits with the default domain tolerance: the grid does not "
            "test that the tolerance closes the domain"
        )
    if outside > DOMMASCHK_MAX_OUTSIDE * mesh_size:
        raise RuntimeError(
            f"field-line end points up to {outside / mesh_size:.3f} mesh sizes "
            f"outside the mesh (limit {DOMMASCHK_MAX_OUTSIDE}): not a sagitta"
        )

    data, stats = build_grid_data(
        grid,
        field,
        dagp_extra=4,
        processes=2,
        map_walls=True,
        near_wall_hits=False,
        perp_walls=True,
        domain_tol=DOMMASCHK_DOMAIN_TOL,
        progress=False,
    )
    # Closed: no parallel boundary hit, cell or leg
    for name in ("forward", "backward"):
        xt = np.asarray(data[f"{name}_xt_prime"])[1:-1, :, 0]
        n_hits = int(np.sum((xt < 0) | (xt >= grid.nx)))
        if n_hits:
            raise RuntimeError(f"{n_hits} {name} wall hits: the grid is not closed")
    data["flux_label"] = grid.to3d(
        [dl.FluxLabel(lines=lines)(p.dof[:, 0], p.dof[:, 1], j)
         for j, p in enumerate(planes)]
    )
    write_unstructured(filename, grid, data)
    with netCDF4.Dataset(filename, "a") as f:
        f.mesh_size = float(mesh_size)
        f.default_tol_hits = int(default_hits)
        f.max_outside_mesh_sizes = float(outside / mesh_size)
        f.domain_tol = float(DOMMASCHK_DOMAIN_TOL)


# Grid-format version that the installed zoidberg writes (files and
# zoidberg versions without it: 1)
UNSTRUCTURED_VERSION = getattr(zu, "UNSTRUCTURED_VERSION", 1)


def file_version(filename):
    """unstructured_version of an existing grid file (absent: 1)"""
    with netCDF4.Dataset(filename) as f:
        if "unstructured_version" not in f.variables:
            return 1
        return int(f["unstructured_version"][...])


def file_wall_placement(filename):
    """wall_placement of an existing grid file (absent: 0)"""
    with netCDF4.Dataset(filename) as f:
        if "wall_placement" not in f.variables:
            return 0
        return int(f["wall_placement"][...])


class _Probe(Exception):
    pass


def expected_wall_placement(build):
    """wall_placement that ``build`` would write: the grid is constructed (its
    layout fixes the placement) but the grid data is not computed."""

    def stop(grid, *args, **kwargs):
        raise _Probe(int(grid.walls_spread))

    # make_test_grid sorts its keyword arguments by this signature
    stop.__signature__ = inspect.signature(zu.build_grid_data)
    with mock.patch.object(zu, "build_grid_data", stop):
        try:
            build(None)
        except _Probe as probe:
            return probe.args[0]
    raise RuntimeError("build did not construct a zoidberg grid")


def file_attrs_differ(filename, expected):
    """Names of the global attributes of ``filename`` that are absent or differ
    from the ``expected`` values (floats: relative 1e-12)"""
    with netCDF4.Dataset(filename) as f:
        return [
            k
            for k, v in expected.items()
            if k not in f.ncattrs() or not np.isclose(f.getncattr(k), v, rtol=1e-12)
        ]


def write(filename, force, build, attrs=None):
    """Create ``filename`` with ``build(name)`` unless a current file exists.
    ``attrs``: global attributes that ``build`` writes; a file with other
    values (or without them) is regenerated"""
    if filename.exists() and not force:
        version = file_version(filename)
        if version != UNSTRUCTURED_VERSION:
            print(
                filename,
                f"exists with unstructured_version = {version} (zoidberg writes "
                f"{UNSTRUCTURED_VERSION}): regenerating",
            )
        elif file_wall_placement(filename) != expected_wall_placement(build):
            print(filename, "exists with another wall_placement: regenerating")
        elif attrs and file_attrs_differ(filename, attrs):
            print(filename, "exists with other", file_attrs_differ(filename, attrs))
            print("  attributes: regenerating")
        else:
            print(filename, "exists")
            return
    tmpname = filename.parent / f".{uuid.uuid4()}.nc"
    build(str(tmpname))
    os.replace(tmpname, filename)
    print("Created", filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-f", "--force", action="store_true", help="overwrite grids")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="also the grids of the benchmark tests (ctest -L benchmark)",
    )
    args = parser.parse_args()

    here = Path(__file__).resolve().parent

    folder = here / "US_slab_y"
    folder.mkdir(exist_ok=True)
    for ny in (16, 32, 64):
        write(
            folder / f"US_slab_y_{ny}.fci.grid.nc",
            args.force,
            # K2 although the unknowns are not the dual-cell centroids: the
            # 1D conduction test measures its order along y
            # dirichlet_walls=False: keep the grids of the former default
            lambda fn, ny=ny: make_unstructured_grid(
                fn,
                slab_y_poloidal(),
                field(),
                ny=ny,
                Ly=2.0 * np.pi,
                k2=True,
                dirichlet_walls=False,
            ),
        )

    folder = here / "US_slab_xz"
    folder.mkdir(exist_ok=True)
    for n in (16, 32):
        write(
            folder / f"US_slab_xz_{n}.fci.grid.nc",
            args.force,
            # dirichlet_walls=False: periodic in R (True would raise)
            lambda fn, n=n: make_unstructured_grid(
                fn,
                slab_xz_poloidal(n),
                field(),
                ny=1,
                Ly=2.0 * np.pi,
                dirichlet_walls=False,
            ),
        )

    folder = here / "US_slab_xz_walls"
    folder.mkdir(exist_ok=True)
    for n in (16, 32):
        write(
            folder / f"US_slab_xz_walls_{n}.fci.grid.nc",
            args.force,
            lambda fn, n=n: make_unstructured_grid(
                fn,
                slab_xz_walls_poloidal(n),
                field(),
                ny=1,
                Ly=2.0 * np.pi,
                dirichlet_walls=True,
            ),
        )

    folder = here / "US_slab_with_BC"
    folder.mkdir(exist_ok=True)
    for ny in (256,):
        write(
            folder / f"US_slab_with_BC_{ny}.fci.grid.nc",
            args.force,
            # dirichlet_walls=False: keep the grids of the former default
            lambda fn, ny=ny: make_unstructured_grid(
                fn,
                slab_bc_poloidal(),
                field(),
                ny=ny,
                Ly=100.0,
                walls_y=True,
                dirichlet_walls=False,
            ),
        )

    folder = here / "US_closed"
    folder.mkdir(exist_ok=True)
    # Closed field lines (sheared Slab, no wall hits) with genuine
    # interpolation: the BOUT-dev MMS strip, used for conservation tests
    write(
        folder / "US_closed_16.fci.grid.nc",
        args.force,
        # K2 (no walls): its conservation is tested as the default method
        lambda fn: make_test_grid("bout_mms", 16, filename=fn, k2=True),
    )

    folder = here / "US_cyl_walls"
    folder.mkdir(exist_ok=True)
    # Cylindrical annulus with a sheared field (field lines move in Z and
    # the maps interpolate) and Dirichlet walls in R: near-wall nodes
    # exchange parallel heat with the wall nodes through their
    # interpolation stencils (wall-exchange accounting test)
    write(
        folder / "US_cyl_walls_16.fci.grid.nc",
        args.force,
        lambda fn: make_test_grid(
            "bout_mms_cyl_sheared",
            16,
            filename=fn,
            dirichlet_walls=True,
        ),
    )

    folder = here / "US_annulus"
    if importlib.util.find_spec("gmsh") is None:
        print("gmsh not found: skipping", folder.name)
    else:
        folder.mkdir(exist_ok=True)
        for n in (16, 32):
            write(
                folder / f"US_annulus_{n}.fci.grid.nc",
                args.force,
                lambda fn, n=n: make_unstructured_grid(
                    fn,
                    annulus_poloidal(1.0 / n),
                    field(),
                    ny=1,
                    Ly=2.0 * np.pi,
                    dirichlet_walls=True,
                ),
            )

    folder = here / "US_dommaschk"
    if importlib.util.find_spec("gmsh") is None:
        print("gmsh not found: skipping", folder.name)
    else:
        folder.mkdir(exist_ok=True)
        # Closed Dommaschk grids of the conservation tests: mesh size [mm]
        # and planes per field period (8 mm: 69 s, ny 16 twice as long). The
        # refined grids are used only by the advection benchmark
        dommaschk = [("8mm", 8e-3, 8)]
        if args.benchmark:
            dommaschk += [("8mm", 8e-3, 16), ("5.66mm", 5.66e-3, 8)]
        for label, mesh_size, ny in dommaschk:
            write(
                folder / f"US_dommaschk_{label}_ny{ny}.fci.grid.nc",
                args.force,
                lambda fn, h=mesh_size, ny=ny: dommaschk_grid(fn, h, ny),
                # A change of the mesh size or of the end-point tolerance
                # makes a different grid
                attrs={"mesh_size": mesh_size, "domain_tol": DOMMASCHK_DOMAIN_TOL},
            )

    print("Finished creating unstructured grids")


if __name__ == "__main__":
    main()
