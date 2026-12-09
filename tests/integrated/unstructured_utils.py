"""Helpers for the ``*-fci-unstructured`` tests.

Each unstructured test reuses the input file of its structured counterpart
(``../<name>-fci/data/BOUT.inp``) and writes ``data/BOUT.inp`` from it at
run time, so the two tests can never drift apart. Changes:

- The ``precomputed`` XZ interpolation required on unstructured grids is
  selected (``MXG = MYG = 1`` come from the grid file).
- On unstructured grids BOUT++'s index coordinates ``x`` and ``z`` are not
  geometric: nodes are stored along x and ``nz = 1``. Expressions using
  ``x`` or ``z`` are parsed with sympy and rewritten in terms of ``xu`` and
  ``zu``, which are defined from the grid coordinates ``R`` and ``Z`` via
  ``[input:grid_variables]``. Each rewritten expression is checked numerically
  against the original.

The grids have ``wall_layout = 1``: every node, Dirichlet wall nodes
included, lies in the x range ``xstart..xend``, and the x guard cells
(``MXG = 1``) are padding. Select nodes by the grid variable ``wall_node``
(0 evolving, 1 inner wall, 2 outer wall, -1 padding) with
:func:`wall_node`, :func:`evolving_nodes` and :func:`wall_nodes`, not by
slicing off guard cells.
"""

import re
import sys
from pathlib import Path

import netCDF4
import numpy as np
import sympy as sp
from boutdata.mms import exprToStr

_KEY_VALUE = re.compile(r"^(\s*)([^\s=#\[]+)(\s*=\s*)(.*?)(\s*(?:#.*)?)$")
_SECTION = re.compile(r"^\s*\[([^\]]+)\]")

X, Y, Z, T = sp.symbols("x y z t")


def wall_node(gridfile):
    """Return the ``wall_node`` variable of an unstructured grid file as an
    integer (x, y) array, x guard cells included (as collected with
    ``xguards=True``), y guard cells excluded: 0 evolving node, 1 inner wall
    node, 2 outer wall node, -1 padding. (BOUT++ refuses grids without
    ``wall_layout = 1``.)
    """
    with netCDF4.Dataset(gridfile) as grid:
        node = np.asarray(grid["wall_node"][:])
    # Unstructured grids have nz = 1
    return node[:, :, 0]


def evolving_nodes(gridfile):
    """Boolean (x, y) mask of the evolving nodes of ``gridfile``, see
    :func:`wall_node`."""
    return wall_node(gridfile) == 0


def wall_nodes(gridfile):
    """Boolean (x, y) mask of the Dirichlet wall nodes of ``gridfile``, see
    :func:`wall_node`."""
    return wall_node(gridfile) > 0


def cell_volume(gridfile):
    """Physical cell volume ``dy * dagp_us_volume`` of each node of
    ``gridfile`` as an (x, y) array, laid out as :func:`wall_node`."""
    with netCDF4.Dataset(gridfile) as grid:
        return np.asarray(grid["dy"][:] * grid["dagp_us_volume"][:])[:, :, 0]


XU, ZU = sp.symbols("xu zu")


def _rewrite(value: str):
    """Return ``value`` rewritten in terms of xu, zu, or None if it does not
    use the symbols x or z (or is not a plain sympy-parsable expression)."""
    if not re.search(r"(?<![\w:`])[xz](?![\w:`])", value):
        return None
    try:
        expr = sp.sympify(
            value.replace("^", "**"), locals={"x": X, "y": Y, "z": Z, "t": T}
        )
    except (sp.SympifyError, SyntaxError, TypeError):
        return None
    if not expr.free_symbols & {X, Z}:
        return None
    new = exprToStr(expr.subs({X: XU, Z: ZU}, simultaneous=True))

    # Numerical check: the new string, read back with xu -> x, zu -> z,
    # must give the same values as the original.
    back = sp.sympify(new.replace("^", "**"), locals={"xu": X, "zu": Z, "y": Y, "t": T})
    rng = np.random.default_rng(0)
    f0 = sp.lambdify((X, Y, Z, T), expr, "numpy")
    f1 = sp.lambdify((X, Y, Z, T), back, "numpy")
    for _ in range(20):
        p = rng.uniform(0.0, 6.0, 4)
        a, b = float(f0(*p)), float(f1(*p))
        if not np.isclose(a, b, rtol=1e-12, atol=1e-14 * max(1.0, abs(a))):
            raise ValueError(f"Rewriting changed the expression: {value!r} -> {new!r}")
    return new


# BOUT++ index coordinates x, z of the structured slab grids (R in [1.5, 2.5],
# Z periodic with period 1) in terms of the unstructured grid geometry
SLAB_XU = "gridvar:R - 1.5"
SLAB_ZU = "6.28318530717959*(gridvar:Z + 0.5)"


def setup(structured_test: str, dirichlet_nodes: bool = False):
    """Write ``data/BOUT.inp`` of the running unstructured runtest from the
    input of its structured slab counterpart ``../<structured_test>``, see
    :func:`make_unstructured_input`. Returns the rewritten option names."""
    return make_unstructured_input(
        structured_test,
        xu=SLAB_XU,
        zu=SLAB_ZU,
        here=Path(sys.argv[0]).resolve().parent,
        dirichlet_nodes=dirichlet_nodes,
    )


def make_unstructured_input(
    structured_test: str, xu: str, zu: str, here: Path, dirichlet_nodes: bool = False
):
    """Write ``here/data/BOUT.inp`` from ``../<structured_test>/data/BOUT.inp``,
    with the precomputed XZ interpolation, the index coordinates rewritten in
    grid variables and ``solver:type = pvode`` unless a solver type is set.

    Parameters
    ----------
    structured_test : str
        Name of the structured test directory (sibling of ``here``)
    xu, zu : str
        BOUT++ expressions for BOUT's index coordinates ``x`` and ``z`` of the
        structured grid in terms of ``gridvar:R`` and ``gridvar:Z``
    here : Path
        Directory of the unstructured test
    dirichlet_nodes : bool
        Grid has Dirichlet wall nodes: use the ``dirichlet_node`` boundary
        condition (value at each wall node) instead of ``dirichlet`` (value
        half way to the interior)
    """
    source = here.parent / structured_test / "data" / "BOUT.inp"
    lines = source.read_text().splitlines()
    if any(
        (m := _SECTION.match(line)) and m.group(1).strip().endswith("xzinterpolation")
        for line in lines
    ):
        raise ValueError(f"{source} already sets an XZ interpolation")

    out = []
    section = ""
    rewritten = []
    mesh_done = False
    solver_type = False
    solver_header = None
    for line in lines:
        m = _SECTION.match(line)
        if m:
            section = m.group(1).strip()
            out.append(line)
            if section == "solver" and solver_header is None:
                solver_header = len(out)
            if section == "mesh":
                # MXG = MYG = 1 are read from the grid file
                out += [
                    "",
                    "[mesh:paralleltransform:xzinterpolation]",
                    "type = precomputed",
                    "",
                    "[mesh]",
                ]
                mesh_done = True
            continue
        m = _KEY_VALUE.match(line)
        if m and not line.lstrip().startswith("#"):
            indent, key, eq, value, comment = m.groups()
            solver_type |= section == "solver" and key == "type"
            if dirichlet_nodes and key.startswith("bndry_") and "dirichlet(" in value:
                value = value.replace("dirichlet(", "dirichlet_node(")
                line = f"{indent}{key}{eq}{value}{comment}"
            new = _rewrite(value)
            if new is not None:
                out.append(f"{indent}{key}{eq}{new}{comment}")
                rewritten.append(f"{section}:{key}")
                continue
        out.append(line)
    if not mesh_done:
        out += [
            "",
            "[mesh:paralleltransform:xzinterpolation]",
            "type = precomputed",
        ]
    if not solver_type:
        # The default solver is CVODE when BOUT++ has SUNDIALS; the CI has
        # only PVODE, so use it everywhere
        if solver_header is None:
            out += ["", "[solver]", "type = pvode"]
        else:
            out.insert(solver_header, "type = pvode")

    header = [
        f"# Generated by unstructured_utils.py from ../{structured_test}/data/BOUT.inp",
        "# Do not edit: edit the structured input instead.",
        "",
    ]
    if rewritten:
        # Only defined when used: Hermes-3 stops on unused options
        header += [
            "# BOUT++ index coordinates of the structured grid, from the grid geometry",
            f"xu = {xu}",
            f"zu = {zu}",
            "",
        ]
        out += ["", "[input:grid_variables]", "R = field3d", "Z = field3d", ""]
    out = header + out

    data = here / "data"
    data.mkdir(exist_ok=True)
    (data / "BOUT.inp").write_text("\n".join(out))
    return rewritten
