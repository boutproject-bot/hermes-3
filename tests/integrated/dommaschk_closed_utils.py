"""Helpers of the closed-system conservation tests on Dommaschk unstructured
grids (``conservation-closed-fci-unstructured`` and
``conservation-closed-advection-fci-unstructured``).

The grids (``grids/fci_unstructured/US_dommaschk``) are the region between two
traced flux surfaces of a stellarator field with all nodes evolving and no field
line leaving the domain, so that the system is closed: no sheath, no parallel
boundary, no perpendicular wall flux, no sources.

The conserved quantities are sums with the cell measure

    V = dy * dagp_us_volume

(the measure of the support-operator conduction and of the perpendicular
operator). It is not ``J dx dy dz``: on unstructured grids J is the length
``sqrt(g_22)`` of the field-line element and not a volume, so the volume
weights of the structured balance tests (``fci_balance_utils``) must not be
used here.

Total particles are ``sum V N``; total energy is
``sum V (3/2 P + NV^2 / (2 AA N))`` (AA from the input; Hermes-3 normalised units, common to all
terms, so relative changes need no conversion).
"""

import json
import sys
from pathlib import Path

import netCDF4
import numpy as np
from boutdata.collect import collect
from boututils.run_wrapper import launch_safe, shell

GRIDS = "../../../grids/fci_unstructured/US_dommaschk/"


def grid_file(label, ny):
    return GRIDS + f"US_dommaschk_{label}_ny{ny}.fci.grid.nc"


class Grid:
    """The arrays of a grid file that the checks use (x guard cells are
    padding columns, ``wall_node = -1``)"""

    def __init__(self, filename):
        self.filename = filename
        with netCDF4.Dataset(filename) as g:
            self.wall_node = np.asarray(g["wall_node"][:])[:, :, 0]
            self.volume = np.asarray(g["dy"][:] * g["dagp_us_volume"][:])[:, :, 0]
            self.length = np.sqrt(np.asarray(g["g_22"][:]))[:, :, 0]  # J
            self.xt = {
                d: np.asarray(g[f"{d}_xt_prime"][:])[:, :, 0]
                for d in ("forward", "backward")
            }
            self.cell_number = {
                d: np.asarray(g[f"{d}_cell_number"][:])
                for d in ("forward", "backward")
            }
            self.leg_boundary_number = {
                d: np.asarray(g[f"{d}_leg_boundary_number"][:])
                for d in ("forward", "backward")
            }
            self.attrs = {
                k: g.getncattr(k)
                for k in (
                    "mesh_size",
                    "default_tol_hits",
                    "max_outside_mesh_sizes",
                    "domain_tol",
                )
            }
        self.nx = self.wall_node.shape[0]
        self.evolving = self.wall_node == 0

    def closedness_problems(self, max_outside=0.1, domain_tol=None, mesh_size=None):
        """Everything that makes the grid not closed, as a list of strings
        (empty: closed). Closed means: no field line from a node leaves the
        domain (no parallel boundary point, cell or leg), no Dirichlet wall
        node, and the control with the default end-point tolerance did see
        hits (so that the zero hits are due to the tolerance, which is itself
        limited to a sagitta of the mesh edges)."""
        problems = []
        for d in ("forward", "backward"):
            # BOUT++ makes a parallel boundary point where the map leaves
            # xstart..xend (1..nx-2); zoidberg writes the sentinels -1 and
            # nx there, which this test includes
            xt = self.xt[d][1:-1]
            n = int(np.sum((xt < 1) | (xt > self.nx - 2)))
            if n:
                problems.append(f"{n} {d} field-line hits")
            n = int(np.sum(self.cell_number[d] != -1))
            if n:
                problems.append(f"{n} {d} parallel boundary cells")
            n = int(np.sum(self.leg_boundary_number[d] != -1))
            if n:
                problems.append(f"{n} {d} parallel boundary legs")
        # Padding columns hold -1: only walls (> 0) are a problem
        n = int(np.sum(self.wall_node > 0))
        if n:
            problems.append(f"{n} Dirichlet wall nodes")
        # The grid is the one the test is written for (the cache is
        # regenerated when they change)
        for name, expected in (("domain_tol", domain_tol), ("mesh_size", mesh_size)):
            if expected is not None and not np.isclose(self.attrs[name], expected):
                problems.append(f"{name} {self.attrs[name]} is not {expected}")
        if not self.attrs["default_tol_hits"] > 0:
            problems.append("no hits with the default tolerance (control)")
        if not self.attrs["max_outside_mesh_sizes"] <= max_outside:
            problems.append(
                f"end points {self.attrs['max_outside_mesh_sizes']:.3f} mesh sizes "
                f"outside the mesh (limit {max_outside})"
            )
        return problems


def run_hermes(name, gridfile, source_input, options=""):
    """Run Hermes-3 in directory ``name`` with a copy of ``source_input`` and
    command-line ``options``; returns the log and exits on failure"""
    path = Path(name)
    path.mkdir(exist_ok=True)
    path.joinpath("BOUT.inp").write_text(Path(source_input).read_text())
    shell(f"rm -f {name}/BOUT.dmp.*.nc")
    status, out = launch_safe(
        f"../../../hermes-3 -d {name} mesh:file={gridfile} {options}",
        nproc=1,
        pipe=True,
    )
    path.joinpath("run.log").write_text(out)
    if status:
        print(f"{name}: run failed\n{out}")
        sys.exit(1)
    return out


class Run:
    """Outputs of a run on the evolving nodes (arrays ``(t, node)``); the
    diagnostics at output 0 are the right-hand side of the initial state"""

    def __init__(self, name, grid, AA=1.0):
        self.name, self.grid, self.AA = name, grid, AA
        self._cache = {}
        self.ev = grid.evolving
        self.V = grid.volume[self.ev]
        self.t = collect("t_array", path=name, info=False)

    def get(self, var):
        """Variable on the evolving nodes (read once)"""
        if var not in self._cache:
            f = collect(var, path=self.name, info=False, xguards=True, yguards=False)
            self._cache[var] = f[:, :, :, 0][:, self.ev]
        return self._cache[var]

    def tot(self, f, weight=None):
        return np.sum(f * (self.V if weight is None else weight), axis=-1)

    def instantaneous(self, f):
        """|sum V f| / sum V|f| at each output"""
        return np.abs(self.tot(f)) / self.tot(np.abs(f))

    def cumulative(self, rate):
        """Time integral of ``rate`` (one value per output) at each output,
        trapezoid rule over the outputs"""
        return np.concatenate(
            ([0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(self.t)))
        )

    def contents(self, weight=None):
        """Total particles, thermal and kinetic energy at each
        output, optionally with another cell weight"""
        N, P, NV = self.get("Nh+"), self.get("Ph+"), self.get("NVh+") if self.has(
            "NVh+"
        ) else None
        out = {"N": self.tot(N, weight), "Eth": self.tot(1.5 * P, weight)}
        out["Ekin"] = (
            self.tot(NV**2 / (2 * self.AA * N), weight)
            if NV is not None
            else np.zeros_like(out["N"])
        )
        out["E"] = out["Eth"] + out["Ekin"]
        out["minN"], out["minP"] = float(N.min()), float(P.min())
        out["stdN"] = np.std(N[-1]) / np.std(N[0])
        out["stdP"] = np.std(P[-1]) / np.std(P[0])
        return out

    def has(self, var):
        with netCDF4.Dataset(f"{self.name}/BOUT.dmp.0.nc") as f:
            return var in f.variables


def drift(c):
    """Largest |c(t) - c(0)| / c(0)"""
    return float(np.max(np.abs(c - c[0])) / c[0])


def instantaneous_sums(run):
    """Round-off check of the non-advective terms: |sum V f| / sum V|f| of
    conduction, perpendicular particle diffusion, perpendicular energy
    diffusion (3/2 SP - conduction) and perpendicular momentum diffusion
    (if the momentum is evolved), maximum over the outputs (output 0
    included)"""
    Ec, SN, SP = run.get("Eh+_cond"), run.get("SNh+"), run.get("SPh+")
    out = {
        "conduction": run.instantaneous(Ec).max(),
        "perp_N": run.instantaneous(SN).max(),
        "perp_E": run.instantaneous(1.5 * SP - Ec).max(),
    }
    if run.has("SNVh+"):
        out["perp_NV"] = run.instantaneous(run.get("SNVh+")).max()
    return {k: float(v) for k, v in out.items()}


def energy_terms(run):
    """Rates of the terms of the total energy (arrays over outputs, relative
    to nothing: ``sum V f``) from the diagnostics of one run (diagnose = true).

    With the evolved-variable right-hand sides ``ddt`` and the perpendicular
    sources ``S`` (anomalous diffusion), V the velocity and E_VgradP the work
    exchange ``V Grad_par P``:

    - ``conduction``       Eh+_cond
    - ``perp_thermal``     3/2 SP - Eh+_cond
    - ``perp_kinetic``     V SNV - AA V^2 SN / 2
    - ``adv_N``            ddt(N) - SN   (particles)
    - ``adv_thermal``      3/2 (ddt(P) - SP) - E_VgradP
    - ``adv_kinetic``      V (ddt(NV) - SNV) + E_VgradP - V^2 (ddt(N) - SN) / 2
    - ``work``             E_VgradP, which is in neither of the two advective
                           parts: it is removed from the kinetic energy and
                           added to the thermal energy by the same field
    - ``total``            V ddt(NV) - V^2 ddt(N) / 2 + 3/2 ddt(P), the rate
                           of the total energy in the same units
    """
    N, NV = run.get("Nh+"), run.get("NVh+")
    AA = run.AA
    V = NV / (AA * N)
    dN, dP, dNV = (run.get(f"ddt({s}h+)") for s in ("N", "P", "NV"))
    SN, SP, SNV = (run.get(f"S{s}h+") for s in ("N", "P", "NV"))
    Ec, Evg = run.get("Eh+_cond"), run.get("Eh+_VgradP")
    parts = {
        "conduction": Ec,
        "perp_thermal": 1.5 * SP - Ec,
        "perp_kinetic": V * SNV - 0.5 * AA * V**2 * SN,
        "adv_N": dN - SN,
        "perp_N": SN,
        "adv_thermal": 1.5 * (dP - SP) - Evg,
        "adv_kinetic": V * (dNV - SNV) + Evg - 0.5 * AA * V**2 * (dN - SN),
        "work": Evg,
        "total": V * dNV - 0.5 * AA * V**2 * dN + 1.5 * dP,
        "total_N": dN,
    }
    return {
        k: (run.tot(v), run.tot(np.abs(v))) for k, v in parts.items()
    }  # (sum V f, sum V |f|)


def species_option(inputfile, option, section="h+"):
    """Value of ``option`` in ``[section]`` of a BOUT.inp as a float"""
    current = None
    for line in Path(inputfile).read_text().splitlines():
        line = line.split("#")[0].strip()
        if line.startswith("["):
            current = line.strip("[]")
        elif current == section and line.replace(" ", "").startswith(option + "="):
            return float(line.split("=")[1])
    raise ValueError(f"{option} not set in [{section}] of {inputfile}")


def write_json(filename, data):
    Path(filename).write_text(json.dumps(data, indent=1, sort_keys=True))
