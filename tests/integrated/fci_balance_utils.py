"""Particle and energy balance with sheath fluxes for the FCI golden-answer
and reference-input tests (structured and unstructured)."""

import shutil
from pathlib import Path

import netCDF4
import numpy as np
from boutdata.collect import collect
from boututils.run_wrapper import launch_safe, shell


def limit_free(fm, fc, ratio=0.1):
    """sheath_boundary_fci limitFree, mode 1: exponential extrapolation for
    fm >= ratio * fc, Neumann for fm <= 0 or fc <= 0, linear in fm between"""
    with np.errstate(divide="ignore", invalid="ignore"):
        ramp = fc + (fc / ratio - fc) * (fm / (ratio * fc))
        return np.where(
            (fc <= 0) | (fm <= 0), fc, np.where(fm >= ratio * fc, fc**2 / fm, ramp)
        )


def bohm_speed(c, u, smoothing):
    return 0.5 * (c + u + np.sqrt((c - u) ** 2 + (smoothing * c) ** 2))


def check_case(name, options, smoothing, args, nproc, ion_p_div_v=False):
    """Run ``name`` and check the particle and thermal-energy balance with the
    sheath fluxes at the two walls (y boundaries) and the Bohm condition.
    ``ion_p_div_v``: the ion pressure equation uses the P div V form
    (``p_div_v = true``). Returns (ok, wall Mach numbers)."""
    path = Path(name)
    path.mkdir(exist_ok=True)
    shutil.copy("data/BOUT.inp", path / "BOUT.inp")
    shell(f"rm -f {name}/BOUT.dmp.*.nc")
    cmd = (
        f"../../../hermes-3 -d {name} {args} sheath_boundary_fci:diagnose=true "
        f"h+:diagnose=true e:diagnose=true {options}"
    )
    status, out = launch_safe(cmd, nproc=nproc, pipe=True)
    (path / "run.log").write_text(out)
    if status:
        print(f"{name}: run failed\n{out}")
        return False, None

    def get(var):
        return collect(var, path=name, info=False, xguards=False, yguards=False)

    with netCDF4.Dataset(path / "BOUT.dmp.0.nc") as d:
        mxg, myg = int(d["MXG"][...]), int(d["MYG"][...])
        geo = {
            v: np.asarray(d[v][:])[mxg:-mxg, myg:-myg, :]
            for v in ("J", "dx", "dy", "dz", "g_22")
        }
    dV = geo["J"] * geo["dx"] * geo["dy"] * geo["dz"]
    area = geo["J"] * geo["dx"] * geo["dz"] / np.sqrt(geo["g_22"])

    def total(f):
        return np.sum(f * dV, axis=(1, 2, 3))

    N, Pi, Pe, V = get("Nh+"), get("Ph+"), get("Pe"), get("Vh+")
    Ti, Te = Pi / N, Pe / N
    particle_flux = 0.0
    pressure_flux = {"h+": 0.0, "e": 0.0}
    mach = []
    for c, m in (
        (-1, -2),
        (0, 1),
    ):  # upper and lower wall: boundary cell, its neighbour

        def face(f, c=c, m=m):
            return 0.5 * (f[:, :, c] + limit_free(f[:, :, m], f[:, :, c]))

        sound = np.sqrt(face(Ti) + face(Te))
        v_sheath = bohm_speed(sound, abs(V[:, :, c]), smoothing)
        A = area[None, :, c]
        particle_flux = particle_flux + np.sum(face(N) * v_sheath * A, axis=(1, 2))
        # Zero current: the electron sheath velocity equals the ion one
        pressure_flux["h+"] = pressure_flux["h+"] + np.sum(
            face(Pi) * v_sheath * A, axis=(1, 2)
        )
        pressure_flux["e"] = pressure_flux["e"] + np.sum(
            face(Pe) * v_sheath * A, axis=(1, 2)
        )
        mach.append(float((v_sheath / sound)[-1].mean()))

    errors = {}
    source = total(get("SNh+"))
    errors["particles"] = (total(get("ddt(Nh+)")) - (source - particle_flux)) / source
    for sp in ("h+", "e"):
        lhs = 1.5 * total(get(f"ddt(P{sp})"))
        src = 1.5 * total(get(f"SP{sp}"))
        if sp == "h+" and ion_p_div_v:
            rhs = src - 1.5 * pressure_flux[sp] + total(get(f"E{sp}_PdivV"))
        else:
            rhs = src - 2.5 * pressure_flux[sp] + total(get(f"E{sp}_VgradP"))
        errors[f"thermal energy {sp}"] = (lhs - rhs) / abs(src)

    ok = True
    for key, err in errors.items():
        worst = np.max(abs(err[1:]))  # t = 0: no RHS evaluated yet
        print(f"{name}: {key} balance, largest relative error {worst:.2e}")
        if worst > 1e-10:
            print(f"{name}: {key} balance not closed")
            ok = False
    print(
        f"{name}: sheath-face Mach number (upper, lower wall) {mach[0]:.4f}, {mach[1]:.4f}"
    )
    if min(mach) < 1.0 - 1e-12 or abs(mach[0] - mach[1]) > 1e-4:
        print(f"{name}: Bohm condition violated or asymmetric")
        ok = False
    return ok, mach
