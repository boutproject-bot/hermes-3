"""Grid cache of create_unstructured_grids.py: a cached file is current only if
its grid-format version unstructured_version (absent = 1) is the one zoidberg
writes and its wall_placement (absent = 0) is the one the script would write
now (the expected placement is derived from zoidberg, not hard-coded).

    python -m pytest -o cache_dir=<dir> test_grid_cache.py
"""

import importlib.util
import os
from pathlib import Path

import netCDF4
import numpy as np
import pytest
from zoidberg.unstructured import make_unstructured_grid

spec = importlib.util.spec_from_file_location(
    "cug", Path(__file__).resolve().parent / "create_unstructured_grids.py"
)
cug = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cug)


def builder(walls, placement="spread"):
    # Tiny grid (4 x 5 nodes, 1 plane); walls=False: no Dirichlet walls
    def build(fn):
        poloidal = (cug.slab_xz_walls_poloidal if walls else cug.slab_xz_poloidal)(4)
        make_unstructured_grid(
            fn,
            poloidal,
            cug.field(),
            ny=1,
            Ly=2.0 * np.pi,
            dirichlet_walls=walls,
            wall_placement=placement,
        )

    return build


def placement(fn):
    with netCDF4.Dataset(fn) as f:
        return int(f["wall_placement"][...]) if "wall_placement" in f.variables else 0


def wall_x(fn):
    """x indices of the wall nodes, from the file's wall_node variable"""
    with netCDF4.Dataset(fn) as f:
        return np.flatnonzero(np.asarray(f["wall_node"][:, 0, 0]) > 0)


def inode(fn):
    return os.stat(fn).st_ino


def strip_placement(fn):
    """Rewrite the file without wall_placement (a file of the old script)"""
    strip_variable(fn, "wall_placement")


def version(fn):
    with netCDF4.Dataset(fn) as f:
        if "unstructured_version" not in f.variables:
            return 1
        return int(f["unstructured_version"][...])


def strip_variable(fn, removed):
    """Rewrite the file without the variable ``removed``"""
    tmp = fn.with_suffix(".tmp")
    with netCDF4.Dataset(fn) as src, netCDF4.Dataset(tmp, "w") as dst:
        dst.setncatts({a: src.getncattr(a) for a in src.ncattrs()})
        for name, d in src.dimensions.items():
            dst.createDimension(name, None if d.isunlimited() else len(d))
        for name, v in src.variables.items():
            if name == removed:
                continue
            out = dst.createVariable(name, v.dtype, v.dimensions)
            out.setncatts({a: v.getncattr(a) for a in v.ncattrs()})
            out[...] = v[...]
    os.replace(tmp, fn)


def test_spread_expected(tmp_path):
    fn = tmp_path / "w.nc"
    cug.write(fn, False, builder(True))
    # independent invariant: the walls are not all at the x ends
    nwall = len(wall_x(fn))
    assert placement(fn) == 1
    assert wall_x(fn)[0] > 0 or wall_x(fn)[-1] < 19
    assert nwall == 8  # 2 wall layers of 4 nodes


def test_ends_file_regenerated(tmp_path):
    fn = tmp_path / "w.nc"
    builder(True, "ends")(str(fn))
    assert placement(fn) == 0
    cug.write(fn, False, builder(True))
    assert placement(fn) == 1


def test_file_without_placement_regenerated(tmp_path):
    fn = tmp_path / "w.nc"
    builder(True, "ends")(str(fn))
    strip_placement(fn)
    with netCDF4.Dataset(fn) as f:
        assert "wall_placement" not in f.variables
    cug.write(fn, False, builder(True))
    assert placement(fn) == 1


def test_matching_file_kept(tmp_path):
    fn = tmp_path / "w.nc"
    builder(True)(str(fn))
    i, t = inode(fn), os.stat(fn).st_mtime_ns
    cug.write(fn, False, builder(True))
    assert (inode(fn), os.stat(fn).st_mtime_ns) == (i, t)


def test_no_wall_grid_expects_zero_and_is_kept(tmp_path):
    fn = tmp_path / "n.nc"
    cug.write(fn, False, builder(False))
    assert placement(fn) == 0
    i = inode(fn)
    cug.write(fn, False, builder(False))
    assert inode(fn) == i
    # also a file without the variable (old script) is current here
    strip_placement(fn)
    i = inode(fn)
    cug.write(fn, False, builder(False))
    assert inode(fn) == i


def test_current_version_written_and_kept(tmp_path):
    fn = tmp_path / "w.nc"
    cug.write(fn, False, builder(True))
    assert version(fn) == cug.UNSTRUCTURED_VERSION == 2
    i = inode(fn)
    cug.write(fn, False, builder(True))
    assert inode(fn) == i


@pytest.mark.parametrize("walls", [True, False])
def test_file_of_older_version_regenerated(tmp_path, walls):
    # A file of an older grid format (without unstructured_version: 1, or
    # another number) is stale even if its wall_placement is current
    for old in (None, 1):
        fn = tmp_path / f"w{old}.nc"
        builder(walls)(str(fn))
        if old is None:
            strip_variable(fn, "unstructured_version")
        else:
            with netCDF4.Dataset(fn, "a") as f:
                f["unstructured_version"][...] = old
        assert version(fn) == 1
        cug.write(fn, False, builder(walls))
        assert version(fn) == cug.UNSTRUCTURED_VERSION


def test_force_regenerates(tmp_path):
    fn = tmp_path / "w.nc"
    builder(True)(str(fn))
    i = inode(fn)
    cug.write(fn, True, builder(True))
    assert inode(fn) != i
