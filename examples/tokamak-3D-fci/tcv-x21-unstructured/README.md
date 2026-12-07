3D FCI example on unstructured meshes: TCV-X21 divertor geometry
===============================================================

Unstructured-mesh version of [`../tcv-x21-structured`](../tcv-x21-structured):
same magnetic field (GEQDSK equilibrium of TCV shot 65402), same domain (the
core flux surface at psin = 0.93 to an outer line of two flux surfaces and
two straight divertor plates, 1/16 of the torus with 2 poloidal planes) and
same physics (the reference electron-ion input with sheaths). Every poloidal
plane is a triangle mesh made independently with [gmsh](https://gmsh.info);
the core surface and the outer line are Dirichlet walls.

# Grid generation

Requires zoidberg with `zoidberg.unstructured` and gmsh, a checkout of the
zoidberg commit pinned in `ci/requirements.txt` (the boundary lines come from
its `examples/tcv.py`, which that commit makes importable) and the TCV-X21
data (https://github.com/SPCData/TCV-X21):

```bash
pip install -e "/path/to/zoidberg[unstructured]"  # the checkout
python create_grid.py --tcv-data /path/to/TCV-X21
```

Without the editable install, give the checkout with `--zoidberg
/path/to/zoidberg`.

The mesh is graded: 1 mm at the outer line, growing to 4 mm at 12 mm from it
(`--wall-size`, `--wall-distance`, `--mesh-size`), so that the layer next to
the wall is resolved as finely as on the structured grid (0.9 mm across the
flux surfaces there). This gives 21692 nodes per plane, takes about 7 min
with `--processes 2`, needs about 7 GB of memory at peak and
writes the 553 MB file `tcv_x21_unstructured_2_0.004_0.001.fci.nc`. On this
mesh the volume of the cells whose field lines end on the outer line matches
the structured grid (forward 3.5 %, backward 5.1 % against 5.9 %). An
isotropic 4 mm mesh is cheaper but makes this layer 4 to 10 times thicker.

`--processes` (default 1) is the number of worker processes for the
per-plane operators and plane pairs; each holds one plane in memory, so it
sets the peak memory. `--trace-processes` (default: the number of cores
available to the process, at most 8) is the number of workers for the
field-line tracing, which need little memory; zoidberg versions without
`trace_processes` trace with `--processes` (the script says so). Neither
changes the grid. `--processes` parallelises only the operators of the plane
pairs, as the tracing has its own workers and identical planes are computed
once, so `--processes 2` saves only a few minutes at `--mesh-size 1e-3` but
needs about 7 GB more memory (about 20 GB instead of 12.5 GB at peak); use it
only with plenty of free memory. Set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`
so that the workers do not start threads of their own.

The grid is built with `map_walls=False` and `near_wall_hits=True`: heat
carried along the field lines leaves through the walls only via the sheath,
and end points between the last plasma nodes and the wall are sheath points,
as end points beyond the last cell centre on the structured grid. The grid
has `wall_layout = 1`: the wall nodes lie inside the x range with the
evolving nodes (grid variable `wall_node`), and `MXG = 1`.

# Differences in the input file

* `[mesh:paralleltransform:xzinterpolation] type = precomputed` (the
  interpolation weights come from the grid file).
* The wall values are set with `dirichlet_node(...)` instead of
  `dirichlet(...)`.
* The profiles use the grid variable `psi` (written by zoidberg from the
  equilibrium), as in the structured example.
* The parallel heat conduction uses the unstructured default, the
  flux-reconstructed divergence (`petscoperatork2`, the grid file contains
  its matrices); the structured example sets the support operators
  (`conduction_method = petscoperator`).

# Running

```bash
mpirun -np 4 hermes-3 -d .
```

Unlike on the structured grid, some field lines next to the core surface
leave the domain through it. These boundary points have no sheath, so the
density and the pressures need a parallel boundary condition there
(`bndry_par_all = parallel_neumann_o2`): with the default (zero value) the
ion velocity at these points becomes very large and the run is 10 to 100
times more expensive. The structured input sets the same condition; it has
no effect there.
