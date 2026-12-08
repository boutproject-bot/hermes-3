# Basic turbulence on a wall-conforming TCV-X21 mesh (cell list)

**Not ready to run (8 December 2026).** The curvature drive in `vorticity` on
a cell list is wrong at this commit. It is taken from the compression of the
E x B flow through the radial faces, which without the poloidal E x B flow is
not the magnetic curvature: it has one sign all around the flux surface, and
it drives an instability on both the low-field and the high-field side that
reaches order one in 2 microseconds. The fix (the divergence of the
diamagnetic current from the flux of curl(b/B) through each face, and E x B
advection without that compression) is in progress.

GOAT's mesh of TCV-X21 (3,555 cells in the poloidal plane, reaching the wall
everywhere) stored as a list of cells with the `shiftedmap` parallel
transform: FFTs in the toroidal angle z, neighbours along the field through
maps with a shift in z, neighbours across the field through the faces.

## What the case is

- Deuterium, no neutrals, no anomalous transport. 160 kW and 9.8e20
  particles per second enter as sources in the first layer of cells at the
  core boundary. It starts from the transport steady state on the same cells
  (D = 0.2, chi = 1 m^2/s), which is in the grid file, with a 1e-3 density
  perturbation in all toroidal modes.
- Components: electrons (density, pressure, momentum), ions (quasineutral,
  pressure, momentum), `sound_speed`, `vorticity`, `sheath_boundary_fci`,
  Braginskii collisions, friction, heat exchange and conduction.
- `vorticity` on a cell list has: the potential solve (one sparse solve per
  toroidal mode), E x B advection, the divergence of the diamagnetic current
  (the curvature drive), and the parallel current. The potential on the core
  boundary is held at 2.8 T_e (mean in z).
- One fifth of the torus (`zperiod = 5`), `MZ = 81`.

## What it does not have, compared with `examples/tokamak-3D/tcv-x21`

- Poloidal E x B flows and the geodesic part of the curvature (the E x B
  flow here is the part from variation in z, as in the x-z bracket).
- `polarisation_drift`, `diamagnetic_drift`, `classical_diffusion`,
  perpendicular ion viscosity, and the dissipation options of `vorticity`
  (`phi_dissipation`, `vort_dissipation`, `phi_sheath_dissipation`,
  `damp_core_vorticity`, `phi_boundary_relax`): `vorticity` stops with an
  error if one of them is on.
- E x B advection is first-order upwind.
- 60 kW in the shipped example, 160 kW here.

## Two settings that are there for the solver

- `kappa_timescale_limit = 1e-8` (both species): without it `pvode` does not
  get through the first 1e-7 s, because of parallel conduction at 200 eV.
- `rtol = 1e-4`, `atol = 1e-7`: four to six times fewer evaluations than the
  defaults.

## Build

Branches on github.com/boutproject-bot: BOUT-dev `shiftedmap`, hermes-3
`shiftedmap`. (zoidberg `shiftedmap` is only needed to make grids.)

    # BOUT++: 3D metrics, PETSc (for the potential solve) and FFTW are required
    cmake -S BOUT-dev -B build-bout -DCMAKE_BUILD_TYPE=Release -DCHECK=0 \
        -DBOUT_ENABLE_METRIC_3D=ON -DBOUT_USE_PETSC=ON
    cmake --build build-bout -j

    cmake -S hermes-3 -B build-hermes -DCMAKE_BUILD_TYPE=Release \
        -DHERMES_BUILD_BOUT=OFF -Dbout++_DIR=$PWD/build-bout \
        -DHERMES_SLOPE_LIMITER=VanAlbada
    cmake --build build-hermes -j

PETSc needs nothing beyond its own sequential LU. One thread per MPI rank
(`OMP_NUM_THREADS=1`).

## Run

The grid file `tcvx21_goat_map_v6_turb.grd.nc` is not in the repository (it is
made with `zoidberg.shiftedmap.recast_faces` from a GOAT mesh, plus the
initial state). Put it next to the `data` directory and run
from there:

    mpirun -np 64 build-hermes/hermes-3 -d data
    mpirun -np 64 build-hermes/hermes-3 -d data restart append   # to continue

The cells are split between processors along the list (1,808 columns of two
cells), so any number of ranks up to a few hundred divides it.

## Cost, measured and expected

- Measured on 8 cores with `MZ = 32`: 0.14 s per evaluation, 17 evaluations
  per ion gyro-period (1e-8 s), about 3 days per millisecond. That build has
  BOUT++'s run-time checks on (`CHECK=2`); `CHECK=0` should be faster.
- Not measured at `MZ = 81` or on more ranks. The potential solve gathers
  each toroidal mode onto one rank and solves there, so it does not speed up
  with more ranks: I expect little gain beyond 32 to 64 ranks.

## What has been checked

- Test `vorticity-shiftedmap` in hermes-3: the potential equation, the
  diamagnetic current and the rates of change of vorticity and electron
  pressure agree with numpy from the grid file's coefficients to round-off,
  on 1 and 2 processors. The parallel-current term is not in that test.
- No turbulence has been seen yet: the first local run (0.1 ms) is still
  going. The 37 cells next to the X-point have a very large g33 (the
  poloidal field goes to zero), which may need care.
