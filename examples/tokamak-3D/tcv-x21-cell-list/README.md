# Basic turbulence on a wall-conforming TCV-X21 mesh (cell list)

**Status (9 December 2026): runs and holds fluctuations; not yet a case to
compare with `examples/tokamak-3D/tcv-x21`.** With 32 points in z, a 0.1 %
seed grows on the low-field side at about 8e5 per second, bursts to 25 %
(rms density fluctuation) at 20 microseconds and then stays at 5 to 9 % for
140 microseconds. Only the longest toroidal scales carry power, the late
state does not balloon, and the plasma keeps cooling. See "What it does not
have" and "Settings that are there to keep it running" below.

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
  (the curvature drive, from the flux of curl(b / B) through the faces), and
  the parallel current. The potential on the core
  boundary is held at 2.8 T_e (mean in z).
- One fifth of the torus (`zperiod = 5`), `MZ = 81`.

## What it does not have, compared with `examples/tokamak-3D/tcv-x21`

- `polarisation_drift`, `diamagnetic_drift`, `classical_diffusion`,
  perpendicular ion viscosity, and the dissipation options of `vorticity`
  (`phi_sheath_dissipation`, `damp_core_vorticity`, `phi_boundary_relax`): `vorticity` stops with an
  error if one of them is on.
- E x B advection takes the advected field on the faces from the slope
  limiter of the build (second order where smooth), and includes the flows of
  the potential at one z (poloidal E x B flows), as the field-aligned
  operators do with `poloidal_flows = true`.
- 60 kW in the shipped example, 160 kW here.

## Settings that are there to keep it running

Each of these changes the physics.

- `vorticity:phi_dissipation` and `vorticity:vort_dissipation`: dissipation
  along the field of the potential and the vorticity. Without them a few
  short cells at the outer strike point empty and the ion temperature there
  runs away after 15 microseconds.
- A floor of 2e17 m^-3 and 5 eV in the starting state (in the grid file) and
  a uniform background source of 6.7e20 m^-3/s at 10 eV (`Ne:background`,
  about 40 % of the core particle source in total). Without neutrals two
  thirds of this mesh is near-vacuum, and the temperature runs away there
  when the first fluctuations arrive. The source stands in for ionisation.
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

The grid file `tcvx21_goat_map_v8_turb_floor.grd.nc` is not in the repository (it is
made with `zoidberg.shiftedmap.recast_faces` from a GOAT mesh, plus the
initial state; the poloidal E x B flows need `xmap_*_exb_poloidal` and
`xmap_*_face` from a recent zoidberg). Put it next to the `data` directory and run
from there:

    mpirun -np 64 build-hermes/hermes-3 -d data
    mpirun -np 64 build-hermes/hermes-3 -d data restart append   # to continue

The cells are split between processors along the list (1,808 columns of two
cells), so any number of ranks up to a few hundred divides it.

## Cost, measured

On 8 cores, with BOUT++'s run-time checks on (`CHECK=2`): 2.0 s per ion
gyro-period (1e-8 s) with 32 points in z, 2.4 days per millisecond; 8.3 s
with 81 points, 9.6 days per millisecond. Not measured on more ranks. The
potential solve gathers each toroidal mode onto one rank and solves there,
and 16 ranks were no faster than 8 on one machine, so little gain is to be
expected beyond 32 to 64 ranks.

## What has been checked

- Test `vorticity-shiftedmap` in hermes-3: the potential equation, the
  diamagnetic current and the rates of change of vorticity and electron
  pressure agree with numpy from the grid file's coefficients to round-off,
  on 1 and 2 processors. The parallel-current term is not in that test.
- The dissipation terms: the same test checks their sign and that they only
  move vorticity between cells (to the accuracy of the interpolation in z).
- The 37 cells next to the X-point have a very large g33 (the poloidal field
  goes to zero there); nothing has gone wrong there so far.
