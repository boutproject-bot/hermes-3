# 2D energy test

Evolves vorticity, electron density, electron and ion pressure in a 2D
(32 x 32) box with curvature. Includes kinematic viscosity and ion
polarisation compression term.

The simulation starts with a non-uniform pressure that is unstable to
interchange modes. Electron and ion thermal energy is converted to
perpendicular motion. Viscosity then dissipates the flow, converting
the flow energy mainly to ion thermal energy.

The expected result is that electron pressure at the end is lower than
the start, because it has been converted to perpendicular motion. The
ion pressure should be higher at the end than at the start, because
motion is converted to ion heat.

The test (`runtest`) checks, with domain averages over the 32 x 32
cells:

- the sign of the changes: the electron pressure falls and the ion
  pressure rises between the first and the last output;
- three energy checks, with the perpendicular flow energy
  `E_flow = -1/2 <(phi + Ph+) Vort>` (the flow energy
  `1/2 (A/B^2) |Grad(phi + Pi)|^2` integrated by parts; `A = Z = 1`):
  1. the flow is dissipated: the final `E_flow` is below 10 % of its peak;
  2. the heat returns: the final total pressure `P = Pe + Ph+` is above
     its minimum during the run;
  3. no net energy is created: the change of `3/2 P + E_flow` between the
     first and the last output is below `1e-5` (the peak flow energy is
     about `6e-4`). The run starts at rest, so the total pressure cannot
     end above its initial value by more than this;
- the total pressure stays close to its initial value:
  `|P(end) - P(0)| / P(0) < 1e-3`.

It is very low resolution, so it does not check the values or
convergence.
