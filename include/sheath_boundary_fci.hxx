#pragma once
#ifndef SHEATH_BOUNDARY_FCI_H
#define SHEATH_BOUNDARY_FCI_H

#include "component.hxx"
#include <bout/field3d.hxx>
#include <bout/yboundary_regions.hxx>
/// Boundary condition at the wall in Y
///
/// This is a collective component, because it couples all charged species
///
/// This implements an fci boundary condition, where each species
/// goes to their own sound velocity at the sheath entrance.
///
/// Notes:
///   - It is recommended to use SheathBoundary rather than SheathBoundaryFci;
///     this is here for comparison to that more complete model.
///
struct SheathBoundaryFci : public NamedComponent<SheathBoundaryFci> {
  /// # Input options
  /// - <name>  e.g. "sheath_boundary_fci"
  ///   - lower_y                  Boundary on lower y?
  ///   - upper_y                  Boundary on upper y?
  ///   - gamma_e                  Electron sheath heat transmission coefficient
  ///   - gamma_i                  Ion sheath heat transmission coefficient
  ///   - sheath_ion_polytropic    Ion polytropic coefficient in Bohm sound speed. Default 1.
  ///   - wall_potential           Voltage of the wall [Volts]
  ///   - secondary_electron_coef  Effective secondary electron emission coefficient
  ///   - sin_alpha                Sine of the angle between magnetic field line and wall surface (0 to 1)
  ///   - always_set_phi           Always set phi field? Default is to only modify if already set
  SheathBoundaryFci(std::string name, Options& options, Solver*);

  void outputVars(Options& state) override;

  static constexpr auto type = "sheath_boundary_fci";

private:
  BoutReal Ge;        // Secondary electron emission coefficient
  BoutReal sin_alpha; // sin of angle between magnetic field and wall.

  BoutReal gamma_e;               ///< Electron sheath heat transmission
  BoutReal gamma_i;               ///< Ion sheath heat transmission
  BoutReal sheath_ion_polytropic; ///< Polytropic coefficient in sheat velocity

  bool lower_y; // Boundary on lower y?
  bool upper_y; // Boundary on upper y?

  bool always_set_phi; ///< Set phi field?
  bool do_phi_extrapolation;
  Field3D wall_potential;  ///< Voltage of the wall. Normalised units.
  BoutReal bohm_smoothing; ///< Width of the smooth Bohm condition as fraction of C_i

  Field3D hflux_e;         // Electron heat flux through sheath
  Field3DParallel phi;     // Phi at sheath
  Field3DParallel ion_sum; // Sum of ion current at sheath
  bool diagnose;           // Save diagnostic variables?
  Options diagnostics;     // Options object to store diagnostic fields like a dict

  bool no_flow; ///< No flow speed, only remove energy

  int density_boundary_mode, pressure_boundary_mode,
      temperature_boundary_mode; ///< BC mode: 0=LimitFree, 1=ExponentialFree, 2=LinearFree

  ///
  /// # Inputs
  /// - species
  ///   - e
  ///     - density
  ///     - temperature
  ///     - pressure    Optional
  ///     - velocity    Optional
  ///     - mass        Optional
  ///   - <ions>  if charge is set (i.e. not neutrals)
  ///     - charge
  ///     - mass
  ///     - density
  ///     - temperature
  ///     - pressure     Optional
  ///     - velocity     Optional. Default 0
  ///     - momentum     Optional. Default mass * density * velocity
  /// - fields
  ///   - phi    Optional. If not set, calculated at boundary (see note below)
  ///
  /// # Outputs
  /// - species
  ///   - e
  ///     - density      Sets boundary
  ///     - temperature  Sets boundary
  ///     - velocity     Sets boundary
  ///     - energy_source
  ///   - <ions>
  ///     - density      Sets boundary
  ///     - temperature  Sets boundary
  ///     - velocity     Sets boundary
  ///     - momentum     Sets boundary
  ///     - energy_source
  /// - fields
  ///   - phi   Sets boundary
  ///
  /// If the field phi is set, then this is used in the boundary condition.
  /// If not set, phi at the boundary is calculated and stored in the state.
  /// Note that phi in the domain will not be set, so will be invalid data.
  ///
  ///
  void transform_impl(GuardedOptions& state) override;
};

namespace hermes {

/// Smallest ratio fm / fc for which limitFree uses the exponential extrapolation
inline constexpr BoutReal limit_free_min_ratio = 0.1;

/// Limited free gradient of log of a quantity
/// This ensures that the guard cell values remain positive
/// while also ensuring that the quantity never increases
///
///  fm  fc | fp
///         ^ boundary
///
/// exp( 2*log(fc) - log(fm) ) = fc^2 / fm
///
/// Mode 0: exponential extrapolation if decreases, Neumann if increases
/// Mode 1: always exponential extrapolation (default)
/// Mode 2: always linear extrapolation
///
/// In modes 0 and 1 the exponential is used for fm >= limit_free_min_ratio * fc.
/// For fm <= 0 or fc <= 0 the result is fc (Neumann). In between, fp is linear
/// in fm, from fc at fm = 0 to fc / limit_free_min_ratio. So fp is a continuous
/// function of fm, and fp <= fc / limit_free_min_ratio.
///
/// Compared with the previous implementation, which used fp = fc^2 / fm whenever
/// fm >= 1e-10:
/// - for fm < 1e-10 and fm >= limit_free_min_ratio * fc the result is now
///   fc^2 / fm; it was fc
/// - for fc <= 0 the result is fc
/// The result is unchanged for other inputs with fm >= 1e-10.
BoutReal limitFree(BoutReal fm, BoutReal fc, int mode);

} // namespace hermes

namespace {
RegisterComponent<SheathBoundaryFci> registercomponentsheathboundaryfci;
}

#endif // SHEATH_BOUNDARY_FCI_H
