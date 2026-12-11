#pragma once
#ifndef ANOMALOUS_DIFFUSION_H
#define ANOMALOUS_DIFFUSION_H

#include "../include/div_ops.hxx"
#include "component.hxx"

/// Add anomalous diffusion of density, momentum and energy
///
/// # Mesh inputs
///
/// D_<name>, chi_<name>, nu_<name>
/// e.g `D_e`, `chi_e`, `nu_e`
///
/// in units of m^2/s
///
struct AnomalousDiffusion : public NamedComponent<AnomalousDiffusion> {
  /// # Inputs
  ///
  /// - <name>
  ///   - anomalous_D    This overrides D_<name> mesh input
  ///   - anomalous_chi  This overrides chi_<name>
  ///   - anomalous_nu   Overrides nu_<name>
  ///   - anomalous_sheath_flux  Allow anomalous flux into sheath?
  ///   - fci_upwind     On FCI meshes: upwind coefficients, as on field-aligned
  ///                    meshes? Default: only with the shiftedmap transform
  //                             Default false.
  AnomalousDiffusion(std::string name, Options& alloptions, Solver*);

  void outputVars(Options& state) override;

  static constexpr auto type = "anomalous_diffusion";

private:
  std::string name; ///< Species name

  bool diagnose;                           ///< Outputting diagnostics?
  bool include_D, include_chi, include_nu; ///< Which terms should be included?
  Coordinates::FieldMetric anomalous_D;    ///< Anomalous density diffusion coefficient
  Coordinates::FieldMetric anomalous_chi;  ///< Anomalous thermal diffusion coefficient
  Coordinates::FieldMetric anomalous_nu;   ///< Anomalous momentum diffusion coefficient

  bool anomalous_sheath_flux; ///< Allow anomalous diffusion into sheath?
  bool fci_upwind;            ///< Upwind coefficients on FCI meshes?

  std::shared_ptr<FCI::dagp_fv> dagp_op; ///< Perp. diffusion operator for Fci
  /// Perp. diffusion operator for unstructured Fci
  std::shared_ptr<FV::Div_a_Grad_perp_FCI_unstructured> dagp_us_op;
  /// Perp. diffusion operator on a list of cells (shiftedmap), else null
  std::shared_ptr<FV::Div_a_Grad_perp_FCI_shiftedmap> list_op;
  /// Div(a Grad_perp(f)) on FCI meshes with structured index space or lists of
  /// cells, with the flows through the cell faces
  Field3D fciPerp(const Field3D& a, const Field3D& f, Field3D& flow_xlow,
                  Field3D& flow_zlow) const {
    return list_op ? (*list_op)(a, f, flow_xlow, flow_zlow, fci_upwind)
                   : (*dagp_op)(a, f, flow_xlow, flow_zlow, fci_upwind);
  }

  /// Inputs
  /// - species
  ///   - <name>
  ///     - AA
  ///     - density
  ///     - temperature  (optional)
  ///     - velocity     (optional)
  ///
  /// Sets in the state
  ///
  /// - species
  ///   - <name>
  ///     - density_source
  ///     - momentum_source
  ///     - energy_source
  ///
  void transform_impl(GuardedOptions& state) override;
};

namespace {
RegisterComponent<AnomalousDiffusion> registercomponentanomalousdiffusion;
}

#endif // ANOMALOUS_DIFFUSION_H
