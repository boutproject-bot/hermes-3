
#include <bout/assert.hxx>
#include <bout/bout_types.hxx>
#include <bout/boutexception.hxx>
#include <bout/constants.hxx>
#include <bout/derivs.hxx>
#include <bout/difops.hxx>
#include <bout/field.hxx>
#include <bout/field3d.hxx>
#include <bout/fv_ops.hxx>
#include <bout/globals.hxx>
#include <bout/output.hxx>
#include <bout/output_bout_types.hxx>
#include <bout/solver.hxx>

#include "../include/component.hxx"
#include "../include/div_ops.hxx"
#include "../include/guarded_options.hxx"
#include "../include/hermes_build_config.hxx"
#include "../include/hermes_utils.hxx"
#include "../include/neutral_mixed.hxx"
#include "../include/permissions.hxx"

#include <algorithm>
#include <array>
#include <string>

using bout::globals::mesh;

using ParLimiter = hermes::Limiter;

namespace {
// Each flux can be limited by fraction of free-streaming, or by an explicit
// limit on the diffusion coefficient. This function blends the two.
void blend_explicit_limit_with_fraction_limit(Field3D& fraction_limited_coefficient,
                                              BoutReal flux_limit_explicit,
                                              BoutReal flux_limit_fraction) {
  if (flux_limit_explicit < 0.0) {
    return;
  }

  if (flux_limit_fraction >= 0.0) {
    fraction_limited_coefficient = fraction_limited_coefficient * flux_limit_explicit
                                   / (fraction_limited_coefficient + flux_limit_explicit);

  } else {
    fraction_limited_coefficient = flux_limit_explicit;
  }
}

// Take maximum flux and apply it with a smoothly varying limiter with a user-set sharpness
BoutReal apply_limiter(BoutReal unlimited, BoutReal max,
                       BoutReal flux_limiter_sharpness) {
  // If limiter is zero, return zero to avoid later division by zero
  if (max == 0.0) {
    return 0.0;
  }
  // If sharpness == 1, it reduces to cheaper form with no pow().
  if (flux_limiter_sharpness == 1.0) {
    return unlimited * max / (unlimited + max);
  } else {
    return unlimited
           * pow(1.0 + pow(unlimited / max, flux_limiter_sharpness),
                 -1.0 / flux_limiter_sharpness);
  }
}
} // namespace

NeutralMixed::NeutralMixed(const std::string& name, Options& alloptions, Solver* solver)
    : NamedComponent(name, {readWrite("species:{name}:{outputs}")}), name(name) {
  // Normalisations
  const Options& units = alloptions["units"];
  const BoutReal meters = units["meters"];
  const BoutReal seconds = units["seconds"];
  const BoutReal Nnorm = units["inv_meters_cubed"];
  const BoutReal Tnorm = units["eV"];
  const BoutReal Omega_ci = 1. / units["seconds"].as<BoutReal>();
  const BoutReal Cs0 = sqrt(SI::qe * Tnorm / SI::Mp);

  // Need to take derivatives in X for cross-field diffusion terms, except on
  // a list of cells, where they go through the faces
  ASSERT0(mesh->xstart > 0 or FV::Div_a_Grad_perp_FCI_shiftedmap::available(mesh));

  auto& options = alloptions[name];

  nonorthogonal_operators =
      options["nonorthogonal_operators"]
          .doc("Use nonorthogonal operators for radial transport? NOTE: may be broken")
          .withDefault<bool>(false);

  sheath_ydown = options["sheath_ydown"]
                     .doc("Enable wall boundary conditions at ydown")
                     .withDefault<bool>(true);

  sheath_yup = options["sheath_yup"]
                   .doc("Enable wall boundary conditions at yup")
                   .withDefault<bool>(true);

  precondition = options["precondition"]
                     .doc("Enable preconditioning in neutral model?")
                     .withDefault<bool>(false);

  freeze_low_density = options["freeze_low_density"]
                           .doc("Freeze evolution in low density regions?")
                           .withDefault<bool>(false);

  // FCI meshes: the perpendicular terms use the FCI operator, as in
  // anomalous_diffusion (on unstructured meshes the grid file's operator).
  // The nonorthogonal operators and the preconditioner work in structured
  // index space (on lists of cells the preconditioner goes through the
  // faces), and freeze_low_density averages over index neighbours, which on
  // unstructured meshes are not neighbouring cells.
  requireStructuredMesh("neutral_mixed:nonorthogonal_operators", nonorthogonal_operators);
  requireStructuredMesh("neutral_mixed:precondition",
                        precondition and not isCellList(mesh));
  requireStructuredMesh("neutral_mixed:freeze_low_density", freeze_low_density);
  sheath_boundary = bout::boundary::YBoundary(*mesh, sheath_ydown, sheath_yup);
  if (isCellList(mesh)) {
    list_op = FV::Div_a_Grad_perp_FCI_shiftedmap::create(mesh, meters);
  } else if (mesh->isUnstructured()) {
    dagp_us_op = FV::Div_a_Grad_perp_FCI_unstructured::create(mesh, meters);
  } else if (mesh->isFci()) {
    dagp_op = FV::Div_a_Grad_perp_FCI::create(mesh, meters);
  }

  // Evolving variables e.g name is "h" or "h+"
  solver->add(Nn, std::string("N") + name);
  solver->add(Pn, std::string("P") + name);

  evolve_momentum = options["evolve_momentum"]
                        .doc("Evolve parallel neutral momentum?")
                        .withDefault<bool>(true);

  if (evolve_momentum) {
    solver->add(NVn, std::string("NV") + name);
  } else {
    output_warn.write(
        "WARNING: Not evolving neutral parallel momentum. NVn and Vn set to zero\n");
    NVn = 0.0;
    Vn = 0.0;
  }

  zero_sheath_conductivity = options["zero_sheath_conductivity"]
                                 .doc("Prevents heat conduction through the sheath "
                                      "by zeroing the conductivity coefficient at "
                                      "the boundary. Applies only where sheath_ydown/ "
                                      "sheath_yup are enabled.")
                                 .withDefault<bool>(true);

  zero_sheath_viscosity = options["zero_sheath_viscosity"]
                              .doc("Prevents neutral viscosity through the sheath "
                                   "by zeroing the viscosity coefficient at "
                                   "the boundary. Applies only where sheath_ydown/ "
                                   "sheath_yup are enabled.")
                              .withDefault<bool>(true);

  density_floor = options["density_floor"]
                      .doc("A minimum density used when dividing NVn by Nn. "
                           "Normalised units.")
                      .withDefault(1e-8);

  temperature_floor = options["temperature_floor"]
                          .doc("Low temperature scale for low_T_diffuse_perp")
                          .withDefault<BoutReal>(0.1)
                      / get<BoutReal>(alloptions["units"]["eV"]);

  pressure_floor = density_floor * temperature_floor;

  lax_flux =
      options["lax_flux"].doc("Enable stabilising lax flux?").withDefault<bool>(true);

  fci_reconstruct = options["fci_reconstruct"]
                        .doc("Limited reconstruction in the parallel advection in Fci, "
                             "as on field-aligned grids?")
                        .withDefault<bool>(false);

  neutral_lmax = options["neutral_lmax"]
                     .doc("Maximum neutral mean free path in [m]. Used to calculate "
                          "collisionality floor.")
                     .withDefault(1.0)
                 / meters;

  limiter_gradient_floor_ratio =
      options["limiter_gradient_floor_ratio"]
          .doc("Ratio of the perpendicular gradient floor to the parallel one. "
               "The parallel floor is limiter_gradient_floor divided by this. "
               "Dimensionless. ")
          .withDefault(40.0);

  if (limiter_gradient_floor_ratio <= 0.0) {
    throw BoutException("limiter_gradient_floor_ratio must be positive, got {:g}",
                        limiter_gradient_floor_ratio);
  }

  limiter_gradient_floor =
      options["limiter_gradient_floor"]
          .doc("Floor for the perpendicular gradient in every limiter "
               "denominator in SI [1/m]. Higher values improve robustness "
               "in shallow gradients but may affect the answer. ")
          .withDefault(10.0)
      * meters;

  limiter_gradient_ceiling =
      options["limiter_gradient_ceiling"]
          .doc("Ceiling for the gradient in every limiter "
               "denominator in SI [1/m]. Lower values can improve robustness "
               "in steep gradients but may affect the answer. ")
          .withDefault(100.0)
      * meters;

  limiter_gradient_floor_par = limiter_gradient_floor / limiter_gradient_floor_ratio;

  flux_limit_adv = options["flux_limit"]
                       .doc("Limit diffusive fluxes to fraction of thermal speed. "
                            "Can be overridden for conduction and viscosity when "
                            "combined_limiters = false. "
                            "<0 means no limit applied.")
                       .withDefault(0.5);

  flux_limit_cond_perp =
      options["flux_limit_cond_perp"]
          .doc("Limit conductive perpendicular fluxes to fraction of free-streaming. "
               "Defaults to same as flux_limit. <0 means no limit applied.")
          .withDefault(flux_limit_adv);

  flux_limit_cond_par =
      options["flux_limit_cond_par"]
          .doc("Limit conductive parallel fluxes to fraction of free-streaming. Defaults "
               "to same as flux_limit_cond_perp. <0 means no limit "
               "applied.")
          .withDefault(flux_limit_cond_perp);

  flux_limit_visc_perp =
      options["flux_limit_visc_perp"]
          .doc("Limit viscous perpendicular fluxes to fraction of free-streaming. "
               "Defaults to same as flux_limit. <0 means no limit applied.")
          .withDefault(flux_limit_adv);

  flux_limit_visc_par =
      options["flux_limit_visc_par"]
          .doc("Limit viscous parallel fluxes to fraction of free-streaming. Defaults to "
               "same as flux_limit_visc_perp. <0 means no limit applied.")
          .withDefault(flux_limit_visc_perp);

  combined_limiters = options["combined_limiters"]
                          .doc("Derive kappa, eta limiters from Dnn? May be more "
                               "performant but less physically accurate.")
                          .withDefault<bool>(true);

  lag_limiter_gradient =
      options["lag_limiter_gradient"]
          .doc("Freeze the regularised gradients in the flux limiter denominators "
               "inside the solve, updating only at new timestep. "
               "Can improve performance by reducing nonlinearity. "
               "False by default. ")
          .withDefault<bool>(false);

  limiter_cache_time = 0.0;
  limiter_cache_valid = false;

  // Prevent viscosity and conduction specific options when limiters are combined
  if (combined_limiters) {
    for (const auto& key :
         {"flux_limit_cond_perp", "flux_limit_cond_par", "flux_limit_visc_perp",
          "flux_limit_visc_par", "conduction_limit", "viscosity_limit"}) {
      if (options.isSet(key)) {
        throw BoutException("{:s} has no effect when combined_limiters = true, because "
                            "conduction and viscosity inherit the Dnn limiter. Set "
                            "combined_limiters = false to control each channel.",
                            key);
      }
    }
  }

  flux_limiter_sharpness = options["flux_limiter_sharpness"]
                               .doc("Sharpness parameter for flux limiter. Higher values "
                                    "make the limiter more abrupt. Must be >0")
                               .withDefault(1.0);

  if (flux_limiter_sharpness <= 0.0) {
    throw BoutException("flux_limiter_sharpness must be > 0.0, got {:g}",
                        flux_limiter_sharpness);
  }

  diffusion_limit =
      options["diffusion_limit"]
          .doc("Upper limit on diffusion coefficient Dnn [m^2/s]. <0 means off")
          .withDefault(-1.0)
      / (meters * meters / seconds);

  conduction_limit = options["conduction_limit"]
                         .doc("Upper limit on conduction coefficient kappa_n "
                              "[W m^-1 eV^-1]. <0 means off")
                         .withDefault(-1.0)
                     / (SI::qe * Nnorm * meters * meters / seconds);

  viscosity_limit =
      options["viscosity_limit"]
          .doc("Upper limit on dynamic viscosity eta_n [Pa s] = [kg m^-1 s^-1]. "
               "<0 means off")
          .withDefault(-1.0)
      / (SI::Mp * Nnorm * meters * meters / seconds);

  neutral_viscosity = options["neutral_viscosity"]
                          .doc("Include neutral gas viscosity?")
                          .withDefault<bool>(true);

  neutral_conduction = options["neutral_conduction"]
                           .doc("Include neutral gas heat conduction?")
                           .withDefault<bool>(true);

  conduction_method = options["conduction_method"].withDefault(conduction_method);

  collisionality_override =
      options["collisionality_override"]
          .doc(
              "Paramter for overriding the neutral collision frequency in Dn for testing")
          .withDefault(-1.0);

  normalise_sources = options["normalise_sources"]
                          .doc("Normalise input sources?")
                          .withDefault<bool>(true);

  diffusion_collisions_mode = options["diffusion_collisions_mode"]
                                  .doc("Can be multispecies: all enabled collisions "
                                       "excl. IZ, or afn: CX, IZ and NN collisions")
                                  .withDefault<std::string>("afn");

  if (precondition) {
    if (isCellList(mesh)) {
      // The solver through the faces of the cells, whose coefficients are
      // lengths in metres
      options["precon_laplace"]["type"].overrideDefault<std::string>("shiftedmap");
      options["precon_laplace"]["length_unit"].overrideDefault(meters);
    }
    inv = Laplacian::create(&options["precon_laplace"]);

    inv->setInnerBoundaryFlags(INVERT_DC_GRAD | INVERT_AC_GRAD);
    inv->setOuterBoundaryFlags(INVERT_DC_GRAD | INVERT_AC_GRAD);
  }

  // Optionally output time derivatives
  output_ddt =
      options["output_ddt"].doc("Save derivatives to output?").withDefault<bool>(false);

  diagnose =
      options["diagnose"].doc("Save additional diagnostics?").withDefault<bool>(false);

  AA = options["AA"].doc("Particle atomic mass. Proton = 1").withDefault(1.0);

  if (normalise_sources) {
    density_norm = Nnorm * Omega_ci;
    pressure_norm = SI::qe * Nnorm * Tnorm * Omega_ci;
    momentum_norm = SI::Mp * Nnorm * Cs0 * Omega_ci;
  } else {
    density_norm = 1.0;
    pressure_norm = 1.0;
    momentum_norm = 1.0;
  }
  // Try to read the density source from the mesh
  // Units of particles per cubic meter per second
  density_source = 0.0;
  mesh->get(density_source, std::string("N") + name + "_src");
  // Allow the user to override the source
  density_source =
      alloptions[std::string("N") + name]["source"]
          .doc("Source term in ddt(N" + name + std::string("). Units [m^-3/s]"))
          .withDefault(density_source)
      / density_norm;

  // Try to read the pressure source from the mesh
  // Units of Pascals per second
  pressure_source = 0.0;
  mesh->get(pressure_source, std::string("P") + name + "_src");
  // Allow the user to override the source
  pressure_source = alloptions[std::string("P") + name]["source"]
                        .doc(std::string("Source term in ddt(P") + name
                             + std::string("). Units [N/m^2/s]"))
                        .withDefault(pressure_source)
                    / pressure_norm;
  // Try to read the momentum source from the mesh
  momentum_source = 0.0;
  mesh->get(momentum_source, fmt::format("NV{}_src", name));
  // Allow the user to override the source
  momentum_source =
      alloptions[fmt::format("NV{}", name)]["source"]
          .doc(fmt::format("Source term in ddt(NV{}). Units [kg m^-2 s^-2]", name))
          .withDefault(momentum_source)
      / momentum_norm;
  // need some normalisation convention here

  // Default base boundary condition definition
  ///////////////////////////////////////////////
  // Here we define boundary conditions for all relevant fields.
  // Note that here the BCs are only being *set*, not applied, which happens later
  // using field.applyBoundary().
  //
  // All diffusion coefficients are initially set to Neumann, allowing fluxes through boundaries
  // if the relevant variable has a gradient through the wall.
  //
  // All evolved variables are initially set to Neumann as well to prevent wall fluxes by default.
  //
  // If sheath_ydown or sheath_yup are true (default), parallel BCs are overridden.
  // Density is extrapolated, temperature and pressure are set to Neumann and velocity is set to zero.
  // The diffusion coefficients are then set to zero at the targets to prevent y boundary flux.
  //
  alloptions[std::string("Dnn") + name]["bndry_all"] =
      alloptions[std::string("Dnn") + name]["bndry_all"].withDefault("neumann");
  alloptions["kappa_" + name]["bndry_all"] =
      alloptions["kappa_" + name]["bndry_all"].withDefault(
          alloptions[std::string("Dnn") + name]["bndry_all"].as<std::string>());
  alloptions["eta_" + name]["bndry_all"] =
      alloptions["eta_" + name]["bndry_all"].withDefault(
          alloptions[std::string("Dnn") + name]["bndry_all"].as<std::string>());

  kappa_n_unlimited.setBoundary("kappa_" + name);
  kappa_n_perp.setBoundary("kappa_" + name);
  kappa_n_par.setBoundary("kappa_" + name);
  eta_n_unlimited.setBoundary("eta_" + name);
  eta_n_perp.setBoundary("eta_" + name);
  eta_n_par.setBoundary("eta_" + name);

  alloptions[std::string("T") + name]["bndry_all"] =
      alloptions[std::string("T") + name]["bndry_all"].withDefault("neumann");
  alloptions[std::string("P") + name]["bndry_all"] =
      alloptions[std::string("P") + name]["bndry_all"].withDefault("neumann");
  alloptions[std::string("N") + name]["bndry_all"] =
      alloptions[std::string("N") + name]["bndry_all"].withDefault("neumann");
  alloptions[std::string("V") + name]["bndry_all"] =
      alloptions[std::string("V") + name]["bndry_all"].withDefault("neumann");
  alloptions[std::string("NV") + name]["bndry_all"] =
      alloptions[std::string("NV") + name]["bndry_all"].withDefault("neumann");

  // Pick up BCs from input file
  Dnn.setBoundary(std::string("Dnn") + name);
  Tn.setBoundary(std::string("T") + name);
  Pn.setBoundary(std::string("P") + name);
  Nn.setBoundary(std::string("N") + name);
  Vn.setBoundary(std::string("V") + name);
  NVn.setBoundary(std::string("NV") + name);

  // All floored versions of variables get the same boundary as the original
  Pnlim.setBoundary(std::string("P") + name);
  logPnlim.setBoundary(std::string("P") + name);
  Nnlim.setBoundary(std::string("N") + name);

  // Product of Dnn and another parameter has same BC as Dnn - see eqns to see why this is
  // necessary
  DnnNn.setBoundary(std::string("Dnn") + name);
  DnnPn.setBoundary(std::string("Dnn") + name);
  DnnNVn.setBoundary(std::string("Dnn") + name);

  if (lag_limiter_gradient) {
    setPermissions(readOnly("time"));
  }

  substitutePermissions("name", {name});
  substitutePermissions(
      "outputs", {"AA", "density", "pressure", "temperature", "momentum", "velocity"});
}

Field3D NeutralMixed::perpDiffusion(const Field3D& a, const Field3D& f,
                                    Field3D& flow_xlow, Field3D& flow_ylow,
                                    SkewScale scale) const {
  if (list_op) {
    // A list of cells: the bound on the correction for skewed faces depends
    // on what f is, as in the flat-cell form
    flow_ylow = zeroFrom(f);
    return (*list_op)(a, f, &flow_xlow, false, scale);
  }
  if (dagp_us_op) {
    // Unstructured FCI mesh: the flows are the R and Z components of the
    // cell-averaged flux vector
    return (*dagp_us_op)(a, f, flow_xlow, flow_ylow, false);
  }
  if (dagp_op) {
    return (*dagp_op)(a, f, flow_xlow, flow_ylow, false);
  }
  if (nonorthogonal_operators) {
    return Div_a_Grad_perp_nonorthog(a, f, flow_xlow, flow_ylow);
  }
  return Div_a_Grad_perp_flows(a, f, flow_xlow, flow_ylow);
}

Field3D NeutralMixed::perpGradientSquared(const Field3D& f) const {
  if (mesh->isUnstructured()) {
    // Cell-averaged gradient in the poloidal plane: the flux vector of the
    // grid file's operator with a = 1
    Field3D grad_R;
    Field3D grad_Z;
    (*dagp_us_op)(Field3D{1.0, f.getMesh()}, f, grad_R, grad_Z, false);
    return grad_R * grad_R + grad_Z * grad_Z;
  }
  if (list_op) {
    // A list of cells has no index-space derivatives. With the two-point
    // operator (no correction for skewed faces, which is not quadratic)
    // D(f) = sum over faces of T (f_neighbour - f) / volume,
    // D(f^2) / 2 - f D(f) = sum of (T / 2) (f_neighbour - f)^2 / volume,
    // which is |Grad_perp(f)|^2 for a linear f on cells whose faces are
    // normal to the lines between the cell centres
    const Field3D one{1.0, f.getMesh()};
    return floor(0.5 * (*list_op)(one, f * f, nullptr, false, SkewScale::none)
                     - f * (*list_op)(one, f, nullptr, false, SkewScale::none),
                 0.0);
  }
  // On structured FCI meshes f must have its parallel slices
  const Vector3D g = Grad_perp(f);
  return g * g;
}

Field3D NeutralMixed::perpGradientSquared(const Field3D& f, const Field3D& scale) const {
  if (mesh->isUnstructured()) {
    Field3D grad_R;
    Field3D grad_Z;
    (*dagp_us_op)(Field3D{1.0, f.getMesh()}, f, grad_R, grad_Z, false);
    grad_R /= scale;
    grad_Z /= scale;
    return grad_R * grad_R + grad_Z * grad_Z;
  }
  if (list_op) {
    return perpGradientSquared(f) / SQ(scale);
  }
  const Vector3D g = Grad_perp(f) / scale;
  return g * g;
}

void NeutralMixed::transform_impl(GuardedOptions& state) {

  mesh->communicate(Nn, Pn, NVn);

  // On FCI meshes the parallel operators need the parallel slices: keep
  // them through the arithmetic below. Where the field lines leave the
  // domain the interpolation leaves them unset: the fields' parallel
  // boundary conditions set them there, and the sheath conditions further
  // down overwrite them at the targets
  const bool fci = mesh->isFci();
  const auto with_slices = [fci](const auto& f) -> Field3D {
    return fci ? Field3D{Field3DParallel{f}} : Field3D{f};
  };
  if (fci) {
    Nn.applyParallelBoundary();
    Pn.applyParallelBoundary();
    NVn.applyParallelBoundary();
  } else {
    Nn.clearParallelSlices();
    Pn.clearParallelSlices();
    NVn.clearParallelSlices();
  }

  Nn = with_slices(floor(Nn, 0.0));
  Pn = with_slices(floor(Pn, 0.0));

  // Nnlim Used where division by neutral density is needed
  Nnlim =
      fci ? softFloor(Field3DParallel{Nn}, density_floor) : softFloor(Nn, density_floor);
  Tn = with_slices(Pn / Nnlim);
  Tn.applyBoundary();

  Vn = with_slices(NVn / (AA * Nnlim));
  Vn.applyBoundary();
  NVn.applyBoundary();

  /////////////////////////////////////////////////////
  // Parallel boundary conditions
  TRACE("Neutral boundary conditions");

  // On each point of the targets, current() is the cell next to the target,
  // prev() the one before it and next() the boundary cell
  sheath_boundary.iter([&](auto& pnt) {
    // Free boundary (constant gradient) density
    const BoutReal nnwall = std::max(0.5 * (3. * pnt.current(Nn) - pnt.prev(Nn)), 0.0);

    const BoutReal tnwall = pnt.current(Tn);

    pnt.next(Nn) = 2 * nnwall - pnt.current(Nn);

    // Zero gradient temperature, heat flux added later
    pnt.next(Tn) = tnwall;

    // Set pressure consistent at the boundary
    // pnt.next(Pn) = 2. * nnwall * tnwall - pnt.current(Pn);

    // Zero-gradient pressure
    pnt.next(Pn) = pnt.current(Pn);

    // No flow into wall
    pnt.next(Vn) = -pnt.current(Vn);
    pnt.next(NVn) = -pnt.current(NVn);
  });

  // Set values in the state
  auto localstate = state["species"][name];
  set(localstate["density"], Nn);
  set(localstate["AA"], AA); // Atomic mass
  set(localstate["pressure"], Pn);
  set(localstate["momentum"], NVn);
  set(localstate["velocity"], Vn);
  set(localstate["temperature"], Tn);
}

void NeutralMixed::finally(const Options& state) {
  const auto& localstate = state["species"][name];

  // extract auxiliary variables derived from
  // Nn, Pn, NVn, from the local state
  // and set boundary conditions on evolved quantities
  Tn = get<Field3D>(localstate["temperature"]);
  Vn = get<Field3D>(localstate["velocity"]);
  Pn = get<Field3D>(localstate["pressure"]);
  Nn = get<Field3D>(localstate["density"]);
  NVn = get<Field3D>(localstate["momentum"]);

  // Logarithms used to calculate perpendicular velocity
  // V_perp = -Dnn * ( Grad_perp(Nn)/Nn + Grad_perp(Tn)/Tn )
  //
  // Grad(Pn) / Pn = Grad(Tn)/Tn + Grad(Nn)/Nn
  //               = Grad(logTn + logNn)
  // Field3D logNn = log(Nn);
  // Field3D logTn = log(Tn);

  // Nnlim Used where division by neutral density is needed. On FCI meshes
  // with the parallel slices of Nn (from the state, with the sheath values)
  Nnlim = mesh->isFci() ? softFloor(Field3DParallel{Nn}, density_floor)
                        : softFloor(Nn, density_floor);
  // Tnlim used where positivity of Tn is required
  const Field3D Tnlim = softFloor(Tn, temperature_floor);
  // Pnlim used where positivity of Pn is required. On FCI meshes Pnlim and
  // logPnlim keep the parallel slices, which Grad_perp needs on structured
  // FCI meshes (limiters)
  Pnlim = mesh->isFci() ? softFloor(Field3DParallel{Pn}, pressure_floor)
                        : softFloor(Pn, pressure_floor);
  logPnlim = mesh->isFci() ? Field3D{Field3DParallel{log(Pnlim)}} : Field3D{log(Pnlim)};
  logPnlim.applyBoundary();
  ///////////////////////////////////////////////////////
  // Calculate cross-field diffusion from collision frequency
  //
  //
  // Pseudo-collisionality. A collision frequency calculated from user-set
  // maximum neutral mean free path to use as a floor for neutral collisionality.
  const Field3D nu_pseudo_mfp = sqrt(Tnlim / AA) / neutral_lmax;

  if (collisionality_override > 0.0) {
    // user has set an override for collision frequency
    Dnn_unlimited = (Tn / AA) / collisionality_override;
  } else {
    if (localstate.isSet("collision_frequency")) {
      // Collisionality
      // Braginskii mode: plasma - self collisions and ei, neutrals - CX, IZ
      if (collision_names.empty()) { // Calculate only once - at the beginning

        if (diffusion_collisions_mode == "afn") {
          for (const auto& collision :
               localstate["collision_frequencies"].getChildren()) {

            const std::string collision_name = collision.second.name();

            if ( // Charge exchange
                (collisionSpeciesMatch(collision_name, name, "+", "cx", "partial")) or
                // Ionisation
                (collisionSpeciesMatch(collision_name, name, "+", "iz", "partial")) or
                // Neutral-neutral collisions
                (collisionSpeciesMatch(collision_name, name, name, "coll", "exact"))) {
              collision_names.push_back(collision_name);
            }
          }
          // Multispecies mode: all collisions and CX are included
        } else if (diffusion_collisions_mode == "multispecies") {
          for (const auto& collision :
               localstate["collision_frequencies"].getChildren()) {

            const std::string collision_name = collision.second.name();

            if ( // Charge exchange
                (collisionSpeciesMatch(collision_name, name, "", "cx", "partial")) or
                // Any collision (en, in, ee, ii, nn)
                (collisionSpeciesMatch(collision_name, name, "", "coll", "partial"))) {
              collision_names.push_back(collision_name);
            }
          }

        } else {
          throw BoutException("\ndiffusion_collisions_mode for {:s} must be either "
                              "multispecies or braginskii",
                              name);
        }

        if (collision_names.empty()) {
          throw BoutException("\tNo collisions found for {:s} in neutral_mixed for "
                              "selected collisions mode",
                              name);
        }

        // Write chosen collisions to log file
        output_info.write("\t{:s} neutral collisionality mode: '{:s}' using ", name,
                          diffusion_collisions_mode);
        for (const auto& collision : collision_names) {
          output_info.write("{:s} ", collision);
        }
        output_info.write("\n");
      }

      // Collect the collisionalities based on list of names
      nu = 0;
      for (const auto& collision_name : collision_names) {
        nu += GET_VALUE(Field3D, localstate["collision_frequencies"][collision_name]);
      }

      // Floor collisionality to avoid unphysically large Dnn at low plasma densities
      Field3D nu_floored = nu + nu_pseudo_mfp * exp(-nu / nu_pseudo_mfp);

      // Dnn = Vth^2 / sigma
      Dnn_unlimited = (Tnlim / AA) / nu_floored;
    } else {
      Dnn_unlimited = (Tnlim / AA) / nu_pseudo_mfp;
    }
  }

  // Heat conductivity
  // Note: This is kappa_n = (5/2) * Pn / (m * nu)
  //       where nu is the collision frequency used in Dnn
  kappa_n_unlimited = (5. / 2) * Dnn_unlimited * Nnlim;

  // Viscosity
  // Relationship between heat conduction and viscosity for neutral
  // gas Chapman, Cowling "The Mathematical Theory of Non-Uniform
  // Gases", CUP 1952 Ferziger, Kaper "Mathematical Theory of
  // Transport Processes in Gases", 1972
  // eta_n = (2. / 5) * m_n * kappa_n;
  eta_n_unlimited = AA * (2. / 5) * kappa_n_unlimited;

  // Assemble flux limits
  /////////////////////////////////////////////////
  // Limiter lagging: update the regularised gradients in the limiter
  // denominators only when the solver time advances.
  bool update_limiter_gradient = true;
  if (lag_limiter_gradient && state.isSet("time")) {
    const BoutReal solve_time = get<BoutReal>(state["time"]);
    const bool first_call = !limiter_cache_valid;
    const bool new_time = solve_time != limiter_cache_time;

    update_limiter_gradient = first_call || new_time;
    limiter_cache_time = solve_time;
    limiter_cache_valid = true;
  }

  Dnn = copy(Dnn_unlimited);
  kappa_n_perp = copy(kappa_n_unlimited);
  kappa_n_par = copy(kappa_n_unlimited);
  eta_n_perp = copy(eta_n_unlimited);
  eta_n_par = copy(eta_n_unlimited);

  // Take smooth absolute of a gradient and regularise with:
  // Smooth user-set ceiling, which aids robustness in transients.
  // Smooth floor to avoid division by zero.
  auto regularise_gradient = [&](const Field3D& g_sq, BoutReal g_min,
                                 BoutReal g_max) -> Field3D {
    const BoutReal g_max_sq = SQ(g_max);
    const Field3D g_ceil = g_sq * g_max_sq / (g_sq + g_max_sq);
    const Field3D g_reg = sqrt(g_ceil + SQ(g_min));
    return g_reg;
  };

  // Mean speed in a non-drifting Maxwellian [Stangeby eq. 2.21, p.67]
  const Field3D vn_bar = sqrt(8.0 * Tnlim / (PI * AA));

  // Advection
  // Particle flux is (1/4)*vbar*Nn [Stangeby, under eq. 2.24, p.67];
  // the Nn factor enters at the operator through DnnNn.
  if (flux_limit_adv >= 0.0) {
    if (update_limiter_gradient) {
      grad_reg_adv =
          regularise_gradient(perpGradientSquared(logPnlim), limiter_gradient_floor,
                              limiter_gradient_ceiling);
    }
    Dmax = flux_limit_adv * (1. / 4) * vn_bar / grad_reg_adv;
  }
  blend_explicit_limit_with_fraction_limit(Dmax, diffusion_limit, flux_limit_adv);

  if (!combined_limiters) {

    // Conduction
    // Heat flux is (1/2)*vbar*Pn. The Nn is here, and the Tn comes from the
    // denominator being grad(Tn)/Tn rather than grad(Tn).
    // perpendicular
    if (flux_limit_cond_perp >= 0.0) {
      if (update_limiter_gradient) {
        grad_reg_cond_perp =
            regularise_gradient(perpGradientSquared(Tn, Tnlim), limiter_gradient_floor,
                                limiter_gradient_ceiling);
      }
      kappa_n_max_perp =
          flux_limit_cond_perp * (1. / 2) * vn_bar * Nnlim / grad_reg_cond_perp;
    }
    blend_explicit_limit_with_fraction_limit(kappa_n_max_perp, conduction_limit,
                                             flux_limit_cond_perp);

    // parallel
    if (flux_limit_cond_par >= 0.0) {
      if (update_limiter_gradient) {
        const Field3D g = Grad_par(Tn) / Tnlim;
        grad_reg_cond_par = regularise_gradient(g * g, limiter_gradient_floor_par,
                                                limiter_gradient_ceiling);
      }
      kappa_n_max_par =
          flux_limit_cond_par * (1. / 2) * vn_bar * Nnlim / grad_reg_cond_par;
    }
    blend_explicit_limit_with_fraction_limit(kappa_n_max_par, conduction_limit,
                                             flux_limit_cond_par);

    // Viscosity
    // Viscous momentum flux cannot exceed the pressure.
    // The regularisation is derived from the advection/conduction regularisation
    // using vn_bar, the mean thermal speed. This is necessary as viscosity uses
    // Grad_perp(Vn), which has units of [s^-1] as opposed to the conductivity
    // and advection which have [m^-1].

    // perpendicular
    if (flux_limit_visc_perp >= 0.0) {
      if (update_limiter_gradient) {
        grad_reg_visc_perp =
            regularise_gradient(perpGradientSquared(Vn, vn_bar), limiter_gradient_floor,
                                limiter_gradient_ceiling);
      }
      eta_n_max_perp = flux_limit_visc_perp * Pnlim / vn_bar / grad_reg_visc_perp;
    }
    blend_explicit_limit_with_fraction_limit(eta_n_max_perp, viscosity_limit,
                                             flux_limit_visc_perp);

    // parallel
    if (flux_limit_visc_par >= 0.0) {
      if (update_limiter_gradient) {
        const Field3D g = Grad_par(Vn) / vn_bar;
        grad_reg_visc_par = regularise_gradient(g * g, limiter_gradient_floor_par,
                                                limiter_gradient_ceiling);
      }
      eta_n_max_par = flux_limit_visc_par * Pnlim / vn_bar / grad_reg_visc_par;
    }
    blend_explicit_limit_with_fraction_limit(eta_n_max_par, viscosity_limit,
                                             flux_limit_visc_par);
  }

  // Apply flux limits
  /////////////////////////////////////////////////
  // Apply the limiter to each diffusion coefficient
  BOUT_FOR(i, Dnn.getRegion("RGN_NOBNDRY")) {
    if (Dmax.isAllocated()) {
      Dnn[i] = apply_limiter(Dnn_unlimited[i], Dmax[i], flux_limiter_sharpness);
    }

    if (!combined_limiters) {

      if (kappa_n_max_perp.isAllocated()) {
        kappa_n_perp[i] = apply_limiter(kappa_n_unlimited[i], kappa_n_max_perp[i],
                                        flux_limiter_sharpness);
      }
      if (kappa_n_max_par.isAllocated()) {
        kappa_n_par[i] = apply_limiter(kappa_n_unlimited[i], kappa_n_max_par[i],
                                       flux_limiter_sharpness);
      }
      if (eta_n_max_perp.isAllocated()) {
        eta_n_perp[i] =
            apply_limiter(eta_n_unlimited[i], eta_n_max_perp[i], flux_limiter_sharpness);
      }
      if (eta_n_max_par.isAllocated()) {
        eta_n_par[i] =
            apply_limiter(eta_n_unlimited[i], eta_n_max_par[i], flux_limiter_sharpness);
      }
    }
  }

  // Communicate Dnn before potentially using it to derive kappa and eta
  mesh->communicate(Dnn);
  Dnn.clearParallelSlices();
  Dnn.applyBoundary();

  // If limiters are combined, derive conduction and viscosity from Dnn
  if (combined_limiters) {
    kappa_n_perp = (5. / 2) * (Nnlim * Dnn);
    eta_n_perp = (2. / 5) * AA * kappa_n_perp;
    kappa_n_par = copy(kappa_n_perp);
    eta_n_par = copy(eta_n_perp);

    // For diagnostics only:
    if (Dmax.isAllocated()) {
      kappa_n_max_perp = (5. / 2) * (Nnlim * Dmax);
      eta_n_max_perp = (2. / 5) * (AA * kappa_n_max_perp);
      kappa_n_max_par = copy(kappa_n_max_perp);
      eta_n_max_par = copy(eta_n_max_perp);
    }
  }

  // Apply boundary conditions
  // Note: these are defined using .setBoundary() in constructor
  mesh->communicate(kappa_n_unlimited);
  kappa_n_unlimited.clearParallelSlices();
  kappa_n_unlimited.applyBoundary();

  mesh->communicate(kappa_n_perp);
  kappa_n_perp.clearParallelSlices();
  kappa_n_perp.applyBoundary();

  // The parallel coefficients keep their parallel slices on FCI meshes, for
  // the parallel operators and their values at the targets
  mesh->communicate(kappa_n_par);
  if (not mesh->isFci()) {
    kappa_n_par.clearParallelSlices();
  }
  kappa_n_par.applyBoundary();

  mesh->communicate(eta_n_unlimited);
  eta_n_unlimited.clearParallelSlices();
  eta_n_unlimited.applyBoundary();

  mesh->communicate(eta_n_perp);
  eta_n_perp.clearParallelSlices();
  eta_n_perp.applyBoundary();

  mesh->communicate(eta_n_par);
  if (not mesh->isFci()) {
    eta_n_par.clearParallelSlices();
  }
  eta_n_par.applyBoundary();

  // Neutral diffusion parameters have the same boundary condition as Dnn
  DnnNn = Dnn * Nnlim;
  DnnPn = Dnn * Pnlim;
  DnnNVn = Dnn * NVn;

  DnnPn.applyBoundary();
  DnnNn.applyBoundary();
  DnnNVn.applyBoundary();

  // Hardcode sheath BCs
  // Override all diffusion coefficient BCs to be zero at targets if sheath is enabled.
  // Heat fluxes through the sheath are handled by the neutral_boundary component.
  auto zero_at_boundary = [&](Field3D& f) {
    sheath_boundary.iter([&](auto& pnt) { pnt.next(f) = -pnt.current(f); });
  };

  // On FCI meshes the perpendicular operators work within the poloidal
  // planes and do not reach the targets: only the parallel coefficients
  // need values there
  const bool structured = not mesh->isFci();
  if (structured) {
    zero_at_boundary(Dnn);
    zero_at_boundary(DnnNn);
    zero_at_boundary(DnnPn);
    zero_at_boundary(DnnNVn);
  }

  if (zero_sheath_conductivity) {
    if (structured) {
      zero_at_boundary(kappa_n_unlimited);
    }
    zero_at_boundary(kappa_n_par);
    if (structured) {
      zero_at_boundary(kappa_n_perp);
    }
  }

  if (zero_sheath_viscosity) {
    if (structured) {
      zero_at_boundary(eta_n_unlimited);
      zero_at_boundary(eta_n_perp);
    }
    zero_at_boundary(eta_n_par);
  }

  // Sound speed appearing in Lax flux for advection terms
  sound_speed = 0;
  if (lax_flux) {
    if (state.isSet("fastest_wave")) {
      sound_speed = get<Field3D>(state["fastest_wave"]);
    } else {
      sound_speed = sqrt(Tn * (5. / 3) / AA);
    }
  }
  if (mesh->isFci()) {
    mesh->communicate(sound_speed);
  }

  /////////////////////////////////////////////////////
  // Neutral density
  TRACE("Neutral density");
  ddt(Nn) = -FV::Div_par_mod<ParLimiter>(Nn, Vn, sound_speed, pf_adv_par_ylow, true,
                                         false, fci_reconstruct); // Parallel advection

  // Perpendicular diffusion
  ddt(Nn) += perpDiffusion(DnnNn, logPnlim, pf_adv_perp_xlow, pf_adv_perp_ylow,
                           SkewScale::logarithm);

  Sn = density_source; // Save for possible output
  if (localstate.isSet("density_source")) {
    Sn += get<Field3D>(localstate["density_source"]);
  }
  ddt(Nn) += Sn; // Always add density_source

  /////////////////////////////////////////////////////
  // Neutral pressure
  TRACE("Neutral pressure");

  ddt(Pn) = -(5. / 3)
                * FV::Div_par_mod<ParLimiter>( // Parallel advection
                    Pn, Vn, sound_speed, ef_adv_par_ylow, true, false, fci_reconstruct)
            + (2. / 3) * Vn * Grad_par(Pn); // Work done

  // Perpendicular advection of pressure
  ddt(Pn) += (5. / 3)
             * perpDiffusion(DnnPn, logPnlim, ef_adv_perp_xlow, ef_adv_perp_ylow,
                             SkewScale::logarithm);

  // The factor here is 5/2 as we're advecting internal energy and pressure.
  ef_adv_par_ylow *= 5. / 2;
  ef_adv_perp_xlow *= 5. / 2;
  ef_adv_perp_ylow *= 5. / 2;

  if (neutral_conduction) {
    ddt(Pn) += (2. / 3)
               * Div_par_K_Grad_par_mod(kappa_n_par, Tn, // Parallel conduction
                                        ef_cond_par_ylow,
                                        false, // No conduction through target boundary
                                        conduction_method);

    // Perpendicular conduction
    ddt(Pn) +=
        (2. / 3) * perpDiffusion(kappa_n_perp, Tn, ef_cond_perp_xlow, ef_cond_perp_ylow);

    // The factor here is likely 3/2 as this is pure energy flow, but needs checking.
    ef_cond_perp_xlow *= 3. / 2;
    ef_cond_perp_ylow *= 3. / 2;
    ef_cond_par_ylow *= 3. / 2;
  }

  Sp = pressure_source;
  if (localstate.isSet("energy_source")) {
    Sp += (2. / 3) * get<Field3D>(localstate["energy_source"]);
  }
  ddt(Pn) += Sp;

  if (evolve_momentum) {

    /////////////////////////////////////////////////////
    // Neutral momentum
    TRACE("Neutral momentum");

    ddt(NVn) = -AA
                   * FV::Div_par_fvv<ParLimiter>( // Momentum flow
                       Nnlim, Vn, sound_speed, true, fci_reconstruct)

               - Grad_par(Pn); // Pressure gradient

    // Perpendicular advection of momentum
    ddt(NVn) += perpDiffusion(DnnNVn, logPnlim, mf_adv_perp_xlow, mf_adv_perp_ylow,
                              SkewScale::logarithm);

    if (neutral_viscosity) {
      // NOTE: The following viscosity terms are not (yet) balanced
      //       by a viscous heating term
      // Relationship between heat conduction and viscosity for neutral
      // gas Chapman, Cowling "The Mathematical Theory of Non-Uniform
      // Gases", CUP 1952 Ferziger, Kaper "Mathematical Theory of
      // Transport Processes in Gases", 1972
      // eta_n = (2. / 5) * kappa_n;

      Field3D viscosity_source = Div_par_K_Grad_par_mod( // Parallel viscosity
          eta_n_par, Vn, mf_visc_par_ylow,
          false, // No viscosity through target boundary
          conduction_method);

      // Perpendicular viscosity
      viscosity_source += perpDiffusion(eta_n_perp, Vn, mf_visc_perp_xlow,
                                        mf_visc_perp_ylow, SkewScale::signed_);

      ddt(NVn) += viscosity_source;
      ddt(Pn) += -(2. / 3) * Vn * viscosity_source;
    }
    Snv = momentum_source;
    if (localstate.isSet("momentum_source")) {
      Snv += get<Field3D>(localstate["momentum_source"]);
    }
    ddt(NVn) += Snv;

  } else {
    ddt(NVn) = 0;
    Snv = 0;
  }

  // Scale time derivatives
  if (state.isSet("scale_timederivs")) {
    Field3D scale_timederivs = get<Field3D>(state["scale_timederivs"]);
    ddt(Nn) *= scale_timederivs;
    ddt(Pn) *= scale_timederivs;
    ddt(NVn) *= scale_timederivs;
  }

  if (freeze_low_density) {
    // Apply a factor to time derivatives in low density regions.
    // Keep the sources and sinks, so that temperature and flow
    // equilibriates with the plasma through collisions.

    Field3D Nn_s, Pn_s, NVn_s;
    if (localstate.isSet("density_source")) {
      Nn_s = get<Field3D>(localstate["density_source"]);
    } else {
      Nn_s = 0.0;
    }
    if (localstate.isSet("energy_source")) {
      Pn_s = (2. / 3) * get<Field3D>(localstate["energy_source"]);
    } else {
      Pn_s = 0.0;
    }
    if (localstate.isSet("momentum_source")) {
      NVn_s = get<Field3D>(localstate["momentum_source"]);
    } else {
      NVn_s = 0.0;
    }

    for (auto& i : Nn.getRegion("RGN_NOBNDRY")) {
      // Local average density.
      // The purpose is to turn on evolution when nearby cells contain significant
      // density.
      const BoutReal meanNn =
          (1. / 6) * (2 * Nn[i] + Nn[i.xp()] + Nn[i.xm()] + Nn[i.yp()] + Nn[i.ym()]);
      const BoutReal factor = exp(-density_floor / meanNn);
      ddt(Nn)[i] = factor * ddt(Nn)[i] + (1. - factor) * Nn_s[i];
      ddt(Pn)[i] = factor * ddt(Pn)[i] + (1. - factor) * Pn_s[i];
      ddt(NVn)[i] = factor * ddt(NVn)[i] + (1. - factor) * NVn_s[i];
    }
  }

#if CHECKLEVEL >= 1
  for (auto& i : Nn.getRegion("RGN_NOBNDRY")) {
    if (!std::isfinite(ddt(Nn)[i])) {
      throw BoutException("ddt(N{}) non-finite at {}\n", name, i);
    }
    if (!std::isfinite(ddt(Pn)[i])) {
      throw BoutException("ddt(P{}) non-finite at {}\n", name, i);
    }
    if (!std::isfinite(ddt(NVn)[i])) {
      throw BoutException("ddt(NV{}) non-finite at {}\n", name, i);
    }
  }
#endif
}

void NeutralMixed::outputVars(Options& state) {
  // Normalisations
  auto Nnorm = get<BoutReal>(state["Nnorm"]);
  auto Tnorm = get<BoutReal>(state["Tnorm"]);
  auto Omega_ci = get<BoutReal>(state["Omega_ci"]);
  auto Cs0 = get<BoutReal>(state["Cs0"]);
  auto rho_s0 = get<BoutReal>(state["rho_s0"]);
  const BoutReal Pnorm = SI::qe * Tnorm * Nnorm;

  state[std::string("N") + name].setAttributes({{"time_dimension", "t"},
                                                {"units", "m^-3"},
                                                {"conversion", Nnorm},
                                                {"standard_name", "density"},
                                                {"long_name", name + " number density"},
                                                {"species", name},
                                                {"source", "neutral_mixed"}});

  state[std::string("P") + name].setAttributes({{"time_dimension", "t"},
                                                {"units", "Pa"},
                                                {"conversion", Pnorm},
                                                {"standard_name", "pressure"},
                                                {"long_name", name + " pressure"},
                                                {"species", name},
                                                {"source", "neutral_mixed"}});

  state[std::string("NV") + name].setAttributes(
      {{"time_dimension", "t"},
       {"units", "kg / m^2 / s"},
       {"conversion", SI::Mp * Nnorm * Cs0},
       {"standard_name", "momentum"},
       {"long_name", name + " parallel momentum"},
       {"species", name},
       {"source", "neutral_mixed"}});

  set_with_attrs(state[std::string("V") + name], Vn,
                 {{"time_dimension", "t"},
                  {"units", "m / s"},
                  {"conversion", Cs0},
                  {"standard_name", "velocity"},
                  {"long_name", name + " parallel velocity"},
                  {"source", "neutral_mixed"}});

  if (output_ddt) {
    set_with_attrs(
        state[std::string("ddt(N") + name + std::string(")")], ddt(Nn),
        {{"time_dimension", "t"},
         {"units", "m^-3 s^-1"},
         {"conversion", Nnorm * Omega_ci},
         {"long_name", std::string("Rate of change of ") + name + " number density"},
         {"source", "neutral_mixed"}});
    set_with_attrs(state[std::string("ddt(P") + name + std::string(")")], ddt(Pn),
                   {{"time_dimension", "t"},
                    {"units", "Pa s^-1"},
                    {"conversion", Pnorm * Omega_ci},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[std::string("ddt(NV") + name + std::string(")")], ddt(NVn),
                   {{"time_dimension", "t"},
                    {"units", "kg m^-2 s^-2"},
                    {"conversion", SI::Mp * Nnorm * Cs0 * Omega_ci},
                    {"source", "neutral_mixed"}});
  }
  if (diagnose) {
    set_with_attrs(state[std::string("T") + name], Tn,
                   {{"time_dimension", "t"},
                    {"units", "eV"},
                    {"conversion", Tnorm},
                    {"standard_name", "temperature"},
                    {"long_name", name + " temperature"},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[std::string("Dnn") + name], Dnn,
                   {{"time_dimension", "t"},
                    {"units", "m^2/s"},
                    {"conversion", Cs0 * Cs0 / Omega_ci},
                    {"standard_name", "diffusion coefficient"},
                    {"long_name", name + " diffusion coefficient"},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[fmt::format("Dnn{}_unlimited", name)], Dnn_unlimited,
                   {{"time_dimension", "t"},
                    {"units", "m^2/s"},
                    {"conversion", Cs0 * Cs0 / Omega_ci},
                    {"standard_name", "diffusion coefficient"},
                    {"long_name", name + " unlimited diffusion coefficient"},
                    {"source", "neutral_mixed"}});
    if (Dmax.isAllocated()) {
      set_with_attrs(state[fmt::format("Dnn{}_max", name)], Dmax,
                     {{"time_dimension", "t"},
                      {"units", "m^2/s"},
                      {"conversion", Cs0 * Cs0 / Omega_ci},
                      {"standard_name", "diffusion coefficient"},
                      {"long_name", name + " maximum diffusion coefficient"},
                      {"source", "neutral_mixed"}});
    }
    set_with_attrs(state[fmt::format("kappa_{}_unlimited", name)], kappa_n_unlimited,
                   {{"time_dimension", "t"},
                    {"units", "W / m / eV"},
                    {"conversion", (Pnorm * Omega_ci * SQ(rho_s0)) / Tnorm},
                    {"standard_name", "conductivity"},
                    {"long_name", name + " unlimited conductivity"},
                    {"source", "neutral_mixed"}});
    if (kappa_n_max_perp.isAllocated()) {
      set_with_attrs(state[fmt::format("kappa_{}_max_perp", name)], kappa_n_max_perp,
                     {{"time_dimension", "t"},
                      {"units", "W / m / eV"},
                      {"conversion", (Pnorm * Omega_ci * SQ(rho_s0)) / Tnorm},
                      {"standard_name", "conductivity"},
                      {"long_name", name + " maximum perpendicular conductivity"},
                      {"source", "neutral_mixed"}});
    }
    if (kappa_n_max_par.isAllocated()) {
      set_with_attrs(state[fmt::format("kappa_{}_max_par", name)], kappa_n_max_par,
                     {{"time_dimension", "t"},
                      {"units", "W / m / eV"},
                      {"conversion", (Pnorm * Omega_ci * SQ(rho_s0)) / Tnorm},
                      {"standard_name", "conductivity"},
                      {"long_name", name + " maximum parallel conductivity"},
                      {"source", "neutral_mixed"}});
    }
    set_with_attrs(state[fmt::format("kappa_{}_perp", name)], kappa_n_perp,
                   {{"time_dimension", "t"},
                    {"units", "W / m / eV"},
                    {"conversion", (Pnorm * Omega_ci * SQ(rho_s0)) / Tnorm},
                    {"standard_name", "conductivity"},
                    {"long_name", name + " perpendicular conductivity"},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[fmt::format("kappa_{}_par", name)], kappa_n_par,
                   {{"time_dimension", "t"},
                    {"units", "W / m / eV"},
                    {"conversion", (Pnorm * Omega_ci * SQ(rho_s0)) / Tnorm},
                    {"standard_name", "conductivity"},
                    {"long_name", name + " parallel conductivity"},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[fmt::format("eta_{}_unlimited", name)], eta_n_unlimited,
                   {{"time_dimension", "t"},
                    {"units", "Pa s"},
                    {"conversion", Pnorm / Omega_ci},
                    {"standard_name", "viscosity"},
                    {"long_name", name + " unlimited viscosity"},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[fmt::format("eta_{}_perp", name)], eta_n_perp,
                   {{"time_dimension", "t"},
                    {"units", "Pa s"},
                    {"conversion", Pnorm / Omega_ci},
                    {"standard_name", "viscosity"},
                    {"long_name", name + " perpendicular viscosity"},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[fmt::format("eta_{}_par", name)], eta_n_par,
                   {{"time_dimension", "t"},
                    {"units", "Pa s"},
                    {"conversion", Pnorm / Omega_ci},
                    {"standard_name", "viscosity"},
                    {"long_name", name + " parallel viscosity"},
                    {"source", "neutral_mixed"}});
    if (eta_n_max_perp.isAllocated()) {
      set_with_attrs(state[fmt::format("eta_{}_max_perp", name)], eta_n_max_perp,
                     {{"time_dimension", "t"},
                      {"units", "Pa s"},
                      {"conversion", Pnorm / Omega_ci},
                      {"standard_name", "viscosity"},
                      {"long_name", name + " maximum perpendicular viscosity"},
                      {"source", "neutral_mixed"}});
    }
    if (eta_n_max_par.isAllocated()) {
      set_with_attrs(state[fmt::format("eta_{}_max_par", name)], eta_n_max_par,
                     {{"time_dimension", "t"},
                      {"units", "Pa s"},
                      {"conversion", Pnorm / Omega_ci},
                      {"standard_name", "viscosity"},
                      {"long_name", name + " maximum parallel viscosity"},
                      {"source", "neutral_mixed"}});
    }
    set_with_attrs(state[std::string("SN") + name], Sn,
                   {{"time_dimension", "t"},
                    {"units", "m^-3 s^-1"},
                    {"conversion", Nnorm * Omega_ci},
                    {"standard_name", "density source"},
                    {"long_name", name + " number density source"},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[std::string("SP") + name], Sp,
                   {{"time_dimension", "t"},
                    {"units", "Pa s^-1"},
                    {"conversion", SI::qe * Tnorm * Nnorm * Omega_ci},
                    {"standard_name", "pressure source"},
                    {"long_name", name + " pressure source"},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[std::string("SNV") + name], Snv,
                   {{"time_dimension", "t"},
                    {"units", "kg m^-2 s^-2"},
                    {"conversion", SI::Mp * Nnorm * Cs0 * Omega_ci},
                    {"standard_name", "momentum source"},
                    {"long_name", name + " momentum source"},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[std::string("S") + name + std::string("_src")], density_source,
                   {{"time_dimension", "t"},
                    {"units", "m^-3 s^-1"},
                    {"conversion", Nnorm * Omega_ci},
                    {"standard_name", "density source"},
                    {"long_name", name + " number density source"},
                    {"species", name},
                    {"source", "neutral_mixed"}});
    set_with_attrs(state[std::string("P") + name + std::string("_src")], pressure_source,
                   {{"time_dimension", "t"},
                    {"units", "Pa s^-1"},
                    {"conversion", Pnorm * Omega_ci},
                    {"standard_name", "pressure source"},
                    {"long_name", name + " pressure source"},
                    {"species", name},
                    {"source", "neutral_mixed"}});

    ///////////////////////////////////////////////////
    // Parallel flow diagnostics

    // Particle flows due to advection
    if (pf_adv_perp_xlow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("pf{}_adv_perp_xlow", name)], pf_adv_perp_xlow,
          {{"time_dimension", "t"},
           {"units", "s^-1"},
           {"conversion", rho_s0 * SQ(rho_s0) * Nnorm * Omega_ci},
           {"standard_name", "particle flow"},
           {"long_name", name + " radial component of perpendicular advection flow."},
           {"species", name},
           {"source", "neutral_mixed"}});
    }
    if (pf_adv_perp_ylow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("pf{}_adv_perp_ylow", name)], pf_adv_perp_ylow,
          {{"time_dimension", "t"},
           {"units", "s^-1"},
           {"conversion", rho_s0 * SQ(rho_s0) * Nnorm * Omega_ci},
           {"standard_name", "particle flow"},
           {"long_name", name + " poloidal component of perpendicular advection flow."},
           {"species", name},
           {"source", "evolve_density"}});
    }
    if (pf_adv_par_ylow.isAllocated()) {
      set_with_attrs(state[fmt::format("pf{}_adv_par_ylow", name)], pf_adv_par_ylow,
                     {{"time_dimension", "t"},
                      {"units", "s^-1"},
                      {"conversion", rho_s0 * SQ(rho_s0) * Nnorm * Omega_ci},
                      {"standard_name", "particle flow"},
                      {"long_name", name + " parallel advection flow."},
                      {"species", name},
                      {"source", "evolve_density"}});
    }

    // Momentum flows due to advection
    if (mf_adv_perp_xlow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("mf{}_adv_perp_xlow", name)], mf_adv_perp_xlow,
          {{"time_dimension", "t"},
           {"units", "N"},
           {"conversion", rho_s0 * SQ(rho_s0) * SI::Mp * Nnorm * Cs0 * Omega_ci},
           {"standard_name", "momentum flow"},
           {"long_name",
            name + " radial component of perpendicular momentum advection flow."},
           {"species", name},
           {"source", "evolve_momentum"}});
    }
    if (mf_adv_perp_ylow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("mf{}_adv_perp_ylow", name)], mf_adv_perp_ylow,
          {{"time_dimension", "t"},
           {"units", "N"},
           {"conversion", rho_s0 * SQ(rho_s0) * SI::Mp * Nnorm * Cs0 * Omega_ci},
           {"standard_name", "momentum flow"},
           {"long_name",
            name + " poloidal component of perpendicular momentum advection flow."},
           {"species", name},
           {"source", "evolve_momentum"}});
    }
    // This one is awaiting flow implementation into Div_par_fvv

    // if (mf_adv_par_ylow.isAllocated()) {
    //   set_with_attrs(state[fmt::format("mf{}_adv_par_ylow", name)], mf_adv_par_ylow,
    //                {{"time_dimension", "t"},
    //                 {"units", "N"},
    //                 {"conversion", rho_s0 * SQ(rho_s0) * SI::Mp * Nnorm * Cs0 *
    //                 Omega_ci},
    //                 {"standard_name", "momentum flow"},
    //                 {"long_name", name + " parallel momentum advection flow. Note: May
    //                 be incomplete."},
    //                 {"species", name},
    //                 {"source", "evolve_momentum"}});
    // }

    // Momentum flows due to viscosity
    if (mf_visc_perp_ylow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("mf{}_visc_perp_ylow", name)], mf_visc_perp_ylow,
          {{"time_dimension", "t"},
           {"units", "N"},
           {"conversion", rho_s0 * SQ(rho_s0) * SI::Mp * Nnorm * Cs0 * Omega_ci},
           {"standard_name", "momentum flow"},
           {"long_name", name + " poloidal component of perpendicular viscosity."},
           {"species", name},
           {"source", "evolve_momentum"}});
    }
    if (mf_visc_perp_xlow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("mf{}_visc_perp_xlow", name)], mf_visc_perp_xlow,
          {{"time_dimension", "t"},
           {"units", "N"},
           {"conversion", rho_s0 * SQ(rho_s0) * SI::Mp * Nnorm * Cs0 * Omega_ci},
           {"standard_name", "momentum flow"},
           {"long_name", name + " radial component of perpendicular viscosity."},
           {"species", name},
           {"source", "evolve_momentum"}});
    }
    if (mf_visc_par_ylow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("mf{}_visc_par_ylow", name)], mf_visc_par_ylow,
          {{"time_dimension", "t"},
           {"units", "N"},
           {"conversion", rho_s0 * SQ(rho_s0) * SI::Mp * Nnorm * Cs0 * Omega_ci},
           {"standard_name", "momentum flow"},
           {"long_name", name + " parallel viscosity."},
           {"species", name},
           {"source", "evolve_momentum"}});
    }

    // Energy flows due to advection
    if (ef_adv_perp_xlow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("ef{}_adv_perp_xlow", name)], ef_adv_perp_xlow,
          {{"time_dimension", "t"},
           {"units", "W"},
           {"conversion", rho_s0 * SQ(rho_s0) * Pnorm * Omega_ci},
           {"standard_name", "power"},
           {"long_name", name + " radial component of perpendicular energy advection."},
           {"species", name},
           {"source", "evolve_pressure"}});
    }
    if (ef_adv_perp_ylow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("ef{}_adv_perp_ylow", name)], ef_adv_perp_ylow,
          {{"time_dimension", "t"},
           {"units", "W"},
           {"conversion", rho_s0 * SQ(rho_s0) * Pnorm * Omega_ci},
           {"standard_name", "power"},
           {"long_name", name + " poloidal component of perpendicular energy advection."},
           {"species", name},
           {"source", "evolve_pressure"}});
    }
    if (ef_adv_par_ylow.isAllocated()) {
      set_with_attrs(state[fmt::format("ef{}_adv_par_ylow", name)], ef_adv_par_ylow,
                     {{"time_dimension", "t"},
                      {"units", "W"},
                      {"conversion", rho_s0 * SQ(rho_s0) * Pnorm * Omega_ci},
                      {"standard_name", "power"},
                      {"long_name", name + " parallel energy advection."},
                      {"species", name},
                      {"source", "evolve_pressure"}});
    }

    // Energy flows due to conduction
    if (ef_cond_perp_xlow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("ef{}_cond_perp_xlow", name)], ef_cond_perp_xlow,
          {{"time_dimension", "t"},
           {"units", "W"},
           {"conversion", rho_s0 * SQ(rho_s0) * Pnorm * Omega_ci},
           {"standard_name", "power"},
           {"long_name", name + " radial component of perpendicular conduction."},
           {"species", name},
           {"source", "evolve_pressure"}});
    }
    if (ef_cond_perp_ylow.isAllocated()) {
      set_with_attrs(
          state[fmt::format("ef{}_cond_perp_ylow", name)], ef_cond_perp_ylow,
          {{"time_dimension", "t"},
           {"units", "W"},
           {"conversion", rho_s0 * SQ(rho_s0) * Pnorm * Omega_ci},
           {"standard_name", "power"},
           {"long_name", name + " poloidal component of perpendicular conduction."},
           {"species", name},
           {"source", "evolve_pressure"}});
    }
    if (ef_cond_par_ylow.isAllocated()) {
      set_with_attrs(state[fmt::format("ef{}_cond_par_ylow", name)], ef_cond_par_ylow,
                     {{"time_dimension", "t"},
                      {"units", "W"},
                      {"conversion", rho_s0 * SQ(rho_s0) * Pnorm * Omega_ci},
                      {"standard_name", "power"},
                      {"long_name", name + " parallel conduction."},
                      {"species", name},
                      {"source", "evolve_pressure"}});
    }
  }
}

void NeutralMixed::precon([[maybe_unused]] const Options& state, BoutReal gamma) {
  if (!precondition) {
    return;
  }

  const std::string bndry =
      "neumann"; // Previously Dirichlet was used here, but Neumann performs better
  const BoutReal schur_factor = neutral_conduction ? 10. / 3 : 5. / 3;

  // Div(a Grad_perp(f)); on a list of cells through the faces, two-point
  // (without the bounded correction for skewed faces, so that it is linear)
  auto perp = [&](const Field3D& a, const Field3D& f) {
    return list_op ? (*list_op)(a, f, nullptr, false, SkewScale::none)
                   : FV::Div_a_Grad_perp(a, f);
  };

  // The time solver keeps the boundary cells of a list (RGN_WALL_NODES)
  // fixed: their rows of the matrix are the identity, so they keep the
  // values they are given
  std::array<Field3D, 3> given;
  if (list_op) {
    given = {copy(ddt(Nn)), copy(ddt(Pn)), evolve_momentum ? copy(ddt(NVn)) : Field3D{}};
  }

  // First matrix
  //   ( I   0)
  //   (-LE  I)

  Field3D DTdtN = Dnn * Tn * ddt(Nn);
  mesh->communicate(DTdtN);
  DTdtN.applyBoundary(bndry);

  ddt(Pn) -= (gamma * 5. / 3) * perp(DTdtN, logPnlim);

  // Second matrix: Invert Pshur
  //   (E^-1   0  )
  //   ( 0    P^-1)
  //
  // d Laplace_perp(x) + a x + (1/c1)Grad(c2) dot Grad_perp(x) = b
  if (list_op) {
    // The conservative form (5/3) Div(Dnn Pn Grad(ln Pn)) = (5/3) Div(Dnn
    // Grad(Pn)) with Dnn fixed, as D / C Div(C Grad_perp(x)) + A x with
    // C = Dnn and A = 1 (axisymmetric coefficients)
    inv->setCoefA(1.0);
    inv->setCoefC(Dnn);
  } else {
    inv->setCoefA(1 - gamma * perp(Dnn, logPnlim));
    inv->setCoefC1(-1. / ((gamma * 5. / 3) * Dnn));
    inv->setCoefC2(logPnlim);
  }
  inv->setCoefD(-gamma * schur_factor * Dnn);

  // inv->setInnerBoundaryFlags(INVERT_DC_GRAD);
  // inv->setOuterBoundaryFlags(INVERT_DC_GRAD);

  ddt(Pn) = inv->solve(ddt(Pn));
  mesh->communicate(ddt(Pn));
  ddt(Pn).applyBoundary(bndry);

  // Third matrix: update Nn and NVn equations
  // ( I   E^-1U )
  // ( 0     I   )

  ddt(Nn) += gamma * perp(DnnNn / Pnlim, ddt(Pn));

  if (evolve_momentum) {
    ddt(NVn) += gamma * perp(DnnNVn / Pnlim, ddt(Pn));
  }

  if (list_op) {
    BOUT_FOR(i, mesh->getRegion3D("RGN_WALL_NODES")) {
      ddt(Nn)[i] = given[0][i];
      ddt(Pn)[i] = given[1][i];
      if (evolve_momentum) {
        ddt(NVn)[i] = given[2][i];
      }
    }
  }

  for (auto& i : Nn.getRegion("RGN_NOBNDRY")) {
    if (!std::isfinite(ddt(Nn)[i])) {
      throw BoutException("Precon ddt(N{}) non-finite at {}\n", name, i);
    }
    if (!std::isfinite(ddt(Pn)[i])) {
      throw BoutException("Precon ddt(P{}) non-finite at {}\n", name, i);
    }
    if (evolve_momentum and !std::isfinite(ddt(NVn)[i])) {
      throw BoutException("Precon ddt(NV{}) non-finite at {}\n", name, i);
    }
  }
}
