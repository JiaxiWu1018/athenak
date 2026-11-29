//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file fastflow.cpp
//! \brief Implementation of the apparent horizon finder class
//!        based on the fast-flow algorithm of Gundlach:1997us and Alcubierre:1998rq

#include <math.h> // NAN
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <limits>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

#include "fastflow.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/coordinates.hpp"
#include "compact_object_tracker.hpp"
#include "utils/spherical_harm.hpp"
#include "utils/lagrange_interpolator.hpp"
#include "z4c.hpp"
#include "coordinates/cell_locations.hpp"
#include "utils/inline_interpolator.hpp"

//----------------------------------------------------------------------------------------
//! \fn FastFlow::FastFlow(MeshBlockPack *pmbp, ParameterInput * pin, int n)
//! \brief Constructor for FastFlow class.
FastFlow::FastFlow(MeshBlockPack *pmbp, ParameterInput *pin, int n):
  Y0("Y0",1,1), Yc("Yc",1,1), Ys("Ys",1,1),
  dY0dth("dY0dth",1,1), dYcdth("dYcdth",1,1),
  dYsdth("dYsdth",1,1), dYcdph("dYcdph",1,1),
  dYsdph("dYsdph",1,1), dY0dth2("dY0dth2",1,1),
  dYcdth2("dYcdth2",1,1), dYcdthdph("dYcdthdph",1,1),
  dYsdth2("dYsdth2",1,1), dYsdthdph("dYsdthdph",1,1),
  dYcdph2("dYcdph2",1,1), dYsdph2("dYsdph2",1,1),
  a0("a0",1), ac("ac",1), as("as",1),
  a0_surf("a0_surf",1), ac_surf("ac_surf",1), as_surf("as_surf",1),
  rr("rr",1), rr_dth("rr_dth",1), rr_dph("rr_dph",1),
  rho("rho",1), dg("dg",1,1,1,1,1), g_interp("g_interp",1,1),
  K_interp("K_interp",1,1), dg_interp("dg_interp",1,1),
  pmbp(pmbp), pin(pin) {
  nh = n; // The n-th horizon
  std::string n_str = std::to_string(nh);

  // Read parameter input variables.
  nhorizon = pin->GetOrAddInteger("fastflow", "num_horizons", 1); // Number of horizons
  ntheta = pin->GetOrAddInteger("fastflow", "ntheta", 5); // Number of points theta

  lmax = pin->GetOrAddInteger("fastflow", "lmax", 4);
  lmax1 = lmax + 1;

  // Flow parameters
  flow_iterations = pin->GetOrAddInteger("fastflow", "flow_iterations_" + n_str, 100);
  flow_alpha_beta_const = pin->GetOrAddReal("fastflow",
                                            "flow_alpha_beta_const_" + n_str, 1.0);
  flow_function = pin->GetOrAddString("fastflow", "flow", "standard");
  if (flow_function.compare("expansion") == 0) {
    flowflag = 1;
  } else if (flow_function.compare("standard") == 0) {
    flowflag = 2;
  } else if (flow_function.compare("shear") == 0) {
    flowflag = 3;
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl
              << "Invalid flow function specified!\n"
                 "(Options are expansion, standard, shear)" << std::endl;
    exit(EXIT_FAILURE);
  }

  // Convergence parameters
  hmean_tol = pin->GetOrAddReal("fastflow", "hmean_tol_" + n_str, 100.);
  mass_tol = pin->GetOrAddReal("fastflow", "mass_tol_" + n_str, 1e-2);

  // Output booleans
  verbose = pin->GetOrAddBoolean("fastflow", "verbose", false);
  output_ylm = pin->GetOrAddBoolean("fastflow", "output_ylm", false);
  output_grid = pin->GetOrAddBoolean("fastflow", "output_grid", false);

  root = pin->GetOrAddInteger("fastflow", "mpi_root", 0);
  merger_distance = pin->GetOrAddReal("fastflow", "merger_distance", 0.1);
  // use_stored_metric_drvts = pin->GetOrAddBoolean("fastflow",
  //                                  "store_metric_drvts", false);

  // Initial guess
  initial_radius = pin->GetOrAddReal("fastflow", "initial_radius_" + n_str, 1.0);
  rr_min = -1.0;

  expand_guess = pin->GetOrAddReal("fastflow", "expand_guess", 1.0);
  reuse_last_surface_shape = pin->GetOrAddBoolean(
      "fastflow", "reuse_last_surface_shape_" + n_str, false);
  persist_surface_shape = pin->GetOrAddBoolean(
      "fastflow", "persist_surface_shape_" + n_str, false);
  restart_surface_guess_valid = false;
  diagnostic_dt = pin->GetOrAddReal("fastflow", "diagnostic_dt", 0.0);

  // If surface was found prior to checkpoint, read it as warm-up guess
  last_a0 = pin->GetOrAddReal("fastflow", "last_a0_" + n_str, -1.0);
  ah_found = pin->GetOrAddBoolean("fastflow", "ah_found_a0_" + n_str, false);
  time_first_found = pin->GetOrAddReal("fastflow", "time_first_found_" + n_str, -1.0);

  // Center
  center[0] = pin->GetOrAddReal("fastflow", "center_x_" + n_str, 0.0);
  center[1] = pin->GetOrAddReal("fastflow", "center_y_" + n_str, 0.0);
  center[2] = pin->GetOrAddReal("fastflow", "center_z_" + n_str, 0.0);

  // Punctures
  npunct = pin->GetOrAddInteger("fastflow", "npunct", 0); // Number of punctures
  use_puncture = pin->GetOrAddInteger("fastflow", "use_puncture_" + n_str, -1);
  consumer_exclude_other_punctures = pin->GetOrAddBoolean(
      "fastflow", "consumer_exclude_other_punctures_" + n_str, false);

  if (use_puncture >= 0) {
    // Center is determined on the fly during the initial guess
    // to follow the chosen puncture.
    if (use_puncture >= npunct) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl
              << " : punc = " << use_puncture << " > npunct = " << npunct << std::endl;
      exit(EXIT_FAILURE);
    }
  }
  wait_until_punc_are_close = pin->GetOrAddBoolean("fastflow",
                                            "wait_until_punc_are_close_" + n_str, 0);
  use_puncture_massweighted_center = pin->GetOrAddBoolean("fastflow",
                                     "use_puncture_massweighted_center_" + n_str, 0);

  // Timer
  start_time = pin->GetOrAddReal("fastflow", "start_time_" + n_str,
                                                 std::numeric_limits<double>::max());
  stop_time = pin->GetOrAddReal("fastflow", "stop_time_" + n_str, -1.0);

  // Grid and quadrature weights.
  gl_grid = new GaussLegendreGrid(pmbp, ntheta, 1.0); // unit-sphere
  nangles = gl_grid->nangles;

  // Points for spherical harmonics l >= 1.
  lmpoints = lmax1 * lmax1;

  // Reallocate for the coefficients.
  Kokkos::realloc(a0, lmax1);
  Kokkos::realloc(ac, lmpoints);
  Kokkos::realloc(as, lmpoints);

  // Snapshot for consumers. A serialized shape may seed only the next flow iteration:
  // ah_surf_valid stays false until this process converges and passes every current
  // consumer gate in SnapshotSurface.
  Kokkos::realloc(a0_surf, lmax1);
  Kokkos::realloc(ac_surf, lmpoints);
  Kokkos::realloc(as_surf, lmpoints);
  if (persist_surface_shape && !pin->DoesParameterExist(
      "fastflow", "search_state_valid_" + n_str) && pin->GetOrAddBoolean(
      "fastflow", "surface_state_valid_" + n_str, false)) {
    if (pin->GetOrAddInteger("fastflow", "surface_state_lmax_" + n_str, lmax) != lmax) {
      throw std::runtime_error("Warm-surface lmax differs from current finder");
    }
    for (int l = 0; l < lmax1; ++l) {
      a0_surf.h_view(l) = pin->GetReal(
          "fastflow", "surface_state_a0_" + n_str + "_" + std::to_string(l));
    }
    for (int lm = 0; lm < lmpoints; ++lm) {
      ac_surf.h_view(lm) = pin->GetReal(
          "fastflow", "surface_state_ac_" + n_str + "_" + std::to_string(lm));
      as_surf.h_view(lm) = pin->GetReal(
          "fastflow", "surface_state_as_" + n_str + "_" + std::to_string(lm));
    }
    a0_surf.template modify<HostMemSpace>();
    a0_surf.template sync<DevExeSpace>();
    ac_surf.template modify<HostMemSpace>();
    ac_surf.template sync<DevExeSpace>();
    as_surf.template modify<HostMemSpace>();
    as_surf.template sync<DevExeSpace>();
    restart_surface_guess_valid = true;
  }
  // Restore a provisional seed separately from consumer publication. Legacy accepted
  // shapes remain supported as guesses, never as measurements in a new process.
  Kokkos::realloc(a0_search, lmax1);
  Kokkos::realloc(ac_search, lmpoints);
  Kokkos::realloc(as_search, lmpoints);
  const bool has_search_record = pin->DoesParameterExist("fastflow", "search_state_valid_" + n_str);
  const bool have_search = persist_surface_shape && pin->GetOrAddBoolean(
      "fastflow", "search_state_valid_" + n_str, false);
  if (have_search && pin->GetOrAddInteger(
      "fastflow", "search_state_lmax_" + n_str, lmax) == lmax) {
    search_surface_valid = true;
    for (int l=0; l<lmax1; ++l) {
      a0_search.h_view(l) = pin->GetReal("fastflow", "search_state_a0_" + n_str
                                        + "_" + std::to_string(l));
      search_surface_valid &= std::isfinite(a0_search.h_view(l));
    }
    for (int lm=0; lm<lmpoints; ++lm) {
      ac_search.h_view(lm) = pin->GetReal("fastflow", "search_state_ac_" + n_str
                                         + "_" + std::to_string(lm));
      as_search.h_view(lm) = pin->GetReal("fastflow", "search_state_as_" + n_str
                                         + "_" + std::to_string(lm));
      search_surface_valid &= std::isfinite(ac_search.h_view(lm))
                           && std::isfinite(as_search.h_view(lm));
    }
    for (int a=0; a<3; ++a) {
      search_center[a] = pin->GetReal("fastflow", "search_state_center_" + n_str
                                      + "_" + std::to_string(a));
      search_surface_valid &= std::isfinite(search_center[a]);
    }
    search_surface_valid &= a0_search.h_view(0) > 0.0;
  } else if (!has_search_record && restart_surface_guess_valid) {
    Kokkos::deep_copy(a0_search.h_view, a0_surf.h_view);
    Kokkos::deep_copy(ac_search.h_view, ac_surf.h_view);
    Kokkos::deep_copy(as_search.h_view, as_surf.h_view);
    search_surface_valid = a0_search.h_view(0) > 0.0;
    for (int l=0; l<lmax1; ++l) search_surface_valid &= std::isfinite(a0_search.h_view(l));
    for (int l=0; l<lmpoints; ++l) search_surface_valid &=
        std::isfinite(ac_search.h_view(l)) && std::isfinite(as_search.h_view(l));
    for (int a=0; a<3; ++a) search_center[a] = center[a];
  }
  ever_published = pin->GetOrAddBoolean("fastflow", "ever_published_" + n_str, false);
  ah_surf_valid = false;
  ah_surf_center[0] = ah_surf_center[1] = ah_surf_center[2] = 0.0;
  ah_surf_rmin = -1.0;
  ah_surf_rmax = -1.0;
  ah_surf_rmin_limit = pin->GetOrAddReal("fastflow", "consumer_rmin_" + n_str, 0.0);
  ah_surf_rmin_cells = pin->GetOrAddReal("fastflow", "consumer_rmin_cells_" + n_str,
                                        0.0);
  ah_surf_local_dx = std::numeric_limits<Real>::infinity();
  ah_surf_rmax_limit = pin->GetOrAddReal("fastflow", "consumer_rmax_" + n_str,
                                        std::numeric_limits<Real>::max());
  ah_surf_hrel_limit = pin->GetOrAddReal("fastflow", "consumer_hrel_" + n_str,
                                        std::numeric_limits<Real>::max());
  ah_surf_persist = pin->GetOrAddInteger("fastflow", "consumer_persist_" + n_str, 1);
  ah_surf_capability_mode = pin->GetOrAddBoolean(
      "fastflow", "consumer_capability_mode_" + n_str, false);
  ah_surf_capability_rmax = pin->GetOrAddReal(
      "fastflow", "capability_rmax_" + n_str, std::numeric_limits<Real>::max());
  ah_surf_capability_center_jump = pin->GetOrAddReal(
      "fastflow", "capability_center_jump_" + n_str,
      std::numeric_limits<Real>::max());
  if (ah_surf_rmin_limit < 0.0 || ah_surf_rmin_cells < 0.0
      || ah_surf_rmax_limit <= ah_surf_rmin_limit
      || ah_surf_hrel_limit <= 0.0 || ah_surf_persist < 1) {
    std::cout << "### FATAL ERROR: fastflow consumer gate for horizon " << nh
              << " requires 0 <= consumer_rmin < consumer_rmax, "
              << "consumer_rmin_cells >= 0, consumer_hrel > 0, and "
              << "consumer_persist >= 1" << std::endl;
    exit(EXIT_FAILURE);
  }
  if (ah_surf_capability_rmax <= 0.0 || ah_surf_capability_center_jump <= 0.0) {
    std::cout << "### FATAL ERROR: fastflow capability gate for horizon " << nh
              << " requires capability_rmax > 0 and capability_center_jump > 0"
              << std::endl;
    exit(EXIT_FAILURE);
  }
  ah_surf_capability_have_center = false;
  ah_surf_capability_last_center[0] = 0.0;
  ah_surf_capability_last_center[1] = 0.0;
  ah_surf_capability_last_center[2] = 0.0;
  ah_surf_candidate_streak = 0;
  ah_surf_warned = false;
  ah_surf_geometry_warned = false;

  // Optional protection-only raw snapshot.  It is deliberately independent of the
  // trusted snapshot above and is never restored from a restart parameter dump.
  ah_raw_surf_enabled = pin->GetOrAddBoolean("fastflow",
                                             "protection_raw_snapshot_" + n_str, false);
  Kokkos::realloc(a0_raw_surf, lmax1);
  Kokkos::realloc(ac_raw_surf, lmpoints);
  Kokkos::realloc(as_raw_surf, lmpoints);
  ah_raw_surf_valid = false;
  ah_raw_surf_reported = false;
  ah_raw_surf_warned = false;
  ah_raw_surf_center[0] = ah_raw_surf_center[1] = ah_raw_surf_center[2] = 0.0;
  ah_raw_surf_rmin = ah_raw_surf_rmax = -1.0;
  ah_raw_surf_time = -1.0;
  ah_raw_surf_area = ah_raw_surf_hrel = std::numeric_limits<Real>::quiet_NaN();
  ah_raw_surf_cycle = -1;

  // Reallocate for the spherical harmonics.
  // The spherical grid is the same for all surfaces.
  Kokkos::realloc(Y0, nangles, lmax1);
  Kokkos::realloc(Yc, nangles, lmpoints);
  Kokkos::realloc(Ys, nangles, lmpoints);

  Kokkos::realloc(dY0dth, nangles, lmax1);
  Kokkos::realloc(dYcdth, nangles, lmpoints);
  Kokkos::realloc(dYsdth, nangles, lmpoints);
  Kokkos::realloc(dYcdph, nangles, lmpoints);
  Kokkos::realloc(dYsdph, nangles, lmpoints);

  Kokkos::realloc(dY0dth2, nangles, lmax1);
  Kokkos::realloc(dYcdth2, nangles, lmpoints);
  Kokkos::realloc(dYcdthdph, nangles, lmpoints);
  Kokkos::realloc(dYsdth2, nangles, lmpoints);
  Kokkos::realloc(dYsdthdph, nangles, lmpoints);
  Kokkos::realloc(dYcdph2, nangles, lmpoints);
  Kokkos::realloc(dYsdph2, nangles, lmpoints);

  ComputeSphericalHarmonics();

  // Fields on the sphere.
  Kokkos::realloc(rr, nangles);
  Kokkos::realloc(rr_dth, nangles);
  Kokkos::realloc(rr_dph, nangles);

  // Allocate the arrays holding the interpolated values.
  Kokkos::realloc(g_interp, (NSPMETRIC), nangles);
  Kokkos::realloc(K_interp, (NEXCURV), nangles);
  Kokkos::realloc(dg_interp, (NDRVSSPMETRIC), nangles);

  // The number of meshblocks on this rank (nmb_thispack) can change at runtime
  // with adaptive mesh refinement and load balancing (e.g. a boosted puncture
  // dragging the refined region across ranks). To prevent this allocate more
  // memory based in the max. nmb. of MBs per rank from startup.
  auto &indcs = pmbp->pmesh->mb_indcs;
  int nmb = std::max((pmbp->nmb_thispack), (pmbp->pmesh->nmb_maxperrank));
  int ncells1 = indcs.nx1 + 2 * (indcs.ng);
  int ncells2 = indcs.nx2 + 2 * (indcs.ng);
  int ncells3 = indcs.nx3 + 2 * (indcs.ng);
  Kokkos::realloc(dg, nmb, (NDRVSSPMETRIC), ncells3, ncells2, ncells1);

  // Array computed in surface integrals.
  Kokkos::realloc(rho, nangles);

  // Flag points existing on this mesh.
  Kokkos::realloc(havepoint, nangles);

  // Initialize horizon properties to NAN.
  for (int v = 0; v < hnvar; ++v) {
    ah_prop[v] = NAN;
  }

  // Prepare output
  ofname_summary = pin->GetString("job", "basename") + ".";
  ofname_summary += pin->GetOrAddString("fastflow", "horizon_file_summary_" + n_str,
                                                          "horizon_summary_" + n_str);
  ofname_summary += ".txt";

  ofname_shape = pin->GetString("job", "basename") + ".";
  ofname_shape += pin->GetOrAddString("fastflow", "horizon_file_shape_" + n_str,
                                                            "horizon_shape_" + n_str);
  ofname_shape += ".txt";

  if (verbose) {
    ofname_verbose = pin->GetString("job", "basename") + ".";
    ofname_verbose += pin->GetOrAddString("fastflow", "horizon_verbose_" + n_str,
                                                          "horizon_verbose_" + n_str);
    ofname_verbose += ".txt";
  }

  if (output_ylm) {
    ofname_ylm = pin->GetString("job", "basename") + ".";
    ofname_ylm += pin->GetOrAddString("fastflow", "horizon_ylm_" + n_str,
                                                              "horizon_ylm_" + n_str);
    ofname_ylm += ".txt";
  }

  if (output_grid) {
    ofname_grid = pin->GetString("job", "basename") + ".";
    ofname_grid += pin->GetOrAddString("fastflow", "horizon_grid_" + n_str,
                                                             "horizon_grid_" + n_str);
    ofname_grid += ".txt";
  }
  ofname_consumer = pin->GetString("job", "basename") + ".";
  ofname_consumer += pin->GetOrAddString("fastflow", "horizon_consumer_" + n_str,
                                        "horizon_consumer_" + n_str);
  ofname_consumer += ".csv";

  #if MPI_PARALLEL_ENABLED
    ioproc = (root == global_variable::my_rank);
  #else
    ioproc = true;
  #endif

  if (ioproc) {
    const std::string event_name = pin->GetString("job", "basename")
                                  + ".ah_events_" + n_str + ".csv";
    const bool new_events = access(event_name.c_str(), F_OK) != 0;
    pofile_events = fopen(event_name.c_str(), "a");
    if (!pofile_events) throw std::runtime_error("Cannot open " + event_name);
    if (new_events) fprintf(pofile_events,
        "cycle,legacy_time,state_cycle,state_time,horizon,reason,converged,published,"
        "seed_valid,streak,failed_searches,x,y,z,area,mass,spin,Jx,Jy,Jz,Px,Py,Pz,"
        "hrel,hrms,rmin,rmean,lmax,coefficients_a0_ac_as\n");
    // Summary file
    bool new_file = true;
    if (access(ofname_summary.c_str(), F_OK) == 0) {
      new_file = false;
    }
    pofile_summary = fopen(ofname_summary.c_str(), "a");
    if (NULL == pofile_summary) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
            << std::endl
            << "Could not open file '" << pofile_summary << "' for writing!" << std::endl;
      exit(EXIT_FAILURE);
    }
    if (new_file) {
      fprintf(pofile_summary, "# 1:iter 2:time 3:mass 4:Sx 5:Sy 6:Sz 7:S 8:area "
                               "9:hrms 10:hmean 11:meanradius 12:minradius "
                               "13:Mirr 14:chi 15:Px 16:Py 17:Pz 18:P "
                               "19:center_x 20:center_y 21:center_z\n");
      fflush(pofile_summary);
    }
    bool new_consumer_file = (access(ofname_consumer.c_str(), F_OK) != 0);
    pofile_consumer = fopen(ofname_consumer.c_str(), "a");
    if (NULL == pofile_consumer) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Could not open file '" << ofname_consumer
                << "' for writing!" << std::endl;
      exit(EXIT_FAILURE);
    }
    if (new_consumer_file) {
      fprintf(pofile_consumer,
          "cycle,time,capability_mode,center_x,center_y,center_z,rmin,rmax,area,hrel,"
          "local_dx,rmin_cells,quality_geometry_ok,quality_streak,quality_persist_ok,"
          "capability_finite_positive,capability_on_grid,capability_center_jump_ok,"
          "capability_geometry_ok,association_ok,published_this_candidate\n");
      fflush(pofile_consumer);
    }

    if (output_grid) {
      pofile_grid = fopen(ofname_grid.c_str(), "w");
      if (NULL == pofile_grid) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
            << std::endl
            << "Could not open file '" << pofile_grid << "' for writing!" << std::endl;
        exit(EXIT_FAILURE);
      }

      // Header
      fprintf(pofile_grid, "# 1:Theta\t2:Phi\t3:Weight\n");

      // Print grid to the output file.
      for (int p = 0; p < nangles; ++p) {
        const Real theta = gl_grid->polar_pos.h_view(p,0);
        const Real phi   = gl_grid->polar_pos.h_view(p,1);
        const Real weight = gl_grid->int_weights.h_view(p);
        fprintf(pofile_grid, "%.15e %.15e %.15e\n", theta, phi, weight);
      }
      fclose(pofile_grid);
    }

    if (output_ylm) {
      pofile_ylm = fopen(ofname_ylm.c_str(), "w");
      if (NULL == pofile_ylm) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
          << std::endl
          << "Could not open file '" << pofile_ylm << "' for writing!" << std::endl;
        exit(EXIT_FAILURE);
      }

      // Header
      fprintf(pofile_ylm, "# 1:Theta\t2:Phi\t3:l\t4:m\t5:Y0\t6:Yc\t7:Ys\t8:dY0dth\t"
                   "9:dYcdth\t10:dYsdth\t11:dYcdphi\t12:dYsdphi\t13:dY0dth2\t"
                   "14:dYcdth2\t15:dYsdth2\t16:dYcdph2\t17:dYsdph2\t18:dYcdthdphi\t"
                   "19:dYsdthdphi\n");

      for (int l = 0; l <= lmax; ++l) {
        for (int m = 0; m <= l; ++m) {
          for (int p = 0; p < nangles; ++p) {
            const Real theta = gl_grid->polar_pos.h_view(p,0);
            const Real phi   = gl_grid->polar_pos.h_view(p,1);

            if (m == 0) {
              fprintf(pofile_ylm, "%.15e %.15e %d %d %.15e %.15e %.15e %.15e %.15e %.15e"
                                "%.15e %.15e %.15e %.15e %.15e %.15e %.15e %.15e %.15e\n",
                      theta, phi, l, m, Y0.h_view(p,l), 0.0, 0.0,
                      dY0dth.h_view(p,l), 0.0, 0.0, 0.0, 0.0,
                      dY0dth2.h_view(p,l), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            } else {
              const int l1 = lmindex(l,m,lmax);
              fprintf(pofile_ylm, "%.15e %.15e %d %d %.15e %.15e %.15e %.15e %.15e %.15e"
                                "%.15e %.15e %.15e %.15e %.15e %.15e %.15e %.15e %.15e\n",
                      theta, phi, l, m,
                      0.0,
                      Yc.h_view(p,l1),
                      Ys.h_view(p,l1),
                      0.0,
                      dYcdth.h_view(p,l1),
                      dYsdth.h_view(p,l1),
                      dYcdph.h_view(p,l1),
                      dYsdph.h_view(p,l1),
                      0.0,
                      dYcdth2.h_view(p,l1),
                      dYsdth2.h_view(p,l1),
                      dYcdph2.h_view(p,l1),
                      dYsdph2.h_view(p,l1),
                      dYcdthdph.h_view(p,l1),
                      dYsdthdph.h_view(p,l1)
                      );
            }
          }
        }
      }
      fclose(pofile_ylm);
    }

    if (verbose) {
      pofile_verbose = fopen(ofname_verbose.c_str(), "a");
      if (NULL == pofile_verbose) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
            << std::endl
            << "Could not open file '" << pofile_verbose << "' for writing!" << std::endl;
        exit(EXIT_FAILURE);
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::FastFlow()
//! \brief Destructor for FastFlow class
FastFlow::~FastFlow() {
  // Delete Gauss-Legendre grid
  delete gl_grid;

  // Close files
  if (ioproc) {
    fclose(pofile_summary);
    fclose(pofile_consumer);
    if (pofile_events) fclose(pofile_events);
    if (verbose) {
      fclose(pofile_verbose);
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::Write(int iter, Real time)
//! \brief Output summary and shape file, for each horizon.
void FastFlow::Write(int iter, Real time) {
  if (ioproc) {
    if ((time < start_time) || (time > stop_time)) return;
    if (wait_until_punc_are_close && !(PuncAreClose())) return;

    // Summary file
    fprintf(pofile_summary, "%d %g ", iter, time);
    fprintf(pofile_summary, "%.15e %.15e %.15e %.15e %.15e %.15e %.15e %.15e %.15e %.15e",
        ah_prop[hmass],
        ah_prop[hSx],
        ah_prop[hSy],
        ah_prop[hSz],
        ah_prop[hS],
        ah_prop[harea],
        ah_prop[hhrms],
        ah_prop[hhmean],
        ah_prop[hmeanradius],
        ah_prop[hminradius]);
    fprintf(pofile_summary, " %.15e %.15e %.15e %.15e %.15e %.15e %.15e %.15e %.15e",
        ah_prop[hmirr], ah_prop[hchi], ah_prop[hPx], ah_prop[hPy], ah_prop[hPz],
        ah_prop[hP], center[0], center[1], center[2]);
    fprintf(pofile_summary, "\n");
    fflush(pofile_summary);

    if (ah_found) {
      // Shape file (coefficients).
      pofile_shape = fopen(ofname_shape.c_str(), "a");
      if (NULL == pofile_shape) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
            << std::endl
            << "Could not open file '" << pofile_shape << "' for writing!" << std::endl;
        exit(EXIT_FAILURE);
      }
      fprintf(pofile_shape, "# iter = %d, Time = %g\n",iter,time);
      for (int l = 0; l <= lmax; l++) {
        fprintf(pofile_shape,"%e ", a0.h_view(l));

        for (int m = 1; m <= l; m++) {
          int l1 = lmindex(l,m,lmax);
          fprintf(pofile_shape,"%e ",ac.h_view(l1));
          fprintf(pofile_shape,"%e ",as.h_view(l1));
        }
      }
      fprintf(pofile_shape,"\n");
      fclose(pofile_shape);
    }
  }

  // This is needed on all ranks.
  if (ah_found && (time_first_found < 0)) {
    std::string parname {"time_first_found_" + std::to_string(nh)};
    time_first_found = time;
    pin->SetReal("fastflow", parname, time_first_found);
  }
}

//----------------------------------------------------------------------------------------
//! \fn Real FastFlow::LocalCellWidthAtCenter()
//! \brief Return the current leaf-cell width at this finder's center.
//!
//! The minimum-radius consumer gate must follow a moving finder through AMR rather than
//! assuming a single global dx.  MeshBlocks are leaf blocks, so the half-open containment
//! test selects the block that currently owns the center.  Taking the minimum over ranks
//! also handles an exactly shared boundary conservatively.  The maximum directional width
//! is returned so a radius quoted in cells is resolved in every direction.
Real FastFlow::LocalCellWidthAtCenter() {
  Real local_dx = std::numeric_limits<Real>::infinity();
  auto &size = pmbp->pmb->mb_size;
  for (int m = 0; m < pmbp->nmb_thispack; ++m) {
    const RegionSize &sz = size.h_view(m);
    if (center[0] >= sz.x1min && center[0] < sz.x1max
        && center[1] >= sz.x2min && center[1] < sz.x2max
        && center[2] >= sz.x3min && center[2] < sz.x3max) {
      local_dx = std::min(local_dx, std::max(sz.dx1, std::max(sz.dx2, sz.dx3)));
    }
  }
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &local_dx, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
#endif
  return local_dx;
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::Find(int iter, Real time)
//! \brief Search for the horizons
void FastFlow::Find(int iter, Real time) {
  published_this_search = false;
  last_search_cycle = pmbp->pmesh->ncycle;
  last_search_time = time;
  search_reason = "inactive";
  if ((time < start_time) || (time > stop_time)) return;
  if (wait_until_punc_are_close && !(PuncAreClose())) return;
  for (auto &v : ah_prop) v = std::numeric_limits<Real>::quiet_NaN();
  search_reason = "iteration_limit";
  if (verbose && ioproc) {
    fprintf(pofile_verbose, "time=%.4f, cycle=%d\n", time, iter);
  }

  InitialGuess();
  FastFlowLoop();

  if (ah_found) {
    Real candidate_rmax = 0.0;
    auto &rr_ = rr;
    Kokkos::parallel_reduce("FastFlow_consumer_rmax",
    Kokkos::RangePolicy<>(DevExeSpace(), 0, nangles),
    KOKKOS_LAMBDA(const int &p, Real &lmax_r) {
      lmax_r = Kokkos::max(lmax_r, rr_(p));
    }, Kokkos::Max<Real>(candidate_rmax));
    const Real candidate_area = ah_prop[harea];
    const Real candidate_hrel = Kokkos::fabs(ah_prop[hhmean]) / candidate_area;
    bool association_ok = true;
    if (consumer_exclude_other_punctures && use_puncture >= 0) {
      for (int p = 0; p < npunct; ++p) {
        if (p == use_puncture) continue;
        Real d2 = 0.0;
        for (int a = 0; a < 3; ++a) {
          d2 += SQR(center[a] - pmbp->pz4c->ptracker[p]->GetPos(a));
        }
        if (!Kokkos::isfinite(d2) || Kokkos::sqrt(d2) <= candidate_rmax) {
          association_ok = false;
        }
      }
    }

    // The protection-only snapshot intentionally has weaker admission criteria than
    // publication: finite positive radii, fully on-grid geometry, and the existing
    // absurd maximum-radius guard only.  SnapshotRawSurface performs the on-grid test.
    const bool raw_geometry_ok = Kokkos::isfinite(rr_min)
                              && Kokkos::isfinite(candidate_rmax)
                              && rr_min > 0.0 && candidate_rmax >= rr_min
                              && candidate_rmax <= ah_surf_rmax_limit;
    if (ah_raw_surf_enabled && raw_geometry_ok) {
      SnapshotRawSurface(pmbp->pmesh->ncycle, time, candidate_rmax);
    }

    ah_surf_local_dx = LocalCellWidthAtCenter();
    const bool local_dx_ok = (ah_surf_rmin_cells == 0.0)
                          || (Kokkos::isfinite(ah_surf_local_dx)
                              && ah_surf_local_dx > 0.0);
    const Real resolved_rmin = local_dx_ok
        ? std::max(ah_surf_rmin_limit, ah_surf_rmin_cells*ah_surf_local_dx)
        : std::numeric_limits<Real>::infinity();
    const bool quality_geometry_ok = Kokkos::isfinite(rr_min)
                          && Kokkos::isfinite(candidate_rmax)
                          && Kokkos::isfinite(candidate_area)
                          && Kokkos::isfinite(candidate_hrel)
                          && local_dx_ok && rr_min > 0.0 && rr_min >= resolved_rmin
                          && candidate_rmax <= ah_surf_rmax_limit
                          && candidate_area > 0.0 && candidate_hrel <= ah_surf_hrel_limit
                          && association_ok;
    if (quality_geometry_ok) {
      ++ah_surf_candidate_streak;
    } else {
      ah_surf_candidate_streak = 0;
    }
    const bool quality_persist_ok = ah_surf_candidate_streak >= ah_surf_persist;
    // Catastrophic-only capability gate. This intentionally does NOT depend on the
    // minimum radius in cells, normalized expansion, or persistence values above. All
    // angular radii must nevertheless be finite and positive; checking every collocation
    // point avoids relying on NaN-sensitive min/max reduction semantics.
    int capability_bad_radius = 0;
    auto &rr_cap = rr;
    Kokkos::parallel_reduce("FastFlow_capability_finite_positive",
    Kokkos::RangePolicy<>(DevExeSpace(), 0, nangles),
    KOKKOS_LAMBDA(const int &p, int &lsum) {
      if (!Kokkos::isfinite(rr_cap(p)) || !(rr_cap(p) > 0.0)) {++lsum;}
    }, capability_bad_radius);
    const bool capability_finite_positive = capability_bad_radius == 0
        && Kokkos::isfinite(rr_min) && Kokkos::isfinite(candidate_rmax)
        && Kokkos::isfinite(candidate_area) && candidate_area > 0.0
        && Kokkos::isfinite(center[0]) && Kokkos::isfinite(center[1])
        && Kokkos::isfinite(center[2]) && candidate_rmax >= rr_min;
    int capability_noff = 0;
    const bool capability_on_grid = CurrentSurfaceOnGrid(capability_noff);
    Real center_jump = 0.0;
    if (ah_surf_capability_have_center) {
      for (int a = 0; a < 3; ++a) {
        center_jump += SQR(center[a] - ah_surf_capability_last_center[a]);
      }
      center_jump = Kokkos::sqrt(center_jump);
    }
    const bool capability_center_jump_ok = !ah_surf_capability_have_center
        || (Kokkos::isfinite(center_jump)
            && center_jump <= ah_surf_capability_center_jump);
    const bool capability_geometry_ok = capability_finite_positive
        && capability_on_grid && capability_center_jump_ok
        && candidate_rmax <= ah_surf_capability_rmax && association_ok;

    // Retain an instantaneous QUALITY-passing, wholly on-grid guess independently
    // of whether the required consecutive publication streak has completed.
    if (quality_geometry_ok && capability_on_grid) { CacheSearchGuess(); }

    bool published_this_candidate = false;
    if (ah_surf_capability_mode) {
      if (capability_geometry_ok) {
        published_this_candidate = SnapshotSurface();
        if (published_this_candidate) {
          ah_surf_capability_have_center = true;
          for (int a = 0; a < 3; ++a) {
            ah_surf_capability_last_center[a] = center[a];
          }
        }
      } else {
        // A catastrophically implausible convergence must not seed the next search.
        last_a0 = -1.0;
      }
    } else if (quality_persist_ok) {
      published_this_candidate = SnapshotSurface();
    } else {
      // In strict mode, a convergence that is unsafe for consumers must not seed the next
      // search. Retain ah_found through Write() for diagnosis, but reset the next guess.
      if (!quality_geometry_ok || !capability_on_grid) { last_a0 = -1.0; }
      if (ioproc && !ah_surf_geometry_warned && !quality_geometry_ok) {
        ah_surf_geometry_warned = true;
        std::cout << "### WARNING: horizon " << nh
                  << " not published to consumers: candidate radius range ["
                  << rr_min << "," << candidate_rmax << "], area=" << candidate_area
                  << ", |<H>|/area=" << candidate_hrel << ", local dx="
                  << ah_surf_local_dx << " violates rmin >= max("
                  << ah_surf_rmin_limit << ", " << ah_surf_rmin_cells
                  << " local cells) = " << resolved_rmin << ", rmax <= "
                  << ah_surf_rmax_limit
                  << ", area > 0, |<H>|/area <= " << ah_surf_hrel_limit
                  << ", and association_ok=" << static_cast<int>(association_ok) << "."
                  << std::endl;
      }
    }

    published_this_search = published_this_candidate;
    search_reason = published_this_search ? "accepted" :
        (!capability_finite_positive ? "invalid_geometry" :
         !capability_on_grid ? "off_grid" :
         !association_ok ? "association" :
         !local_dx_ok || rr_min < resolved_rmin ? "underresolved" :
         candidate_rmax > ah_surf_rmax_limit ? "radius_bound" :
         candidate_hrel > ah_surf_hrel_limit ? "residual" :
         !quality_persist_ok ? "pending_persistence" : "publication_failed");
    if (ioproc) {
      const Real rmin_cells = (Kokkos::isfinite(ah_surf_local_dx)
                               && ah_surf_local_dx > 0.0)
          ? rr_min/ah_surf_local_dx : std::numeric_limits<Real>::quiet_NaN();
      fprintf(pofile_consumer,
          "%d,%.17g,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,"
          "%.17g,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
          pmbp->pmesh->ncycle, time, static_cast<int>(ah_surf_capability_mode),
          center[0], center[1], center[2], rr_min, candidate_rmax, candidate_area,
          candidate_hrel, ah_surf_local_dx, rmin_cells,
          static_cast<int>(quality_geometry_ok), ah_surf_candidate_streak,
          static_cast<int>(quality_persist_ok),
          static_cast<int>(capability_finite_positive),
          static_cast<int>(capability_on_grid),
          static_cast<int>(capability_center_jump_ok),
          static_cast<int>(capability_geometry_ok),
          static_cast<int>(association_ok),
          static_cast<int>(published_this_candidate));
      fflush(pofile_consumer);
    }
  } else {
    ah_surf_candidate_streak = 0;
    // A failed attempt does not erase Vista's last quality-passing warm guess.
  }
  if (published_this_search) {
    ever_published = true;
    unpublished_searches = 0;
    pin->SetBoolean("fastflow", "ever_published_" + std::to_string(nh), true);
  } else if (ever_published) {
    ++unpublished_searches;
  }
  WriteSearchEvent(time);

  // Retain `last_a0` in restart: this serves as primary ini. guess.
  if (ah_found) {
    std::string parname;
    parname = "last_a0_" + std::to_string(nh); // nh: horizon index

    pin->SetReal("fastflow", parname, last_a0);

    parname = "ah_found_a0_" + std::to_string(nh);
    pin->SetBoolean("fastflow", parname, ah_found);
  }
  WriteDiagnostic(time + pmbp->pmesh->dt,
                  pmbp->pmesh->ncycle + (pmbp->pmesh->dt > 0.0));
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::InitialGuess()
//! \brief Initial guess for spectral coefs of horizon n
namespace {
int InvalidSeedRadii(DvceArray1D<Real> radii, int count) {
  int bad = 0;
  Kokkos::parallel_reduce("FastFlow_seed_check", Kokkos::RangePolicy<DevExeSpace>(0,count),
    KOKKOS_LAMBDA(int i, int &n) {
      if (!Kokkos::isfinite(radii(i)) || radii(i)<=0.0) ++n;
    }, bad);
  return bad;
}
}

void FastFlow::InitialGuess() {
  // Reset Coefficients to Zero
  Kokkos::deep_copy(a0.h_view, 0.0);
  Kokkos::deep_copy(ac.h_view, 0.0);
  Kokkos::deep_copy(as.h_view, 0.0);

  if (use_puncture >= 0) {
    // Update the center to the puncture position
    center[0] = pmbp->pz4c->ptracker[use_puncture]->GetPos(0);
    center[1] = pmbp->pz4c->ptracker[use_puncture]->GetPos(1);
    center[2] = pmbp->pz4c->ptracker[use_puncture]->GetPos(2);

    // A published or restart-serialized surface is stronger than a spherical guess:
    // retain all l,m coefficients while translating the expansion origin with the
    // tracker. A restart copy remains only a guess; ah_surf_valid stays false until a
    // new surface passes the current publication gates.
    if (LoadSearchGuess()) { return; }

    // Update a0
    // For single BH in isotropic coordinates: horizon radius=m/2
    // but make sure it can surround all punctures comfortably, i.e.
    // make radius a bit larger than half the distance between any of the punctures
    Real largedist = PuncMaxDistance(use_puncture);
    Real mass = pmbp->pz4c->ptracker[use_puncture]->GetMass();
    if (ah_found && last_a0 > 0) {
      a0.h_view(0) = last_a0 * expand_guess;
    } else {
      a0.h_view(0) = Kokkos::fmax(0.5 * mass, Kokkos::fmin(mass, 0.5 * largedist));
      a0.h_view(0) *= Kokkos::sqrt(4.0 * M_PI);
    }

    // Sync to device
    a0.template modify<HostMemSpace>();
    a0.template sync<DevExeSpace>();
    ac.template modify<HostMemSpace>();
    ac.template sync<DevExeSpace>();
    as.template modify<HostMemSpace>();
    as.template sync<DevExeSpace>();
    return;
  }

  if (use_puncture_massweighted_center) {
    // Update the center based on the mass-weighted distance
    Real pos[3];
    PuncWeightedMassCentralPoint(&pos[0], &pos[1], &pos[2]);
    center[0] = pos[0];
    center[1] = pos[1];
    center[2] = pos[2];
  }

  // Common/fixed-center horizons require precisely the same full-shape reuse as
  // puncture-centered horizons. A translated shape is only a search seed.
  if (!use_puncture_massweighted_center && search_surface_valid) {
    for (int a=0; a<3; ++a) center[a] = search_center[a];
  }
  if (LoadSearchGuess()) { return; }

  // Take a0 either from previous or from input value
  if (ah_found && last_a0 > 0) {
    a0.h_view(0) = last_a0 * expand_guess;
  } else {
    a0.h_view(0) = Kokkos::sqrt(4.0 * M_PI) * initial_radius;
  }
  // Sync to device
  a0.template modify<HostMemSpace>();
  a0.template sync<DevExeSpace>();
  ac.template modify<HostMemSpace>();
  ac.template sync<DevExeSpace>();
  as.template modify<HostMemSpace>();
  as.template sync<DevExeSpace>();
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::MetricDerivatives(Real time)
//! \brief Compute drvts of ADM metric at MB level.
template <int NGHOST>
void FastFlow::MetricDerivatives(Real time) {
  // Check whether derivatives have to be computed
  // if (use_stored_metric_drvts) return;
  if((time < start_time) || (time > stop_time)) return;
  if (wait_until_punc_are_close && !(PuncAreClose())) return;

  // Explicitely capture the variables for the Kokkos kernel.
  auto &adm = pmbp->padm->adm;
  auto &dg_ = dg;
  auto &indcs = pmbp->pmesh->mb_indcs;
  auto &size = pmbp->pmb->mb_size;
  int nmb = pmbp->nmb_thispack;
  int &is = indcs.is; int &ie = indcs.ie;
  int &js = indcs.js; int &je = indcs.je;
  int &ks = indcs.ks; int &ke = indcs.ke;

  par_for("FastFlow_metric_derivatives",DevExeSpace(),0,nmb-1,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    // Grid spacing
    Real idx[] = {1.0 / size.d_view(m).dx1, 1.0 / size.d_view(m).dx2,
                  1.0 / size.d_view(m).dx3};

    // x-derivative
    dg_(m,D1S11,k,j,i) = Dx<NGHOST>(0, idx, adm.g_dd, m, 0, 0, k, j, i);
    dg_(m,D1S12,k,j,i) = Dx<NGHOST>(0, idx, adm.g_dd, m, 0, 1, k, j, i);
    dg_(m,D1S13,k,j,i) = Dx<NGHOST>(0, idx, adm.g_dd, m, 0, 2, k, j, i);
    dg_(m,D1S22,k,j,i) = Dx<NGHOST>(0, idx, adm.g_dd, m, 1, 1, k, j, i);
    dg_(m,D1S23,k,j,i) = Dx<NGHOST>(0, idx, adm.g_dd, m, 1, 2, k, j, i);
    dg_(m,D1S33,k,j,i) = Dx<NGHOST>(0, idx, adm.g_dd, m, 2, 2, k, j, i);

    // y-derivative
    dg_(m,D2S11,k,j,i) = Dx<NGHOST>(1, idx, adm.g_dd, m, 0, 0, k, j, i);
    dg_(m,D2S12,k,j,i) = Dx<NGHOST>(1, idx, adm.g_dd, m, 0, 1, k, j, i);
    dg_(m,D2S13,k,j,i) = Dx<NGHOST>(1, idx, adm.g_dd, m, 0, 2, k, j, i);
    dg_(m,D2S22,k,j,i) = Dx<NGHOST>(1, idx, adm.g_dd, m, 1, 1, k, j, i);
    dg_(m,D2S23,k,j,i) = Dx<NGHOST>(1, idx, adm.g_dd, m, 1, 2, k, j, i);
    dg_(m,D2S33,k,j,i) = Dx<NGHOST>(1, idx, adm.g_dd, m, 2, 2, k, j, i);

    // z-derivative
    dg_(m,D3S11,k,j,i) = Dx<NGHOST>(2, idx, adm.g_dd, m, 0, 0, k, j, i);
    dg_(m,D3S12,k,j,i) = Dx<NGHOST>(2, idx, adm.g_dd, m, 0, 1, k, j, i);
    dg_(m,D3S13,k,j,i) = Dx<NGHOST>(2, idx, adm.g_dd, m, 0, 2, k, j, i);
    dg_(m,D3S22,k,j,i) = Dx<NGHOST>(2, idx, adm.g_dd, m, 1, 1, k, j, i);
    dg_(m,D3S23,k,j,i) = Dx<NGHOST>(2, idx, adm.g_dd, m, 1, 2, k, j, i);
    dg_(m,D3S33,k,j,i) = Dx<NGHOST>(2, idx, adm.g_dd, m, 2, 2, k, j, i);
  });

  return;
}
template void FastFlow::MetricDerivatives<2>(Real time);
template void FastFlow::MetricDerivatives<3>(Real time);
template void FastFlow::MetricDerivatives<4>(Real time);

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::MetricInterp(MeshBlock *pmb)
//! \brief Interpolate metric on the surface n.
//!        Flag here the surface points contained (on this rank).
template <int NGHOST>
void FastFlow::MetricInterp() {
  // In MetricInterp() we'll flag the surface points on this mesh
  // default to 0 (no points).
  Kokkos::deep_copy(havepoint.d_view, 0.0);

  // Set metric interpolated on the surface to 0.0.
  Kokkos::deep_copy(g_interp, 0.0);
  Kokkos::deep_copy(K_interp, 0.0);
  Kokkos::deep_copy(dg_interp, 0.0);

  // Set some necessary variables used
  // for the interpolation.
  int nmb = pmbp->nmb_thispack;
  auto &indcs = pmbp->pmesh->mb_indcs;
  auto &size = pmbp->pmb->mb_size;
  const Real xc = center[0];
  const Real yc = center[1];
  const Real zc = center[2];

  // Explicitely capture the variables for the Kokkos kernel.
  auto &polar_pos = gl_grid->polar_pos;
  auto &u_adm = pmbp->padm->u_adm;
  auto &dg_ = dg;
  auto &gi_ = g_interp;
  auto &Ki_ = K_interp;
  auto &dgi_ = dg_interp;
  auto &havepoint_ = havepoint;
  auto &rr_ = rr;

  // Resolve the host pointers on the
  // ADM indices.
  int gind[NSPMETRIC] = {
    pmbp->padm->I_ADM_GXX,
    pmbp->padm->I_ADM_GXY,
    pmbp->padm->I_ADM_GXZ,
    pmbp->padm->I_ADM_GYY,
    pmbp->padm->I_ADM_GYZ,
    pmbp->padm->I_ADM_GZZ
  };

  int Kind[NEXCURV] = {
    pmbp->padm->I_ADM_KXX,
    pmbp->padm->I_ADM_KXY,
    pmbp->padm->I_ADM_KXZ,
    pmbp->padm->I_ADM_KYY,
    pmbp->padm->I_ADM_KYZ,
    pmbp->padm->I_ADM_KZZ
  };

  par_for("FastFlow_interpolate", DevExeSpace(), 0, nangles-1,
  KOKKOS_LAMBDA(int p) {
    Real theta = polar_pos.d_view(p,0);
    Real phi = polar_pos.d_view(p,1);

    // Global coordinates of the surface.
    Real pos[3];
    Real x = xc + rr_(p) * Kokkos::sin(theta) * Kokkos::cos(phi);
    Real y = yc + rr_(p) * Kokkos::sin(theta) * Kokkos::sin(phi);
    Real z = zc + rr_(p) * Kokkos::cos(theta);
    pos[0] = x;
    pos[1] = y;
    pos[2] = z;

    // Compute interpolation indices and weights (inline).
    auto ind_and_wghts = IndicesAndWeights<NGHOST>(indcs, size, pos, nmb);

    // Set havepoint flag.
    havepoint_.d_view(p) = ind_and_wghts.point_exist;
    if (ind_and_wghts.point_exist) {
      // Metric
      for (int a = 0; a < NSPMETRIC; ++a) {
        gi_(a,p) = InterpolateLagrange<NGHOST>(u_adm, gind[a], indcs, ind_and_wghts);
      }

      // Extrinsic curvature
      for (int b = 0; b < NEXCURV; ++b) {
        Ki_(b,p) = InterpolateLagrange<NGHOST>(u_adm, Kind[b], indcs, ind_and_wghts);
      }

      // Metric derivatives
      for (int c = 0; c < NDRVSSPMETRIC; ++c) {
        dgi_(c,p) = InterpolateLagrange<NGHOST>(dg_, c, indcs, ind_and_wghts);
      }
    }
  });

  // Sync back to host.
  havepoint.template modify<DevExeSpace>();
  havepoint.template sync<HostMemSpace>();
}
template void FastFlow::MetricInterp<2>();
template void FastFlow::MetricInterp<3>();
template void FastFlow::MetricInterp<4>();

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::FastFlowLoop()
//! \brief Fast Flow loop for horizon n.
void FastFlow::FastFlowLoop() {
  ah_found = false;

  Real meanradius = a0.h_view(0) / Kokkos::sqrt(4.0*M_PI);
  Real mass = 0;
  Real mass_prev = 0;
  Real area = 0;
  Real hrms = 0;
  Real hmean = 0;
  Real Sx = 0;
  Real Sy = 0;
  Real Sz = 0;
  Real S = 0;
  Real Px = 0;
  Real Py = 0;
  Real Pz = 0;
  Real P = 0;
  bool failed = false;

  if (verbose && ioproc) {
    fprintf(pofile_verbose, "\nSearching for horizon %d\n", nh);
    fprintf(pofile_verbose, "center = (%f, %f, %f)\n", center[0], center[1], center[2]);
    fprintf(pofile_verbose, "r_mean = %f\n", meanradius);
    fprintf(pofile_verbose, " iter      area            mass         meanradius"
                   "       minradius        hmean            Sx              Sy"
                   "              Sz             S\n");
  }

  for (int k = 0; k < flow_iterations; k++) {
    fastflow_iter = k;

    // Step 1: Compute radius r = a_lm Y_lm.
    RadiiFromSphericalHarmonics();

    // Step 2: Interpolate metric onto the surface.
    auto &indcs = pmbp->pmesh->mb_indcs;
    switch (indcs.ng) {
      case 2: MetricInterp<2>();
              break;
      case 3: MetricInterp<3>();
              break;
      case 4: MetricInterp<4>();
              break;
    }

    // Step 3: Compute the surface integrals.
    SurfaceIntegrals();

    area  = integrals[iarea];
    hrms  = integrals[ihrms]/area;
    hmean = integrals[ihmean];
    Sx = integrals[iSx] / (8 * M_PI);
    Sy = integrals[iSy] / (8 * M_PI);
    Sz = integrals[iSz] / (8 * M_PI);
    S  = Kokkos::sqrt(SQR(Sx) + SQR(Sy) + SQR(Sz));
    Px = integrals[iPx] / (8 * M_PI);
    Py = integrals[iPy] / (8 * M_PI);
    Pz = integrals[iPz] / (8 * M_PI);
    P  = Kokkos::sqrt(SQR(Px) + SQR(Py) + SQR(Pz));

    meanradius = a0.h_view(0) / Kokkos::sqrt(4.0 * M_PI);

    // Step 4: Check that we get a finite result.
    if (!(Kokkos::isfinite(area))) {
      if (verbose && ioproc) {
        fprintf(pofile_verbose, "Failed, Area not finite\n");
        fflush(pofile_verbose);
      }
      search_reason = "nonfinite_area";
      failed = true;
      break;
    }

    if (!(Kokkos::isfinite(hmean))) {
      if (verbose && ioproc) {
        fprintf(pofile_verbose, "Failed, hmean not finite\n");
        fflush(pofile_verbose);
      }
      search_reason = "nonfinite_expansion";
      failed = true;
      break;
    }

    // Irreducible mass
    mass_prev = mass;
    mass = Kokkos::sqrt(area / (16.0 * M_PI));

    if (verbose && ioproc) {
      fprintf(pofile_verbose, "%3d %15.7e %15.7e %15.7e %15.7e %15.7e"
                              " %15.7e %15.7e %15.7e %15.7e\n",
              k, area, mass, meanradius, rr_min, hmean, Sx, Sy, Sz, S);
      fflush(pofile_verbose);
    }

    if (Kokkos::fabs(hmean) > hmean_tol) {
      if (verbose && ioproc) {
        fprintf(pofile_verbose, "Failed, hmean > %f\n", hmean_tol);
        fflush(pofile_verbose);
      }
      search_reason = "expansion_guard";
      failed = true;
      break;
     }

    if (meanradius < 0.) {
      if (verbose && ioproc) {
        fprintf(pofile_verbose, "Failed, meanradius < 0\n");
        fflush(pofile_verbose);
      }
      failed = true;
      break;
    }

    // Check to prevent horizon radius blow up and mass = 0
    if (mass < 1.0e-10) {
      if (verbose && ioproc) {
        fprintf(pofile_verbose, "Failed mass < 1e-10\n");
        fflush(pofile_verbose);
      }
      search_reason = "degenerate_mass";
      failed = true;
      break;
    }

    // End flow when mass difference is small
    if (Kokkos::fabs(mass_prev-mass) < mass_tol && area > 0.0 &&
        Kokkos::fabs(hmean)/area <= ah_surf_hrel_limit) {
      ah_found = true;
      break;
    }

    // Step 5: Find new spectral components.
    UpdateFlowSpectralComponents();
  }

  // Always retain the last numerical candidate for the diagnostic event row.
  ah_prop[harea] = area;
  ah_prop[hhmean] = hmean;
  ah_prop[hhrms] = hrms;
  ah_prop[hminradius] = rr_min;
  ah_prop[hmeanradius] = meanradius;
  if (ah_found) {
    last_a0 = a0.h_view(0);

    ah_prop[harea] = area;
    ah_prop[hcoarea] = integrals[icoarea];
    ah_prop[hhrms] = hrms;
    ah_prop[hhmean] = hmean;
    ah_prop[hmeanradius] = meanradius;
    ah_prop[hminradius] = rr_min;
    ah_prop[hSx] = Sx;
    ah_prop[hSy] = Sy;
    ah_prop[hSz] = Sz;
    ah_prop[hS]  = S;
    ah_prop[hmass] = Kokkos::sqrt( SQR(mass) + 0.25*SQR(S/mass) ); // Christodoulou mass
    ah_prop[hmirr] = mass;
    ah_prop[hchi] = S/SQR(ah_prop[hmass]);
    ah_prop[hPx] = Px;
    ah_prop[hPy] = Py;
    ah_prop[hPz] = Pz;
    ah_prop[hP] = P;
  }

  if (verbose && ioproc) {
    if (ah_found) {
      fprintf(pofile_verbose, "Found horizon %d\n", nh);
      fprintf(pofile_verbose, " mass_irr = %f\n", mass);
      fprintf(pofile_verbose, " meanradius = %f\n", meanradius);
      fprintf(pofile_verbose, " minradius = %f\n", rr_min);
      fprintf(pofile_verbose, " hrms = %f\n", hrms);
      fprintf(pofile_verbose, " hmean = %f\n", hmean);
      fprintf(pofile_verbose, " Sx = %f\n", Sx);
      fprintf(pofile_verbose, " Sy = %f\n", Sy);
      fprintf(pofile_verbose, " Sz = %f\n", Sz);
      fprintf(pofile_verbose, " S  = %f\n", S);
      fprintf(pofile_verbose, " P  = (%f, %f, %f), |P| = %f\n", Px, Py, Pz, P);
    } else if (!failed && !ah_found) {
      fprintf(pofile_verbose, "Failed, reached max iterations %d\n", flow_iterations);
    }
    fflush(pofile_verbose);
  }
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::UpdateFlowSpectralComponents()
//! \brief Find new spectral components with fast-flow.
void FastFlow::UpdateFlowSpectralComponents() {
  const Real alpha = flow_alpha_beta_const;
  const Real beta = 0.5 * flow_alpha_beta_const;
  const Real A = alpha / (lmax * lmax1) + beta;
  const Real B = beta / alpha;

  Real *ABfac = new Real[lmax1];
  Real *spec0 = new Real[lmax1];
  Real *specc = new Real[lmpoints];
  Real *specs = new Real[lmpoints];

  // Step 1: Initialize coefficients.
  for (int l = 0; l <= lmax; l++) {
    spec0[l] = 0;
    ABfac[l] = A / (1.0 + B * l * (l + 1));

    for (int m = 1; m <= l; m++) {
      int l1 = lmindex(l,m,lmax);
      specc[l1] = 0;
      specs[l1] = 0;
    }
  }

  // Step 2: Build the local sums.
  for (int p = 0; p < nangles; p++) {
    if (!havepoint.h_view(p)) continue;

    const Real drho = gl_grid->int_weights.h_view(p) * rho.h_view(p);

    for (int l = 0; l <= lmax; l++) {
      spec0[l] += drho * Y0.h_view(p,l);

      for (int m = 1; m <= l; m++) {
        int l1 = lmindex(l,m,lmax);
        specc[l1] += drho * Yc.h_view(p,l1);
        specs[l1] += drho * Ys.h_view(p,l1);
      }
    }
  }

  // Step 3: Communicate the results across ranks.
  #if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE,spec0,lmax1,   MPI_ATHENA_REAL,MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,specc,lmpoints,MPI_ATHENA_REAL,MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,specs,lmpoints,MPI_ATHENA_REAL,MPI_SUM, MPI_COMM_WORLD);
  #endif

  // Step 4: Update the spectral coefficients.
  for (int l = 0; l <= lmax; l++) {
    a0.h_view(l) -= ABfac[l] * spec0[l];

    for (int m = 1; m <= l; m++) {
      int l1 = lmindex(l,m,lmax);
      ac.h_view(l1) -= ABfac[l] * specc[l1];
      as.h_view(l1) -= ABfac[l] * specs[l1];
    }
  }

  delete[] ABfac;
  delete[] spec0;
  delete[] specc;
  delete[] specs;

  // Sync to back to device.
  a0.template modify<HostMemSpace>();
  a0.template sync<DevExeSpace>();
  ac.template modify<HostMemSpace>();
  ac.template sync<DevExeSpace>();
  as.template modify<HostMemSpace>();
  as.template sync<DevExeSpace>();
}

//----------------------------------------------------------------------------------------
//! \fn bool FastFlow::SnapshotSurface()
//! \brief publish the just-converged surface for consumers, unless part of it is off-grid
//!
//! Called from Find() on a converged flow, where a0/ac/as, `rr` and rr_min are mutually
//! consistent (the convergence test breaks before UpdateFlowSpectralComponents). The
//! surface is rank-replicated -- every rank flows on MPI-reduced integrals -- so this is
//! local.
//!
//! ON-GRID GATE. SurfaceIntegrals accumulates only where havepoint != 0, so a surface
//! reaching past the mesh is accepted on a PARTIAL integral, and the flow can satisfy its
//! |mass_prev - mass| < mass_tol test on it -- seen in a collapsing cluster as a
//! converged "horizon" of mean radius 157 in a domain of half-width 24, with 198 of 200
//! points off the mesh. Excising against that removes matter nowhere near a horizon.
//! FastFlow's own ah_found and summary output are unchanged; only the snapshot refuses.
//! havepoint is per-rank, so reduce with MAX -- SUM would miscount a point claimed by
//! two ranks through their ghost zones.

bool FastFlow::CurrentSurfaceOnGrid(int &noff) {
  Kokkos::deep_copy(havepoint.h_view, havepoint.d_view);
  std::vector<int> hp(nangles);
  for (int q = 0; q < nangles; ++q) {hp[q] = havepoint.h_view(q);}
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, hp.data(), nangles, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
  noff = 0;
  for (int q = 0; q < nangles; ++q) {
    if (hp[q] == 0) {++noff;}
  }
  return (noff == 0);
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::SnapshotRawSurface(int iter, Real time, Real candidate_rmax)
//! \brief retain a plausible raw surface solely for conditional deep-lapse protection

void FastFlow::SnapshotRawSurface(int iter, Real time, Real candidate_rmax) {
  int noff = 0;
  if (!CurrentSurfaceOnGrid(noff)) {
    if (ioproc && !ah_raw_surf_warned) {
      ah_raw_surf_warned = true;
      std::cout << "### WARNING: raw protection surface " << nh << " rejected: "
                << noff << " of " << nangles << " collocation points are off-grid."
                << std::endl;
    }
    return;
  }

  Kokkos::deep_copy(a0_raw_surf.h_view, a0.h_view);
  Kokkos::deep_copy(ac_raw_surf.h_view, ac.h_view);
  Kokkos::deep_copy(as_raw_surf.h_view, as.h_view);
  a0_raw_surf.template modify<HostMemSpace>();
  a0_raw_surf.template sync<DevExeSpace>();
  ac_raw_surf.template modify<HostMemSpace>();
  ac_raw_surf.template sync<DevExeSpace>();
  as_raw_surf.template modify<HostMemSpace>();
  as_raw_surf.template sync<DevExeSpace>();

  ah_raw_surf_center[0] = center[0];
  ah_raw_surf_center[1] = center[1];
  ah_raw_surf_center[2] = center[2];
  ah_raw_surf_rmin = rr_min;
  ah_raw_surf_rmax = candidate_rmax;
  ah_raw_surf_time = time;
  ah_raw_surf_cycle = iter;
  ah_raw_surf_area = ah_prop[harea];
  ah_raw_surf_hrel = Kokkos::fabs(ah_prop[hhmean]) / ah_prop[harea];
  ah_raw_surf_valid = true;

  if (ioproc && !ah_raw_surf_reported) {
    ah_raw_surf_reported = true;
    std::cout << "raw protection surface " << nh << " qualified at cycle=" << iter
              << " time=" << time << " center=(" << center[0] << "," << center[1]
              << "," << center[2] << ") radius=[" << rr_min << ","
              << candidate_rmax << "] area=" << ah_raw_surf_area
              << " |<H>|/area=" << ah_raw_surf_hrel
              << " (not published by this trigger)" << std::endl;
  }
}

bool FastFlow::SnapshotSurface() {
  int noff = 0;
  CurrentSurfaceOnGrid(noff);
  if (noff > 0) {
    ah_surf_candidate_streak = 0;
    if (ioproc && !ah_surf_warned) {
      ah_surf_warned = true;
      std::cout << "### WARNING: horizon " << nh << " not published to consumers: "
                << noff
                << " of " << nangles << " collocation points are off the mesh, so the "
                << "surface integrals that accepted it were partial." << std::endl;
    }
    return false;   // keep the previous valid snapshot, if any
  }

  Kokkos::deep_copy(a0_surf.h_view, a0.h_view);
  Kokkos::deep_copy(ac_surf.h_view, ac.h_view);
  Kokkos::deep_copy(as_surf.h_view, as.h_view);
  a0_surf.template modify<HostMemSpace>();
  a0_surf.template sync<DevExeSpace>();
  ac_surf.template modify<HostMemSpace>();
  ac_surf.template sync<DevExeSpace>();
  as_surf.template modify<HostMemSpace>();
  as_surf.template sync<DevExeSpace>();

  // Angular extrema of the accepted surface, for the consumer's inside/outside bracket.
  Real rmin = std::numeric_limits<Real>::infinity();
  Real rmax = -std::numeric_limits<Real>::infinity();
  auto &rr_ = rr;
  Kokkos::parallel_reduce("FastFlow_snapshot_extrema",
  Kokkos::RangePolicy<>(DevExeSpace(), 0, nangles),
  KOKKOS_LAMBDA(const int &p, Real &lmin, Real &lmax_r) {
    lmin = Kokkos::min(lmin, rr_(p));
    lmax_r = Kokkos::max(lmax_r, rr_(p));
  }, Kokkos::Min<Real>(rmin), Kokkos::Max<Real>(rmax));

  ah_surf_rmin = rmin;
  ah_surf_rmax = rmax;
  ah_surf_center[0] = center[0];
  ah_surf_center[1] = center[1];
  ah_surf_center[2] = center[2];
  ah_surf_valid = true;
  restart_surface_guess_valid = false;
  PersistSurfaceWarmStart();
  return true;
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::PersistSurfaceWarmStart()
//! \brief Serialize the last accepted full shape as a non-authoritative restart guess.
//!
//! Construction restores these coefficients only into the next flow's initial guess.
//! ah_surf_valid deliberately remains false until that process independently converges
//! and passes every current consumer gate.
void FastFlow::PersistSurfaceWarmStart() {
  if (!persist_surface_shape || !search_surface_valid) return;
  const std::string n_str = std::to_string(nh);
  pin->SetInteger("fastflow", "surface_state_lmax_" + n_str, lmax);
  for (int l = 0; l < lmax1; ++l) {
    pin->SetReal("fastflow", "surface_state_a0_" + n_str + "_" + std::to_string(l),
                 a0_search.h_view(l));
  }
  for (int lm = 0; lm < lmpoints; ++lm) {
    pin->SetReal("fastflow", "surface_state_ac_" + n_str + "_" + std::to_string(lm),
                 ac_search.h_view(lm));
    pin->SetReal("fastflow", "surface_state_as_" + n_str + "_" + std::to_string(lm),
                 as_search.h_view(lm));
  }
  pin->SetBoolean("fastflow", "surface_state_valid_" + n_str, true);
}

void FastFlow::CacheSearchGuess() {
  SaveSearchState(true);
}

bool FastFlow::LoadSearchGuess() {
  if (!reuse_last_surface_shape || !search_surface_valid) { return false; }
  Kokkos::deep_copy(a0.h_view, a0_search.h_view);
  Kokkos::deep_copy(ac.h_view, ac_search.h_view);
  Kokkos::deep_copy(as.h_view, as_search.h_view);
  a0.h_view(0) *= expand_guess;
  a0.template modify<HostMemSpace>(); a0.template sync<DevExeSpace>();
  ac.template modify<HostMemSpace>(); ac.template sync<DevExeSpace>();
  as.template modify<HostMemSpace>(); as.template sync<DevExeSpace>();
  RadiiFromSphericalHarmonics();
  if (InvalidSeedRadii(rr, nangles) == 0) {
    switch (pmbp->pmesh->mb_indcs.ng) {
      case 2: MetricInterp<2>(); break;
      case 3: MetricInterp<3>(); break;
      case 4: MetricInterp<4>(); break;
    }
    int noff = 0;
    if (CurrentSurfaceOnGrid(noff)) { return true; }
  }
  SaveSearchState(false);
  Kokkos::deep_copy(a0.h_view, 0.0);
  Kokkos::deep_copy(ac.h_view, 0.0);
  Kokkos::deep_copy(as.h_view, 0.0);
  return false;
}

void FastFlow::WriteDiagnostic(Real state_time, int state_cycle) {
  if (diagnostic_dt <= 0.0 ||
      (diagnostic_last >= 0.0 && state_time + 1.e-10 < diagnostic_last + diagnostic_dt)) {
    return;
  }
  diagnostic_last = std::floor((state_time + 1.e-10)/diagnostic_dt)*diagnostic_dt;
  if (ioproc) {
  std::string name = pin->GetString("job", "basename") + ".ah_" +
                     std::to_string(nh) + ".csv";
  bool fresh = access(name.c_str(), F_OK) != 0;
  FILE *f = fopen(name.c_str(), "a");
  if (!f) { throw std::runtime_error("Cannot open AH diagnostics"); }
  if (fresh) {
    fprintf(f, "state_cycle,state_time,horizon,found,published,streak,guess_valid,"
               "mass,mirr,spin,Sx,Sy,Sz,area,hrms,hmean,rmin,rmax,cx,cy,cz,local_dx\n");
  }
  // Fields are NaN on failed attempts; ah_prop can otherwise retain stale values.
  const Real bad = std::numeric_limits<Real>::quiet_NaN();
  fprintf(f, "%d,%.17g,%d,%d,%d,%d,%d", state_cycle, state_time, nh,
          static_cast<int>(ah_found), static_cast<int>(published_this_search),
          ah_surf_candidate_streak, static_cast<int>(search_surface_valid));
  const int props[] = {hmass,hmirr,hchi,hSx,hSy,hSz,harea,hhrms,hhmean,hminradius};
  for (int p : props) { fprintf(f, ",%.17g", ah_found ? ah_prop[p] : bad); }
  fprintf(f, ",%.17g,%.17g,%.17g,%.17g,%.17g\n",
          published_this_search ? ah_surf_rmax : bad,center[0],center[1],center[2],
          ah_surf_local_dx);
  fclose(f);
  if (ah_found) {
    std::string coeff_name=pin->GetString("job","basename")+".ah_coefficients_"+
      std::to_string(nh)+".csv";
    FILE *coeff=fopen(coeff_name.c_str(),"a");
    if (!coeff) throw std::runtime_error("Cannot write AH coefficients");
    fprintf(coeff,"%d,%.17g,%d,%d",state_cycle,state_time,
            static_cast<int>(published_this_search),lmax);
    for(int l=0;l<lmax1;++l) fprintf(coeff,",%.17g",a0.h_view(l));
    for(int k=0;k<lmpoints;++k) fprintf(coeff,",%.17g",ac.h_view(k));
    for(int k=0;k<lmpoints;++k) fprintf(coeff,",%.17g",as.h_view(k));
    fprintf(coeff,"\n"); fclose(coeff);
  }
  }
  if (!ah_found) { return; }
  // Surface data are rank-local pieces of the distributed interpolation. Every
  // rank writes its owned collocation points; merge by angle, never sum duplicates.
  auto radius = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rr);
  auto rt = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rr_dth);
  auto rp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rr_dph);
  auto metric = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), g_interp);
  auto extr = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), K_interp);
  auto deriv = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dg_interp);
  std::string path = pin->GetString("job", "basename") + ".ah_quadrature_" +
      std::to_string(nh) + ".rank" + std::to_string(global_variable::my_rank) + ".csv";
  bool new_file = access(path.c_str(), F_OK) != 0;
  FILE *q = fopen(path.c_str(), "a");
  if (!q) { throw std::runtime_error("Cannot open AH quadrature"); }
  if (new_file) {
    fprintf(q,"cycle,time,published,angle,theta,phi,r,dr_dtheta,dr_dphi,solid_weight,cx,cy,cz");
    for (int a=0;a<NSPMETRIC;++a) fprintf(q,",g%d",a);
    for (int a=0;a<NEXCURV;++a) fprintf(q,",K%d",a);
    for (int a=0;a<NDRVSSPMETRIC;++a) fprintf(q,",dg%d",a);
    fprintf(q,"\n");
  }
  for (int p=0;p<nangles;++p) {
    if (!havepoint.h_view(p)) { continue; }
    fprintf(q,"%d,%.17g,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g",
      state_cycle,state_time,static_cast<int>(published_this_search),p,
      gl_grid->polar_pos.h_view(p,0),gl_grid->polar_pos.h_view(p,1),radius(p),rt(p),rp(p),
      gl_grid->int_weights.h_view(p),center[0],center[1],center[2]);
    for (int a=0;a<NSPMETRIC;++a) fprintf(q,",%.17g",metric(a,p));
    for (int a=0;a<NEXCURV;++a) fprintf(q,",%.17g",extr(a,p));
    for (int a=0;a<NDRVSSPMETRIC;++a) fprintf(q,",%.17g",deriv(a,p));
    fprintf(q,"\n");
  }
  fclose(q);
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::RadiiFromSphericalHarmonics()
//! \brief Compute the radius of the surface.
void FastFlow::RadiiFromSphericalHarmonics() {
  // Reset the radii on the surface to zero.
  Kokkos::deep_copy(rr, 0.0);
  Kokkos::deep_copy(rr_dth, 0.0);
  Kokkos::deep_copy(rr_dph, 0.0);

  // Explicitely capture the variables for the Kokkos kernel.
  auto &rr_ = rr;
  auto &rr_dth_ = rr_dth;
  auto &rr_dph_ = rr_dph;
  auto &lmax_ = lmax;
  auto &a0_ = a0;
  auto &ac_ = ac;
  auto &as_ = as;
  auto &Y0_ = Y0;
  auto &Yc_ = Yc;
  auto &Ys_ = Ys;
  auto &dY0dth_ = dY0dth;
  auto &dYcdth_ = dYcdth;
  auto &dYsdth_ = dYsdth;
  auto &dYcdph_ = dYcdph;
  auto &dYsdph_ = dYsdph;

  // Step 1: Compute the radii from the spherical harmonics.
  par_for("FastFlow_sphradii_compute", DevExeSpace(), 0, nangles-1,
  KOKKOS_LAMBDA(int p) {
    for (int l = 0; l <= lmax_; l++){
      rr_(p) += a0_.d_view(l) * Y0_.d_view(p,l);
      rr_dth_(p) += a0_.d_view(l) * dY0dth_.d_view(p,l);

      for (int m = 1; m <= l; m++){
        int l1 = lmindex(l,m,lmax_);
        rr_(p) += ac_.d_view(l1) * Yc_.d_view(p,l1) + as_.d_view(l1) * Ys_.d_view(p,l1);
        rr_dth_(p) += ac_.d_view(l1) * dYcdth_.d_view(p,l1) +
                      as_.d_view(l1) * dYsdth_.d_view(p,l1);
        rr_dph_(p) += ac_.d_view(l1) * dYcdph_.d_view(p,l1) +
                      as_.d_view(l1) * dYsdph_.d_view(p,l1);
      }
    }
  });

  // Step 2: Compute the global minimum.
  rr_min = std::numeric_limits<Real>::infinity();
  Kokkos::parallel_reduce("FastFlow_sphradii",
  Kokkos::RangePolicy<>(DevExeSpace(), 0, nangles),
  KOKKOS_LAMBDA(const int &p, Real &lmin) {
    lmin = Kokkos::min(lmin, rr_(p));
  }, Kokkos::Min<Real>(rr_min));
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::SurfaceIntegrals()
//! \brief Compute expansion, surface element and spin integrand on surface n.
//!        Needs metric and extr. curv. interpolated on the surface.
//!        Performs local sums and MPI reduce.
void FastFlow::SurfaceIntegrals() {
  const Real min_rp = 1e-10;

  // Initialize integrals
  for (int v = 0; v < invar; v++) {
    integrals[v] = 0.0;
  }

  Kokkos::deep_copy(rho.d_view, 0.0); // Initialize rho

  // Explicitely capture the variables for the Kokkos kernel.
  auto &polar_pos = gl_grid->polar_pos;
  auto &int_weights = gl_grid->int_weights;
  auto &havepoint_ = havepoint;
  auto &lmax_ = lmax;
  auto &flowflag_ = flowflag;

  // **INTERPOLATED SPACETIME**
  auto &gi_ = g_interp;
  auto &Ki_ = K_interp;
  auto &dgi_ = dg_interp;

  // **RADII ON THE SPHERE**
  auto &rr_ = rr;
  auto &rr_dth_ = rr_dth;
  auto &rr_dph_ = rr_dph;

  auto &rho_ = rho;

  // **EXPANSION COEFFICIENTS**
  auto &a0_ = a0;
  auto &as_ = as;
  auto &ac_ = ac;

  // **FIRST DERIVATIVES SPHERICAL HARMONICS**
  auto &dY0dth_ = dY0dth;
  auto &dYcdth_ = dYcdth;
  auto &dYsdth_ = dYsdth;
  auto &dYcdph_ = dYcdph;
  auto &dYsdph_ = dYsdph;

  // **SECOND DERIVATIVES SPHERICAL HARMONICS**
  auto &dY0dth2_ = dY0dth2;
  auto &dYcdth2_ = dYcdth2;
  auto &dYsdth2_ = dYsdth2;
  auto &dYcdph2_ = dYcdph2;
  auto &dYsdph2_ = dYsdph2;
  auto &dYcdthdph_ = dYcdthdph;
  auto &dYsdthdph_ = dYsdthdph;

  // Indices mapping
  int gmap[3][3] = {
    {S11, S12, S13},
    {S12, S22, S23},
    {S13, S23, S33}
  };

  int Kmap[3][3] = {
    {K11, K12, K13},
    {K12, K22, K23},
    {K13, K23, K33}
  };

  int dgmap[3][3][3] = {
    // Derivative in x1.
    {
     {D1S11, D1S12, D1S13},
     {D1S12, D1S22, D1S23},
     {D1S13, D1S23, D1S33}
    },

     // Derivative in x2.
    {
     {D2S11, D2S12, D2S13},
     {D2S12, D2S22, D2S23},
     {D2S13, D2S23, D2S33}
    },

     // Derivative in x3.
    {
     {D3S11, D3S12, D3S13},
     {D3S12, D3S22, D3S23},
     {D3S13, D3S23, D3S33}
    }
  };

  // Loop over surface points
  Kokkos::parallel_reduce("FastFlow_surfintegrals",
  Kokkos::RangePolicy<>(DevExeSpace(), 0, nangles-1),
  KOKKOS_LAMBDA(const int &p,
                Real& area,
                Real& coarea,
                Real& hrms,
                Real& hmean,
                Real& Sx,
                Real& Sy,
                Real& Sz,
                Real& Px,
                Real& Py,
                Real& Pz) {
    // Derivatives of (r,theta,phi) w.r.t (x,y,z)
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> drdi;
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> dthetadi;
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> dphidi;

    AthenaPointTensor<Real, TensorSymm::SYM2, NDIM, 2> drdidj;
    AthenaPointTensor<Real, TensorSymm::SYM2, NDIM, 2> dthetadidj;
    AthenaPointTensor<Real, TensorSymm::SYM2, NDIM, 2> dphididj;

    // Derivatives of F
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> dFdi;
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> dFdi_u; // upper index
    AthenaPointTensor<Real, TensorSymm::SYM2, NDIM, 2> dFdidj;

    // Inverse metric
    AthenaPointTensor<Real, TensorSymm::SYM2, NDIM, 2> ginv;

    // Normal
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> R;

    // dx^adth , dx^a/dph
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> dXdth;
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> dXdph;

    // Flat-space coordinate rotational KV
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> phix;
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> phiy;
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> phiz;

    AthenaPointTensor<Real, TensorSymm::SYM2, NDIM, 2> nnF;

    if (havepoint_.d_view(p)) {
      Real const theta = polar_pos.d_view(p,0);
      Real const sinth = Kokkos::sin(theta);
      Real const costh = Kokkos::cos(theta);

      Real const phi = polar_pos.d_view(p,1);
      Real const sinph = Kokkos::sin(phi);
      Real const cosph = Kokkos::cos(phi);

      // -----------------------
      // Calculate the expansion
      // -----------------------

      // Determinant of 3-metric
      Real detg = adm::SpatialDet(
        gi_(gmap[0][0],p), gi_(gmap[0][1],p), gi_(gmap[0][2],p),
        gi_(gmap[1][1],p), gi_(gmap[1][2],p), gi_(gmap[2][2],p)
      );

      // Inverse metric
      adm::SpatialInv(
        1.0/detg,
        gi_(gmap[0][0],p), gi_(gmap[0][1],p), gi_(gmap[0][2],p),
        gi_(gmap[1][1],p), gi_(gmap[1][2],p), gi_(gmap[2][2],p),
        &ginv(0,0), &ginv(0,1),  &ginv(0,2),
        &ginv(1,1), &ginv(1,2) , &ginv(2,2)
      );

      // Trace of K
      Real TrK = adm::Trace(1.0/detg,
            gi_(gmap[0][0],p), gi_(gmap[0][1],p), gi_(gmap[0][2],p),
            gi_(gmap[1][1],p), gi_(gmap[1][2],p), gi_(gmap[2][2],p),
            Ki_(Kmap[0][0],p), Ki_(Kmap[0][1],p), Ki_(Kmap[0][2],p),
            Ki_(Kmap[1][1],p), Ki_(Kmap[1][2],p), Ki_(Kmap[2][2],p));

      // Local coordinates of the surface (re-used below)
      Real const xp = rr_(p) * sinth * cosph;
      Real const yp = rr_(p) * sinth * sinph;
      Real const zp = rr_(p) * costh;

      Real const rp   = Kokkos::sqrt(xp * xp + yp * yp + zp * zp);
      Real const rhop = Kokkos::sqrt(xp * xp + yp * yp);

      if (rp < min_rp) {
        // Do not stop the code, just FastFlow failing.
        // Stop the thread and catch the NANs in FastFlow later.
        return;
      }

      Real const _divrp = 1.0 / rp;
      Real const _divrp3 = SQR(_divrp) * _divrp;
      Real const _divrhop = 1.0 / rhop;

      // First derivatives of (r,theta,phi) with respect to (x,y,z)
      drdi(0) = xp * _divrp;
      drdi(1) = yp * _divrp;
      drdi(2) = zp * _divrp;

      dthetadi(0) = zp * xp * (SQR(_divrp) * _divrhop);
      dthetadi(1) = zp * yp * (SQR(_divrp) * _divrhop);
      dthetadi(2) = -rhop * SQR(_divrp);

      dphidi(0) = -yp * SQR(_divrhop);
      dphidi(1) = xp * SQR(_divrhop);
      dphidi(2) = 0.0;

      // Second derivatives of (r,theta,phi) with respect to (x,y,z)
      drdidj(0,0) = _divrp - xp * xp * _divrp3;
      drdidj(0,1) = - xp * yp * _divrp3;
      drdidj(0,2) = - xp * zp * _divrp3;
      drdidj(1,1) = _divrp - yp * yp * _divrp3;
      drdidj(1,2) = - yp * zp * _divrp3;
      drdidj(2,2) = _divrp - zp * zp * _divrp3;

      dthetadidj(0,0) = zp*(-2.0*xp*xp*xp*xp-xp*xp*yp*yp+yp*yp*yp*yp+zp*zp*yp*yp)
                          *(SQR(_divrp)*SQR(_divrp)*SQR(_divrhop)*_divrhop);
      dthetadidj(0,1) = -xp*yp*zp*(3.0*xp*xp+3.0*yp*yp+zp*zp)*(SQR(_divrp)
                           *SQR(_divrp)*SQR(_divrhop)*_divrhop);
      dthetadidj(0,2) = xp*(xp*xp+yp*yp-zp*zp)*(SQR(_divrp)*(SQR(_divrp)*_divrhop));
      dthetadidj(1,1) = zp*(-2.0*yp*yp*yp*yp-yp*yp*xp*xp+xp*xp*xp*xp+zp*zp*xp*xp)
                          *(SQR(_divrp)*SQR(_divrp)*SQR(_divrhop)*_divrhop);
      dthetadidj(1,2) = yp*(xp*xp+yp*yp-zp*zp)*(SQR(_divrp)*(SQR(_divrp)*_divrhop));
      dthetadidj(2,2) = 2.0*zp*rhop/(rp*rp*rp*rp);

      dphididj(0,0) = 2.0 * yp * xp * (SQR(_divrhop) * SQR(_divrhop));
      dphididj(0,1) = (yp * yp - xp * xp) * (SQR(_divrhop) * SQR(_divrhop));
      dphididj(0,2) = 0.0;
      dphididj(1,1) = - 2.0 * yp * xp * (SQR(_divrhop) * SQR(_divrhop));
      dphididj(1,2) = 0.0;
      dphididj(2,2) = 0.0;

      // Compute first and second derivatives of F.
      for (int a = 0; a < NDIM; ++a) {
        // First derivative of F.
        dFdi(a) = drdi(a);

        for (int l = 0; l <= lmax_; l++) {
          dFdi(a) -= a0_.d_view(l) * dthetadi(a) * dY0dth_.d_view(p,l);

          for (int m = 1; m <= l; m++) {
            const int l1 = lmindex(l,m,lmax_);
            dFdi(a) -=
              ac_.d_view(l1) * (dthetadi(a) * dYcdth_.d_view(p,l1) +
              dphidi(a) * dYcdph_.d_view(p,l1)) +
              as_.d_view(l1) * (dthetadi(a) * dYsdth_.d_view(p,l1) +
              dphidi(a) * dYsdph_.d_view(p,l1));
          }
        }

        // Second derivative of F.
        for (int b = 0; b < NDIM; ++b) {
          dFdidj(a,b) = drdidj(a,b);

          for (int l = 0; l <= lmax_; l++) {
            dFdidj(a,b) -= a0_.d_view(l)*(dthetadidj(a,b) * dY0dth_.d_view(p,l)
                            + dthetadi(a) * dthetadi(b) * dY0dth2_.d_view(p,l));

            for (int m = 1; m <= l; m++) {
              int l1 = lmindex(l,m,lmax_);
              dFdidj(a,b) -= ac_.d_view(l1) * (dthetadidj(a,b) * dYcdth_.d_view(p,l1)
                + dthetadi(a) * (dthetadi(b) * dYcdth2_.d_view(p,l1)
                + dphidi(b) * dYcdthdph_.d_view(p,l1))
                + dphididj(a,b) * dYcdph_.d_view(p,l1)
                + dphidi(a) * (dthetadi(b) * dYcdthdph_.d_view(p,l1)
                + dphidi(b) * dYcdph2_.d_view(p,l1)))
                + as_.d_view(l1) * (dthetadidj(a,b) * dYsdth_.d_view(p,l1)
                + dthetadi(a) * (dthetadi(b) * dYsdth2_.d_view(p,l1)
                + dphidi(b) * dYsdthdph_.d_view(p,l1))
                + dphididj(a,b) * dYsdph_.d_view(p,l1)
                + dphidi(a) * (dthetadi(b) * dYsdthdph_.d_view(p,l1)
                + dphidi(b) * dYsdph2_.d_view(p,l1)));
            }
          }
        }
      }

      // Compute dFdi with the index up.
      for (int a = 0; a < NDIM; ++a) {
        dFdi_u(a) = 0;

        for (int b = 0; b < NDIM; ++b) {
          dFdi_u(a) += ginv(a,b) * dFdi(b);
        }
      }

      // Compute norm of dFdi.
      Real norm = 0;
      for (int a = 0; a < NDIM; ++a) {
        norm += dFdi_u(a) * dFdi(a);
      }

      Real u = (norm > 0) ? Kokkos::sqrt(norm) : 0.0;

      // Covariant Hessian: nabla_a nabla_b F = d_a d_b F - Gamma^c_{ab} d_c F.
      for (int a = 0; a < NDIM; ++a) {
        for (int b = 0; b < NDIM; ++b) {
          nnF(a,b) = dFdidj(a,b);
          for (int d = 0; d < NDIM; ++d) {
            nnF(a,b) -= 0.5 * dFdi_u(d) *
                        (dgi_(dgmap[a][b][d],p) + dgi_(dgmap[b][a][d],p)
                          - dgi_(dgmap[d][a][b],p));
          }
          nnF(b,a) = nnF(a,b);
        }
      }

      // Compute symmetric tensor for expansion.
      Real d2F = 0.0, dFdadFdbKab = 0.0, dFdadFdbFdadb = 0.0;
      for (int a = 0; a < NDIM; ++a) {
        for (int b = 0; b < NDIM; ++b) {
          d2F += ginv(a,b) * nnF(a,b);
          dFdadFdbFdadb += dFdi_u(a) * dFdi_u(b) * nnF(a,b);
          dFdadFdbKab += dFdi_u(a) * dFdi_u(b) * Ki_(Kmap[a][b],p);
        }
      }

      // Expansion: Theta = div(s) = (1/u) nabla^2 F + (1/u^3) dF^a dF^b K_ab
      //                            - (1/u^3) dF^a dF^b nabla_a nabla_b F - K
      Real divu = (norm > 0) ? 1.0 / u : 0.0;
      Real H = d2F * divu + dFdadFdbKab * (divu * divu)
               - dFdadFdbFdadb * (divu * divu * divu) - TrK;

      // Normal vector.
      for (int a = 0; a < NDIM; ++a) {
        R(a) = dFdi_u(a) * divu;
      }

      if (flowflag_ == 1) {
        rho_.d_view(p) = H;
      } else if (flowflag_ == 2) {
        rho_.d_view(p) = H * u;
      } else {
        // Compute the shear for the flow function.
        Real sigma_para = (
          ginv(0,0) + ginv(1,1) + ginv(2,2)
          - ginv(0,0) * SQR(drdi(0))
          - ginv(1,1) * SQR(drdi(1))
          - ginv(2,2) * SQR(drdi(2))
          - 2 * (ginv(0,1) * drdi(0) * drdi(1)
              + ginv(0,2) * drdi(0) * drdi(2)
              + ginv(1,2) * drdi(1) * drdi(2))
          - SQR(R(0)) - SQR(R(1)) - SQR(R(2))
          + SQR(R(0)) * SQR(drdi(0))
          + SQR(R(1)) * SQR(drdi(1))
          + SQR(R(2)) * SQR(drdi(2))
          + 2 * (R(0) * R(1) * drdi(0) * drdi(1)
              + R(0) * R(2) * drdi(0) * drdi(2)
              + R(1) * R(2) * drdi(1) * drdi(2)));

        Real sigma = 2 * SQR(rp) * (1 / sigma_para);
        rho_.d_view(p) = H * u * sigma;
      }

      // ---------------
      // Surface Element
      // ---------------

      // Derivatives of (x,y,z) vs (thetas, phi)

      // dr/dtheta, dr/dphi
      Real const drdt = rr_dth_(p);
      Real const drdp = rr_dph_(p);

      // Derivatives of (x,y,z) with respect to theta
      dXdth(0) = (drdt * sinth + rr_(p) * costh) * cosph;
      dXdth(1) = (drdt * sinth + rr_(p) * costh) * sinph;
      dXdth(2) = drdt * costh - rr_(p) * sinth;

      // Derivatives of (x,y,z) with respect to phi
      dXdph(0) = (drdp * cosph - rr_(p) * sinph) * sinth;
      dXdph(1) = (drdp * sinph + rr_(p) * cosph) * sinth;
      dXdph(2) = drdp * costh;

      // Induced metric on the horizon
      Real h11 = 0.;
      Real h12 = 0.;
      Real h22 = 0.;
      for (int a = 0; a < NDIM; ++a) {
        for (int b = 0; b < NDIM; ++b) {
          h11 += dXdth(a) * dXdth(b) * gi_(gmap[a][b],p);
          h12 += dXdth(a) * dXdph(b) * gi_(gmap[a][b],p);
          h22 += dXdph(a) * dXdph(b) * gi_(gmap[a][b],p);
        }
      }

      // Determinant of the induced metric
      Real deth = h11 * h22 - h12 * h12;
      if (deth < 0.) deth = 0.0;

      // --------------
      // Spin integrand
      // --------------

      // Flat-space coordinate rotational KV
      phix(0) =  0;
      phix(1) = -zp; // -(z-zc);
      phix(2) =  yp; // (y-yc);
      phiy(0) =  zp; // (z-zc);
      phiy(1) =  0;
      phiy(2) = -xp; // -(x-xc);
      phiz(0) = -yp; // -(y-yc);
      phiz(1) =  xp; // (x-xc);
      phiz(2) =  0;

      // Integrand of spin. These are centered flat-coordinate rotations, not an
      // approximate-Killing-vector solve; the output must therefore be labelled as a
      // coordinate-rotation estimate.
      Real intSx = 0;
      Real intSy = 0;
      Real intSz = 0;
      // Quasi-local coordinate-translation momentum (Krishnan, Lousto & Zlochower,
      // arXiv:0707.0876, Eq. 3): P_i=(8 pi)^-1 int (K_ib-K gamma_ib) R^b dA.
      // Its coordinate dependence is intentional and must be retained when forming
      // L=(X-O)xP outside this kernel.
      Real intPx = 0;
      Real intPy = 0;
      Real intPz = 0;
      for (int a = 0; a < NDIM; ++a) {
        for (int b = 0; b < NDIM; ++b) {
          intSx += phix(a) * R(b) * Ki_(Kmap[a][b],p);
          intSy += phiy(a) * R(b) * Ki_(Kmap[a][b],p);
          intSz += phiz(a) * R(b) * Ki_(Kmap[a][b],p);
        }
      }
      for (int b = 0; b < NDIM; ++b) {
        intPx += (Ki_(Kmap[0][b],p) - TrK*gi_(gmap[0][b],p))*R(b);
        intPy += (Ki_(Kmap[1][b],p) - TrK*gi_(gmap[1][b],p))*R(b);
        intPz += (Ki_(Kmap[2][b],p) - TrK*gi_(gmap[2][b],p))*R(b);
      }

      // ----------
      // Local sums
      // ----------
      const Real wght = int_weights.d_view(p);
      const Real da = wght * Kokkos::sqrt(deth) / sinth;

      area   += da;
      coarea += wght * rr_(p) * rr_(p);
      hrms   += da * H * H;
      hmean  += da * H;
      Sx     += da * intSx;
      Sy     += da * intSy;
      Sz     += da * intSz;
      Px     += da * intPx;
      Py     += da * intPy;
      Pz     += da * intPz;
    }
  }, Kokkos::Sum<Real>(integrals[iarea]),
     Kokkos::Sum<Real>(integrals[icoarea]),
     Kokkos::Sum<Real>(integrals[ihrms]),
     Kokkos::Sum<Real>(integrals[ihmean]),
     Kokkos::Sum<Real>(integrals[iSx]),
     Kokkos::Sum<Real>(integrals[iSy]),
     Kokkos::Sum<Real>(integrals[iSz]),
     Kokkos::Sum<Real>(integrals[iPx]),
     Kokkos::Sum<Real>(integrals[iPy]),
     Kokkos::Sum<Real>(integrals[iPz]));

  #if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE,integrals,invar,MPI_ATHENA_REAL,MPI_SUM,MPI_COMM_WORLD);
  #endif

  // Sync rho back to host.
  rho.template modify<DevExeSpace>();
  rho.template sync<HostMemSpace>();
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::ComputeSphericalHarmonics()
//! \brief Compute spherical harmonics for grid of size ntheta*nphi.
//!        Results are used for all horizons.
void FastFlow::ComputeSphericalHarmonics() {
  const Real sqrt2 = Kokkos::sqrt(2.0);

  // Explicitely capture the variables for the Kokkos kernel.
  auto &polar_pos = gl_grid->polar_pos;
  auto &lmax_ = lmax;

  // **SCALAR SPHERICAL HARMONICS**
  auto &Y0_ = Y0;
  auto &Ys_ = Ys;
  auto &Yc_ = Yc;

  // **FIRST DERIVATIVES SPHERICAL HARMONICS**
  auto &dY0dth_ = dY0dth;
  auto &dYcdth_ = dYcdth;
  auto &dYsdth_ = dYsdth;
  auto &dYcdph_ = dYcdph;
  auto &dYsdph_ = dYsdph;

  // **SECOND DERIVATIVES SPHERICAL HARMONICS**
  auto &dY0dth2_ = dY0dth2;
  auto &dYcdth2_ = dYcdth2;
  auto &dYsdth2_ = dYsdth2;
  auto &dYcdph2_ = dYcdph2;
  auto &dYsdph2_ = dYsdph2;
  auto &dYcdthdph_ = dYcdthdph;
  auto &dYsdthdph_ = dYsdthdph;

  // Loop over all angles.
  par_for("FastFlow_sphharmonics", DevExeSpace(), 0, nangles-1,
  KOKKOS_LAMBDA(int p) {
    const Real theta = polar_pos.d_view(p,0);
    const Real phi   = polar_pos.d_view(p,1);

    for (int l = 0; l <= lmax_; ++l) {
      for (int m = 0; m <= l; ++m) {
        Real YlmR, YlmI;
        Real YlmRdth, YlmIdth, YlmRdphi, YlmIdphi;
        Real YlmRdth2, YlmIdth2, YlmRdphi2, YlmIdphi2, YlmRdthdphi, YlmIdthdphi;

        SphericalHarmSecondDerivs(&YlmR, &YlmI,
                                  &YlmRdth, &YlmIdth, &YlmRdphi, &YlmIdphi,
                                  &YlmRdth2, &YlmIdth2, &YlmRdphi2, &YlmIdphi2,
                                  &YlmRdthdphi, &YlmIdthdphi, l, m, theta, phi);

        if (m == 0) { // m = 0 spherical harmonics
          Y0_.d_view(p,l) = YlmR;
          dY0dth_.d_view(p,l) = YlmRdth;
          dY0dth2_.d_view(p,l) = YlmRdth2;
        } else { // m > 0 spherical harmonics
          const int l1 = lmindex(l,m,lmax_);
          Yc_.d_view(p,l1) = sqrt2 * YlmR;
          Ys_.d_view(p,l1) = sqrt2 * YlmI;

          dYcdth_.d_view(p,l1) = sqrt2 * YlmRdth;
          dYsdth_.d_view(p,l1) = sqrt2 * YlmIdth;
          dYcdph_.d_view(p,l1) = sqrt2 * YlmRdphi;
          dYsdph_.d_view(p,l1) = sqrt2 * YlmIdphi;

          dYcdth2_.d_view(p,l1) = sqrt2 * YlmRdth2;
          dYsdth2_.d_view(p,l1) = sqrt2 * YlmIdth2;
          dYcdph2_.d_view(p,l1) = sqrt2 * YlmRdphi2;
          dYsdph2_.d_view(p,l1) = sqrt2 * YlmIdphi2;
          dYsdthdph_.d_view(p,l1) = sqrt2 * YlmIdthdphi;
          dYcdthdph_.d_view(p,l1) = sqrt2 * YlmRdthdphi;
        }
      }
    }
  });

  // Sync the spherical harmonics to Host.
  // (OS): Although there is a lot to sync, this
  //       is okay, since the function is only called
  //       once, when the constructor is instantiated.
  //       This will come in handy to speed up the rest
  //       of the code.
  // **SCALARS**
  Y0.template modify<DevExeSpace>();
  Y0.template sync<HostMemSpace>();
  Yc.template modify<DevExeSpace>();
  Yc.template sync<HostMemSpace>();
  Ys.template modify<DevExeSpace>();
  Ys.template sync<HostMemSpace>();

  // **FIRST DERIVATIVES**
  dY0dth.template modify<DevExeSpace>();
  dY0dth.template sync<HostMemSpace>();
  dYcdth.template modify<DevExeSpace>();
  dYcdth.template sync<HostMemSpace>();
  dYsdth.template modify<DevExeSpace>();
  dYsdth.template sync<HostMemSpace>();
  dYcdph.template modify<DevExeSpace>();
  dYcdph.template sync<HostMemSpace>();
  dYsdph.template modify<DevExeSpace>();
  dYsdph.template sync<HostMemSpace>();

  // **SECOND DERIVATIVES**
  dY0dth2.template modify<DevExeSpace>();
  dY0dth2.template sync<HostMemSpace>();
  dYcdth2.template modify<DevExeSpace>();
  dYcdth2.template sync<HostMemSpace>();
  dYsdth2.template modify<DevExeSpace>();
  dYsdth2.template sync<HostMemSpace>();
  dYcdph2.template modify<DevExeSpace>();
  dYcdph2.template sync<HostMemSpace>();
  dYsdph2.template modify<DevExeSpace>();
  dYsdph2.template sync<HostMemSpace>();
  dYcdthdph.template modify<DevExeSpace>();
  dYcdthdph.template sync<HostMemSpace>();
  dYsdthdph.template modify<DevExeSpace>();
  dYsdthdph.template sync<HostMemSpace>();
}

//----------------------------------------------------------------------------------------
//! \fn Real FastFlow::PuncMaxDistance()
//! \brief Max Euclidean distance between punctures.
Real FastFlow::PuncMaxDistance() {
  Real maxdist = 0.0;
  for (int pix = 0; pix < npunct; ++pix) {
    Real xp = pmbp->pz4c->ptracker[pix]->GetPos(0);
    Real yp = pmbp->pz4c->ptracker[pix]->GetPos(1);
    Real zp = pmbp->pz4c->ptracker[pix]->GetPos(2);

    for (int p = pix+1; p < npunct; ++p) {
      Real x = pmbp->pz4c->ptracker[p]->GetPos(0);
      Real y = pmbp->pz4c->ptracker[p]->GetPos(1);
      Real z = pmbp->pz4c->ptracker[p]->GetPos(2);
      maxdist = Kokkos::fmax(maxdist,
                Kokkos::sqrt(SQR(x - xp) + SQR(y - yp) + SQR(z - zp)));
    }
  }
  return maxdist;
}

//----------------------------------------------------------------------------------------
//! \fn Real FastFlow::PuncMaxDistance(const int pix)
//! \brief Max Euclidean distance from puncture pix to other punctures.
Real FastFlow::PuncMaxDistance(const int pix) {
  Real xp = pmbp->pz4c->ptracker[pix]->GetPos(0);
  Real yp = pmbp->pz4c->ptracker[pix]->GetPos(1);
  Real zp = pmbp->pz4c->ptracker[pix]->GetPos(2);
  Real maxdist = 0.0;

  for (int p = 0; p < npunct; ++p) {
    if (p==pix) continue;
    Real x = pmbp->pz4c->ptracker[p]->GetPos(0);
    Real y = pmbp->pz4c->ptracker[p]->GetPos(1);
    Real z = pmbp->pz4c->ptracker[p]->GetPos(2);
    maxdist = Kokkos::fmax(maxdist,
              Kokkos::sqrt(SQR(x - xp) + SQR(y - yp) + SQR(z - zp)));
  }

  return maxdist;
}

//----------------------------------------------------------------------------------------
//! \fn Real FastFlow::PuncSumMasses()
//! \brief Return sum of puncture's intial masses.
Real FastFlow::PuncSumMasses() {
  Real mass = 0.0;
  for (int p = 0; p < npunct; ++p) {
    mass += pmbp->pz4c->ptracker[p]->GetMass();
  }
  return mass;
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::PuncWeightedMassCentralPoint(Real *xc, Real *yc, Real *zc)
//! \brief Return mss-weighted center of puncture positions.
void FastFlow::PuncWeightedMassCentralPoint(Real *xc, Real *yc, Real *zc) {
  Real sumx = 0.0; // sum of m_i*x_i
  Real sumy = 0.0;
  Real sumz = 0.0;
  Real divsum = 0.0; // sum of m_i to later divide by
  for (int p = 0; p < npunct; p++) {
    Real x = pmbp->pz4c->ptracker[p]->GetPos(0);
    Real y = pmbp->pz4c->ptracker[p]->GetPos(1);
    Real z = pmbp->pz4c->ptracker[p]->GetPos(2);
    Real m = pmbp->pz4c->ptracker[p]->GetMass();
    sumx += m*x;
    sumy += m*y;
    sumz += m*z;
    divsum += m;
  }
  divsum = 1.0/divsum;
  *xc = sumx * divsum;
  *yc = sumy * divsum;
  *zc = sumz * divsum;
}

//----------------------------------------------------------------------------------------
//! \fn bool FastFlow::PuncAreClose()
//! \brief Check when the maximal distance between all punctures is below threshold.
bool FastFlow::PuncAreClose() {
  Real const mass = PuncSumMasses();
  Real const maxdist = PuncMaxDistance();
  return (maxdist < merger_distance * mass);
}

// Independent, fully serialized provisional warm-start state. No consumer flag changes.
void FastFlow::SaveSearchState(bool valid) {
  search_surface_valid = valid;
  const std::string id = std::to_string(nh);
  if (!valid) last_a0 = -1.0;
  if (persist_surface_shape) {
    pin->SetBoolean("fastflow", "search_state_valid_" + id, valid);
    if (!valid) pin->SetBoolean("fastflow", "surface_state_valid_" + id, false);
  }
  if (!valid) return;
  Kokkos::deep_copy(a0_search.h_view, a0.h_view);
  Kokkos::deep_copy(ac_search.h_view, ac.h_view);
  Kokkos::deep_copy(as_search.h_view, as.h_view);
  for (int a=0; a<3; ++a) search_center[a] = center[a];
  if (!persist_surface_shape) return;
  pin->SetInteger("fastflow", "search_state_lmax_" + id, lmax);
  for (int a=0; a<3; ++a) pin->SetReal("fastflow", "search_state_center_" + id
                                         + "_" + std::to_string(a), search_center[a]);
  for (int l=0; l<lmax1; ++l) pin->SetReal("fastflow", "search_state_a0_" + id
                                         + "_" + std::to_string(l), a0_search.h_view(l));
  for (int l=0; l<lmpoints; ++l) {
    pin->SetReal("fastflow", "search_state_ac_" + id + "_" + std::to_string(l), ac_search.h_view(l));
    pin->SetReal("fastflow", "search_state_as_" + id + "_" + std::to_string(l), as_search.h_view(l));
  }
  // Also retain Vista's legacy checkpoint keys for the same provisional shape.
  PersistSurfaceWarmStart();
}

void FastFlow::WriteSearchEvent(Real time) {
  if (!ioproc) return;
  fprintf(pofile_events, "%d,%.17g,%d,%.17g,%d,%s,%d,%d,%d,%d,%d",
      pmbp->pmesh->ncycle, time, pmbp->pmesh->ncycle+(pmbp->pmesh->dt > 0), time+pmbp->pmesh->dt,
      nh, search_reason.c_str(), int(ah_found), int(published_this_search),
      int(search_surface_valid), ah_surf_candidate_streak, unpublished_searches);
  for (int a=0; a<3; ++a) fprintf(pofile_events, ",%.17g", center[a]);
  for (int q : {harea, hmass, hchi, hSx, hSy, hSz, hPx, hPy, hPz})
    fprintf(pofile_events, ",%.17g", ah_prop[q]);
  fprintf(pofile_events, ",%.17g,%.17g,%.17g,%.17g,%d,",
      Kokkos::fabs(ah_prop[hhmean])/ah_prop[harea], ah_prop[hhrms], rr_min,
      ah_prop[hmeanradius], lmax);
  if (published_this_search) {
    for (int l=0; l<lmax1; ++l) fprintf(pofile_events, "%.17g;", a0_surf.h_view(l));
    for (int l=0; l<lmpoints; ++l) fprintf(pofile_events, "%.17g;", ac_surf.h_view(l));
    for (int l=0; l<lmpoints; ++l) fprintf(pofile_events, "%.17g;", as_surf.h_view(l));
  }
  fprintf(pofile_events, "\n");
  fflush(pofile_events);
}
