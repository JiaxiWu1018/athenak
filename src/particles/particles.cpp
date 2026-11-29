//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file particles.cpp
//! \brief implementation of Particles class constructor and assorted other functions

#include <iostream>
#include <string>
#include <algorithm>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "bvals/bvals.hpp"
#include "particles.hpp"
#include "gr_monopole.hpp"
#include "mhd/mhd.hpp"            // MHD::nmhd/nscalars for gr_boris snapshot sizing
#include "coordinates/adm.hpp"   // ADM::nadm
#include "z4c/z4c.hpp"           // Z4c::nz4c

namespace particles {
//----------------------------------------------------------------------------------------
// constructor, initializes data structures and parameters

Particles::Particles(MeshBlockPack *ppack, ParameterInput *pin) :
    pmy_pack(ppack) {
  gr_boris_diagnostics = false;
  gr_boris_freeze_metric = false;
  gr_boris_live_monopole = false;
  gr_boris_monopole_profile_valid = false;
  gr_boris_monopole_nr = 0;
  gr_boris_monopole_sample_stride = 1;
  gr_boris_monopole_profile_interval = 0;
  gr_boris_monopole_rmax = 0.0;
  gr_boris_monopole_dr = 0.0;
  gr_boris_monopole_center[0] = 0.0;
  gr_boris_monopole_center[1] = 0.0;
  gr_boris_monopole_center[2] = 0.0;

  // check this is at least a 2D problem
  if (pmy_pack->pmesh->one_d) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Particle module only works in 2D/3D" <<std::endl;
    std::exit(EXIT_FAILURE);
  }

  // select particle type and per-type attributes
  {
    std::string ptype = pin->GetString("particles","particle_type");
    if (ptype.compare("cosmic_ray") == 0) {
      particle_type = ParticleType::cosmic_ray;
      // charge-to-mass ratio is only used by the (Stage 2) EM pushers; default keeps
      // existing drift inputs working without the key.
      q_over_m = pin->GetOrAddReal("particles","charge_mass_ratio",1.0);
      mass = pin->GetOrAddReal("particles","mass",1.0);
    } else if (ptype.compare("dust") == 0) {
      particle_type = ParticleType::dust;
      mass = pin->GetOrAddReal("particles","mass",1.0);
      q_over_m = 0.0;
    } else {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Particle type = '" << ptype << "' not recognized"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }

  // select pusher algorithm
  {
    std::string ppush = pin->GetString("particles","pusher");
    if (ppush.compare("drift") == 0) {
      pusher = ParticlesPusher::drift;
    } else if (ppush.compare("boris") == 0) {
      // special-relativistic Boris: interpolates the EM field from MHD, so MHD is
      // required
      if (pmy_pack->pmhd == nullptr) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "boris pusher requires an <mhd> block (EM field source)"
                  << std::endl;
        std::exit(EXIT_FAILURE);
      }
      pusher = ParticlesPusher::boris;
    } else if (ppush.compare("gr_boris") == 0) {
      // GR Boris needs the ADM 3+1 metric (from an <adm> block or a live <z4c> evolution)
      if (pmy_pack->padm == nullptr) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl
                  << "gr_boris pusher requires ADM variables (<adm> or <z4c>)"
                  << std::endl;
        std::exit(EXIT_FAILURE);
      }
      pusher = ParticlesPusher::gr_boris;
      gr_boris_diagnostics =
          pin->GetOrAddBoolean("particles", "gr_boris_diagnostics", false);
      gr_boris_freeze_metric =
          pin->GetOrAddBoolean("particles", "gr_boris_freeze_metric", false);
      gr_boris_live_monopole =
          pin->GetOrAddBoolean("particles", "gr_boris_live_monopole", false);
      if (gr_boris_diagnostics) {
        Kokkos::realloc(gr_boris_du_dt, 3, 0);
        Kokkos::realloc(gr_boris_dL_dt, 3, 0);
      }
      if (gr_boris_live_monopole) {
        if (gr_boris_freeze_metric) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl
                    << "<particles> gr_boris_live_monopole and gr_boris_freeze_metric "
                    << "are mutually exclusive controls." << std::endl;
          std::exit(EXIT_FAILURE);
        }
        if (!pmy_pack->pmesh->three_d || pmy_pack->pmhd != nullptr) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl
                    << "<particles> gr_boris_live_monopole currently requires a 3D "
                    << "geodesic (no-MHD) particle problem." << std::endl;
          std::exit(EXIT_FAILURE);
        }
        gr_boris_monopole_nr =
            pin->GetOrAddInteger("particles", "gr_boris_monopole_nr", 128);
        gr_boris_monopole_rmax =
            pin->GetOrAddReal("particles", "gr_boris_monopole_rmax", 8.0);
        gr_boris_monopole_sample_stride =
            pin->GetOrAddInteger("particles", "gr_boris_monopole_sample_stride", 1);
        gr_boris_monopole_profile_interval =
            pin->GetOrAddInteger("particles", "gr_boris_monopole_profile_interval", 0);
        gr_boris_monopole_center[0] =
            pin->GetOrAddReal("particles", "gr_boris_monopole_center_x1", 0.0);
        gr_boris_monopole_center[1] =
            pin->GetOrAddReal("particles", "gr_boris_monopole_center_x2", 0.0);
        gr_boris_monopole_center[2] =
            pin->GetOrAddReal("particles", "gr_boris_monopole_center_x3", 0.0);
        if (gr_boris_monopole_nr < 8 || gr_boris_monopole_rmax <= 0.0 ||
            gr_boris_monopole_sample_stride < 1 ||
            gr_boris_monopole_profile_interval < 0) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl
                    << "<particles> live-monopole control requires nr>=8, rmax>0, "
                    << "sample_stride>=1, and profile_interval>=0." << std::endl;
          std::exit(EXIT_FAILURE);
        }
        gr_boris_monopole_dr =
            gr_boris_monopole_rmax/static_cast<Real>(gr_boris_monopole_nr);
        Kokkos::realloc(gr_boris_monopole_profile_old, N_GR_MONO_PROFILE,
                        gr_boris_monopole_nr);
        Kokkos::realloc(gr_boris_monopole_profile_new, N_GR_MONO_PROFILE,
                        gr_boris_monopole_nr);
        Kokkos::realloc(gr_boris_monopole_accum, N_GR_MONO_AVERAGES,
                        gr_boris_monopole_nr);
        gr_boris_monopole_profile_fname =
            pin->GetString("job", "basename") + ".gr_boris_monopole_profile.csv";
        if (gr_boris_diagnostics) {
          Kokkos::realloc(gr_boris_raw_du_dt, 3, 0);
          Kokkos::realloc(gr_boris_raw_dL_dt, 3, 0);
        }
      }
    } else {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Particle pusher = '" << ppush
                << "' not recognized (use drift|boris|gr_boris)" << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }

  // select the grid->particle interpolation scheme. "lagrange" (default, and the
  // historical behavior when the key is absent) is the 2*NGHOST-point tensor-product
  // Lagrange gather; "trilinear" is the genuine 8-point (2x2x2) linear gather -- the
  // adjoint of CIC deposition -- applied at EVERY grid-at-particle evaluation (pusher,
  // energy, excision, deposition Lorentz factor, shell/monopole diagnostics). The
  // default keeps the historical code path: no trilinear code executes at all.
  {
    std::string imeth = pin->GetOrAddString("particles","interpolation","lagrange");
    if (imeth.compare("lagrange") == 0) {
      interp_method = ParticleInterpMethod::lagrange;
    } else if (imeth.compare("trilinear") == 0 || imeth.compare("hermite") == 0) {
      interp_method = (imeth.compare("hermite") == 0)
          ? ParticleInterpMethod::hermite : ParticleInterpMethod::trilinear;
      // the special-relativistic Boris / drift / tracer pushers and the gr_boris EM
      // half-kicks still gather with Lagrange weights only; reject any combination
      // that would silently mix schemes inside one particle update
      if (pusher != ParticlesPusher::gr_boris) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "<particles> interpolation = " << imeth
                  << " is only implemented for pusher = gr_boris" << std::endl;
        std::exit(EXIT_FAILURE);
      }
      if (pmy_pack->pmhd != nullptr) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "<particles> interpolation = " << imeth
                  << " does not support the gr_boris electromagnetic half-kicks "
                  << "(MHD present); those gathers are Lagrange-only" << std::endl;
        std::exit(EXIT_FAILURE);
      }
    } else {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<particles> interpolation = '" << imeth
                << "' not recognized (use lagrange|trilinear|hermite)" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    if (global_variable::my_rank == 0) {
      const char *desc = " (historical 2*NGHOST-point tensor-product Lagrange gather)";
      if (interp_method == ParticleInterpMethod::trilinear) {
        desc = " (genuine 2x2x2 trilinear gather, CIC-adjoint, at every"
               " grid-at-particle site)";
      } else if (interp_method == ParticleInterpMethod::hermite) {
        desc = " (genuine 4x4x4 cubic-Hermite/Catmull-Rom gather, globally C1,"
               " at every grid-at-particle site)";
      }
      std::cout << "PARTICLES grid->particle interpolation = " << imeth << desc
                << std::endl;
    }
  }

  // migration debug instrumentation (see particles.hpp for the level semantics)
  debug_lvl = pin->GetOrAddInteger("particles","debug",0);
  if (debug_lvl < 0 || debug_lvl > 2) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<particles> debug = " << debug_lvl << " not recognized (use 0|1|2)"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  nmigr_face = 0;
  nmigr_edge = 0;
  nmigr_corner = 0;
  nsearch_fail = 0;
  ledger_init = false;
  ledger0[0] = ledger0[1] = ledger0[2] = 0;
  ledger_dead[0] = ledger_dead[1] = 0;
  ndestroy_thisrank[0] = ndestroy_thisrank[1] = ndestroy_thisrank[2] = 0;

  // death-record ledger (one CSV row per destroyed particle; see particles_destroy.cpp)
  destroy_log = pin->GetOrAddBoolean("particles","destroy_log",true);
  destroy_log_fname = pin->GetString("job","basename") + ".prtcl_destroy.csv";

  // parameterized excision (see particles.hpp for semantics and the gauge note);
  // defaults OFF -- the prototype's hardcoded rexcise=2-iff-not-Minkowski (bug B1)
  // destroyed Schwarzschild-infall particles at r<2 and any OS-collapse core at t=0
  excise_radius = pin->GetOrAddReal("particles","excise_radius",0.0);
  excise_x1     = pin->GetOrAddReal("particles","excise_x1",0.0);
  excise_x2     = pin->GetOrAddReal("particles","excise_x2",0.0);
  excise_x3     = pin->GetOrAddReal("particles","excise_x3",0.0);
  excise_lapse  = pin->GetOrAddReal("particles","excise_lapse",0.0);
  excise_any    = (excise_radius > 0.0) || (excise_lapse > 0.0);
  if (excise_lapse > 0.0 && pmy_pack->padm == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<particles> excise_lapse requires ADM variables (<adm> or <z4c>)"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (excise_any) {
    Kokkos::realloc(excise_flag, 1);
    Kokkos::realloc(excise_crit, 1);
  }

  // bounded gr_boris non-convergence diagnostic (see particles.hpp)
  boris_nfail_cum = 0;
  boris_first_fail_seen = false;
  if (pusher == ParticlesPusher::gr_boris) {
    Kokkos::realloc(boris_nfail, 2);
    Kokkos::deep_copy(boris_nfail, 0);
  }

  // Stress-energy feedback deposits particle Tmunu for the Z4c matter terms.
  feedback = pin->GetOrAddBoolean("particles","feedback",false);
  xlevel_deposit = CrossLevelDeposit::conservative;
  deposit_shape = DepositShape::cic;
  deposit_renorm = true;
  mood_on = false;
  mood_monitor = false;
  mood_nlevels = 1;
  mood_hier[0] = DepositShape::cic;
  mood_hier[1] = DepositShape::cic;
  mood_hier[2] = DepositShape::cic;
  mood_max_sweeps = 0;
  mood_detector = 0;
  mood_tol = 1.0e-12;
  mood_neg_frac = 0.0;
  mood_diag_cadence = 1;
  mood_nbin = 0;
  mood_rmax = 0.0;
  mood_center[0] = 0.0;
  mood_center[1] = 0.0;
  mood_center[2] = 0.0;
  mood_log_open = false;
  pbval_mood = nullptr;
  nimages_thispack = 0;
  nimg_send_thispack = 0;
  if (feedback) {
    if (!pmy_pack->pmesh->three_d) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl
                << "<particles> feedback = true requires a 3D mesh (the deposition"
                << std::endl
                << "kernel and the Z4c solver are 3D)." << std::endl;
      std::exit(EXIT_FAILURE);
    }
    if (pmy_pack->pz4c == nullptr) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl
                << "<particles> feedback = true requires a <z4c> block: the Z4c solver"
                << std::endl
                << "is the only Tmunu consumer (a static ADM/flat metric cannot respond)."
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
    if (pmy_pack->pdyngr != nullptr) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl
                << "<particles> feedback = true with dynamical GR(M)HD is not supported:"
                << std::endl
                << "the fluid SetTmunu *sets* Tmunu (two writers); the fluid+particle"
                << std::endl
                << "merge is a future stage. Remove <mhd> or set feedback=false."
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
    // Cross-rank cloud shares are transported as ghost-image records and merged into
    // the receiver's canonical deposit pass. Static cross-level shares either restrict
    // conservatively from the finest touched level or use target-native deposition.
    Kokkos::realloc(tmunu_images, 1);
    Kokkos::realloc(tmunu_nimg, 2);
    Kokkos::realloc(tmunu_img_send, 1);
    Kokkos::realloc(tmunu_psums, 10);
    Kokkos::realloc(tmunu_csums, 10);

    std::string scheme =
        pin->GetOrAddString("particles", "cross_level_deposit", "conservative");
    if (scheme.compare("conservative") == 0) {
      xlevel_deposit = CrossLevelDeposit::conservative;
    } else if (scheme.compare("native") == 0) {
      xlevel_deposit = CrossLevelDeposit::native;
    } else {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<particles> cross_level_deposit = '" << scheme
                << "' not recognized; use 'conservative' or 'native'." << std::endl;
      std::exit(EXIT_FAILURE);
    }

    MoodAllocate(pin);
  }

  // Dynamic AMR relabels and redistributes particles for both kinematic and feedback
  // runs. After every topology change Tmunu is re-deposited on the new grid before the
  // next Z4c RHS; the dynamical-GR(M)HD two-writer restriction above remains unchanged.

  // Particles crossing any non-periodic mesh boundary are DESTROYED (Stage 3c). For
  // outflow/diode/user faces that is the physically expected behavior; for reflect or
  // inflow faces it is not (reflected/injected particle BCs are unimplemented), so warn
  // once at startup (user decision 2026-06-11: destroy-with-warning, not fatal).
  if (global_variable::my_rank == 0) {
    for (int f=0; f<6; ++f) {
      BoundaryFlag bc = pmy_pack->pmesh->mesh_bcs[f];
      if (bc == BoundaryFlag::reflect || bc == BoundaryFlag::inflow) {
        std::cout << "### WARNING in " << __FILE__ << " at line " << __LINE__ << std::endl
                  << "reflect/inflow mesh boundaries are not implemented for particles;"
                  << std::endl
                  << "particles crossing them will be DESTROYED (reason=exit)."
                  << std::endl;
        break;
      }
    }
  }

  // Particle real data uses the contiguous layout {IPM,IPEN,IPX,IPVX,IPY,IPVY,IPZ,IPVZ}:
  // dimension-independent scalars first, then position+velocity with the z-pair last so a
  // 2D problem can drop it (8 reals in 3D, 6 in 2D). int data = {PGID,PTAG}.
  nrdata = (pmy_pack->pmesh->three_d) ? (IPVZ+1) : (IPVY+1);
  nidata = 2;

  // populate particles: on restart the ProblemGenerator restart constructor restores them
  // (allocate empty here); otherwise load from an HDF5 file (init=file) or create ppc
  // particles-per-cell (init=ppc, filled by the problem generator).
  std::string init = pin->GetOrAddString("particles","init","ppc");
  if (pmy_pack->pmesh->is_restart) {
    nprtcl_thispack = 0;
    Kokkos::realloc(prtcl_rdata, nrdata, nprtcl_thispack);
    Kokkos::realloc(prtcl_idata, nidata, nprtcl_thispack);
  } else if (init.compare("ppc") == 0) {
    // number of particles as a real (ppc can be < 1), then cast to integer
    Real ppc = pin->GetOrAddReal("particles","ppc",1.0);
    auto &indcs = pmy_pack->pmesh->mb_indcs;
    int ncells = indcs.nx1*indcs.nx2*indcs.nx3;
    Real r_npart = ppc*static_cast<Real>((pmy_pack->nmb_thispack)*ncells);
    nprtcl_thispack = static_cast<int>(r_npart);
    Kokkos::realloc(prtcl_rdata, nrdata, nprtcl_thispack);
    Kokkos::realloc(prtcl_idata, nidata, nprtcl_thispack);
  } else if (init.compare("file") == 0) {
    std::string fname = pin->GetString("particles","prtcl_init_file");
    read_prtcl_table(fname.c_str());   // sets nprtcl_thispack and reallocs the arrays
  } else if (init.compare("pgen") == 0) {
    // particles are created by the problem generator (e.g. part_crossing): allocate empty
    // here; the pgen reallocs/fills the arrays, assigns tags, and refreshes the Mesh
    // particle counts (it runs after AddCoordinatesAndPhysics counted zero particles)
    nprtcl_thispack = 0;
    Kokkos::realloc(prtcl_rdata, nrdata, nprtcl_thispack);
    Kokkos::realloc(prtcl_idata, nidata, nprtcl_thispack);
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<particles> init = '" << init << "' not recognized (use ppc|file|pgen)"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }

  // allocate boundary object
  pbval_part = new ParticlesBoundaryValues(this, pin);

  // Allocate the previous-step field/metric snapshots used by the GR Boris pusher. Sized
  // to the full per-MeshBlock cell extent (incl. ghosts), matching the arrays they
  // snapshot so the per-step Kokkos::deep_copy is extent-correct. adm_last keeps the full
  // nadm in both the ADM-only and Z4c cases (the lapse/shift-from-Z4c split is a Stage-4
  // refinement).
  if (pusher == ParticlesPusher::gr_boris) {
    auto &indcs = pmy_pack->pmesh->mb_indcs;
    int ncells1 = indcs.nx1 + 2*(indcs.ng);
    int ncells2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*(indcs.ng)) : 1;
    int ncells3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*(indcs.ng)) : 1;
    int nmb = std::max((pmy_pack->nmb_thispack), (pmy_pack->pmesh->nmb_maxperrank));

    if (pmy_pack->pmhd != nullptr) {
      int nvar = pmy_pack->pmhd->nmhd + pmy_pack->pmhd->nscalars;
      Kokkos::realloc(w0_last, nmb, nvar, ncells3, ncells2, ncells1);
      Kokkos::realloc(bcc0_last, nmb, 3, ncells3, ncells2, ncells1);
    }
    // match the actual ADM storage extent (full nadm, or nadm-4 when Z4c supplies the
    // lapse/shift) so the per-step deep_copy into adm_last is always extent-correct
    int nadm_store = pmy_pack->padm->u_adm.extent_int(1);
    Kokkos::realloc(adm_last, nmb, nadm_store, ncells3, ncells2, ncells1);
    if (pmy_pack->pz4c != nullptr) {
      int nz4c = pmy_pack->pz4c->nz4c;
      Kokkos::realloc(z4c_last, nmb, nz4c, ncells3, ncells2, ncells1);
    }
  }
}

//----------------------------------------------------------------------------------------
// destructor

Particles::~Particles() {
  // ~ParticlesBoundaryValues frees the particle MPI communicator; without this delete
  // it never ran (matches the Hydro/MHD convention of deleting their bvals)
  delete pbval_part;
  if (pbval_mood != nullptr) {delete pbval_mood;}
}

//----------------------------------------------------------------------------------------
//! \fn int Particles::FindContainingMeshBlock
//! \brief return the local MeshBlock index whose bounding box contains (x,y,z) using a
//! half-open [min,max) convention, or -1 if none on this rank. The z- (and in 1D, y-)
//! test is skipped when the problem is not three_d (multi_d), where xNmin==xNmax.
//! Host-side; used by the HDF5 reader and the restart reader to assign loaded particles
//! to MeshBlocks.

int Particles::FindContainingMeshBlock(Real x, Real y, Real z) const {
  int nmb = pmy_pack->nmb_thispack;
  bool multi_d = pmy_pack->pmesh->multi_d;
  bool three_d = pmy_pack->pmesh->three_d;
  auto &size = pmy_pack->pmb->mb_size;
  for (int m=0; m<nmb; ++m) {
    if (x < size.h_view(m).x1min || x >= size.h_view(m).x1max) {continue;}
    if (multi_d && (y < size.h_view(m).x2min || y >= size.h_view(m).x2max)) {continue;}
    if (three_d && (z < size.h_view(m).x3min || z >= size.h_view(m).x3max)) {continue;}
    return m;
  }
  return -1;
}

//----------------------------------------------------------------------------------------
// CreateParticleTags()
// Assigns tags to particles (unique integer).  Note that tracked particles are always
// those with tag numbers less than ntrack.

void Particles::CreateParticleTags(ParameterInput *pin) {
  // file-loaded particles already carry globally-unique file-index tags (read_particle),
  // and pgen-initialized particles get tags from the problem generator; do not overwrite
  // them with the decomposition-dependent index_order/rank_order tags (a given physical
  // particle must keep the same tag regardless of the MPI rank count).
  std::string init = pin->GetOrAddString("particles","init","ppc");
  if (init.compare("file") == 0 || init.compare("pgen") == 0) {return;}

  std::string assign = pin->GetOrAddString("particles","assign_tag","index_order");

  // tags are assigned sequentially within this rank, starting at 0 with rank=0
  if (assign.compare("index_order") == 0) {
    int tagstart = 0;
    for (int n=1; n<=global_variable::my_rank; ++n) {
      tagstart += pmy_pack->pmesh->nprtcl_eachrank[n-1];
    }

    auto &pi = prtcl_idata;
    par_for("ptags",DevExeSpace(),0,(nprtcl_thispack-1),
    KOKKOS_LAMBDA(const int p) {
      pi(PTAG,p) = tagstart + p;
    });

  // tags are assigned sequentially across ranks
  } else if (assign.compare("rank_order") == 0) {
    int myrank = global_variable::my_rank;
    int nranks = global_variable::nranks;
    auto &pi = prtcl_idata;
    par_for("ptags",DevExeSpace(),0,(nprtcl_thispack-1),
    KOKKOS_LAMBDA(const int p) {
      pi(PTAG,p) = myrank + nranks*p;
    });

  // tag algorithm not recognized, so quit with error
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Particle tag assignment type = '" << assign << "' not recognized"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

} // namespace particles
