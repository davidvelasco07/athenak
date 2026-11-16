//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file projection.cpp
//! \brief Full-domain surface density and mass-weighted Cartesian vector projections.

#include <sys/stat.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "coordinates/coordinates.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "mesh/mesh.hpp"
#include "outputs.hpp"
#include "utils/ordered_reduce.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

ProjectionOutput::ProjectionOutput(ParameterInput *pin, Mesh *pm, OutputParameters op) :
    BaseTypeOutput(pin, pm, op) {
  auto *pack = pm->pmb_pack;
  auto *coord = pack->pcoord;
  if (!pm->three_d || pm->multilevel ||
      coord->is_special_relativistic || coord->is_general_relativistic ||
      coord->is_dynamical_relativistic || pack->pionn != nullptr ||
      ((pack->phydro == nullptr) == (pack->pmhd == nullptr))) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "Projection output requires uniform 3D Newtonian hydro "
              << "or MHD with a single fluid" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (op.include_gzs || op.gid != -1 || op.slice1 || op.slice2 || op.slice3) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "Projection output requires the full domain without "
              << "ghost zones, gid selection, or slices" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (global_variable::my_rank == 0) mkdir("proj", 0775);
}

// Sum each block's line-of-sight cells into a tile, add the tiles of the blocks that
// share a line of sight in ascending block order, and assemble the image on rank 0.
// Only the tiles travel between ranks (OrderedReduceToRoot); rank 0 alone holds an image.
void ProjectionOutput::CalculateProjection(Mesh *pm, int axis) {
  auto *pack = pm->pmb_pack;
  bool mhd = pack->pmhd != nullptr;
  int nfield = mhd ? 7 : 4;
  int fast_axis = axis == 0 ? 1 : 0;
  int slow_axis = axis == 2 ? 1 : 2;
  int counts[3] = {pm->mesh_indcs.nx1, pm->mesh_indcs.nx2, pm->mesh_indcs.nx3};
  int block_counts[3] = {pm->mb_indcs.nx1, pm->mb_indcs.nx2, pm->mb_indcs.nx3};
  int starts[3] = {pm->mb_indcs.is, pm->mb_indcs.js, pm->mb_indcs.ks};
  Real lengths[3] = {pm->mesh_size.x1max - pm->mesh_size.x1min,
                       pm->mesh_size.x2max - pm->mesh_size.x2min,
                       pm->mesh_size.x3max - pm->mesh_size.x3min};
  int nfast = counts[fast_axis], nslow = counts[slow_axis];
  int block_fast = block_counts[fast_axis], block_slow = block_counts[slow_axis];
  int nline = block_counts[axis];
  int is = starts[0], js = starts[1], ks = starts[2];
  Real dl = lengths[axis]/counts[axis];
  int nmb = pack->nmb_thispack;

  auto u = mhd ? pack->pmhd->u0 : pack->phydro->u0;
  DvceArray5D<Real> bcc;
  if (mhd) bcc = pack->pmhd->bcc0;

  DvceArray4D<Real> tiles("projection_tiles", nmb, nfield, block_slow, block_fast);
  par_for("projection_sum", DevExeSpace(), 0, nmb-1, 0, block_slow-1, 0, block_fast-1,
    KOKKOS_LAMBDA(int m, int slow, int fast) {
      Real column[7] = {};
      for (int line=0; line<nline; ++line) {
        int i = is + (axis == 0 ? line : fast);
        int j = js + (axis == 0 ? fast : (axis == 1 ? line : slow));
        int k = ks + (axis == 2 ? line : slow);
        Real rho = u(m,IDN,k,j,i);
        column[0] += rho*dl;
        for (int c=0; c<3; ++c) {
          column[1+c] += u(m,IM1+c,k,j,i)*dl;
          if (mhd) column[4+c] += rho*bcc(m,c,k,j,i)*dl;
        }
      }
      for (int f=0; f<nfield; ++f) {
        tiles(m,f,slow,fast) = column[f];
      }
    });
  auto tiles_host = Kokkos::create_mirror_view_and_copy(HostMemSpace(), tiles);

  // One slot per column of blocks along the line of sight. Blocks are added in
  // global-ID order, which on a uniform mesh is ascending position along that line.
  int nblock_fast = nfast/block_fast, nblock_slow = nslow/block_slow;
  int tile_size = nfield*block_slow*block_fast;
  std::vector<OrderedReduceRow> rows(nmb);
  for (int m=0; m<nmb; ++m) {
    int gid = pack->pmb->mb_gid.h_view(m);
    auto loc = pm->lloc_eachmb[gid];
    int logical[3] = {loc.lx1, loc.lx2, loc.lx3};
    rows[m].slot = logical[slow_axis]*nblock_fast + logical[fast_axis];
    rows[m].key = gid;
    rows[m].data = tiles_host.data() + static_cast<std::size_t>(m)*tile_size;
  }
  bool root = global_variable::my_rank == 0;
  std::vector<Real> columns;
  if (root) columns.resize(static_cast<std::size_t>(nblock_slow)*nblock_fast*tile_size);
  OrderedReduceToRoot(rows, nblock_slow*nblock_fast, tile_size,
                      root ? columns.data() : nullptr);
  if (!root) return;

  // Place the summed tiles in the image [field, slow, fast] and normalize by the surface
  // density.
  std::size_t pixels = static_cast<std::size_t>(nslow)*nfast;
  image.resize(nfield*pixels);
  for (int bs=0; bs<nblock_slow; ++bs) {
    for (int bf=0; bf<nblock_fast; ++bf) {
      const Real *tile = columns.data()
                         + (static_cast<std::size_t>(bs)*nblock_fast + bf)*tile_size;
      for (int f=0; f<nfield; ++f) {
        for (int slow=0; slow<block_slow; ++slow) {
          const Real *src = tile
                            + (static_cast<std::size_t>(f)*block_slow + slow)*block_fast;
          Real *dst = image.data() + f*pixels
                      + (static_cast<std::size_t>(bs)*block_slow + slow)*nfast
                      + static_cast<std::size_t>(bf)*block_fast;
          std::copy(src, src + block_fast, dst);
        }
      }
    }
  }
  for (int f=1; f<nfield; ++f) {
    for (std::size_t n=0; n<pixels; ++n) {
      image[f*pixels + n] /= image[n];
    }
  }
}

void ProjectionOutput::WriteOutputFile(Mesh *pm, ParameterInput *pin) {
  IOWrapper projfile;
  int nfield = pm->pmb_pack->pmhd == nullptr ? 4 : 7;
  if (global_variable::my_rank == 0) {
    std::ostringstream filename;
    filename << "proj/" << out_params.file_basename << '.'
             << std::setw(5) << std::setfill('0') << out_params.file_number << ".proj";
    projfile.Open(filename.str().c_str(), IOWrapper::FileMode::write, true);
    std::uint16_t endian = 1;
    const char *byte_order = *reinterpret_cast<unsigned char*>(&endian) ? "little" : "big";
    std::ostringstream parameters;
    pin->ParameterDump(parameters);
    std::string parameter_dump = parameters.str();
    std::ostringstream header;
    header << "Athena projection output version=1.0\n"
           << "  size of preheader=11\n" << std::setprecision(17)
           << "  time=" << pm->time << '\n'
           << "  cycle=" << pm->ncycle << '\n'
           << "  output number=" << out_params.file_number << '\n'
           << "  size of variable=" << sizeof(Real) << '\n'
           << "  byte order=" << byte_order << '\n'
           << "  number of axes=3\n"
           << "  root grid size=" << pm->mesh_indcs.nx1 << ' ' << pm->mesh_indcs.nx2
           << ' ' << pm->mesh_indcs.nx3 << '\n'
           << "  domain left edge=" << pm->mesh_size.x1min << ' ' << pm->mesh_size.x2min
           << ' ' << pm->mesh_size.x3min << '\n'
           << "  domain right edge=" << pm->mesh_size.x1max << ' ' << pm->mesh_size.x2max
           << ' ' << pm->mesh_size.x3max << '\n'
           << "  feature flags=" << (nfield == 7 ? 1 : 0) << '\n'
           << "  number of variables=" << nfield << '\n'
           << "  variables: surface_density velocity_mass_weighted_x "
           << "velocity_mass_weighted_y velocity_mass_weighted_z";
    if (nfield == 7) {
      header << " bfield_mass_weighted_x bfield_mass_weighted_y bfield_mass_weighted_z";
    }
    header << "\n  header offset=" << parameter_dump.size() << '\n';
    std::string prefix = header.str();
    projfile.Write_any_type(prefix.data(), prefix.size(), "byte", true);
    projfile.Write_any_type(parameter_dump.data(), parameter_dump.size(), "byte", true);
  }
  for (int axis=0; axis<3; ++axis) {
    CalculateProjection(pm, axis);
    if (global_variable::my_rank == 0) {
      std::size_t pixels = image.size()/nfield;
      for (int f=0; f<nfield; ++f) {
        projfile.Write_any_type(image.data()+f*pixels, pixels, "Real", true);
      }
    }
  }
  if (global_variable::my_rank == 0) projfile.Close(true);
  out_params.file_number++;
  if (out_params.last_time < 0.0) {
    out_params.last_time = pm->time;
  } else {
    out_params.last_time += out_params.dt;
  }
  pin->SetInteger(out_params.block_name, "file_number", out_params.file_number);
  pin->SetReal(out_params.block_name, "last_time", out_params.last_time);
}
