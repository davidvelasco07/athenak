//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ordered_reduce.cpp
//! \brief Sum rows of Reals held by different MPI ranks into numbered slots, in a fixed
//! order, and deliver the sums to rank 0.

#include "utils/ordered_reduce.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "globals.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace {
struct Entry {
  int slot;
  std::int64_t key;
  const Real *data;
};

[[noreturn]] void Fail(const char *message) {
  std::cerr << "### FATAL ERROR in OrderedReduceToRoot: " << message << std::endl;
#if MPI_PARALLEL_ENABLED
  MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
#endif
  std::exit(EXIT_FAILURE);
}

#if MPI_PARALLEL_ENABLED
// A private communicator: these messages cannot match a receive posted anywhere else.
MPI_Comm ReduceComm() {
  static MPI_Comm comm = MPI_COMM_NULL;
  if (comm == MPI_COMM_NULL) MPI_Comm_dup(MPI_COMM_WORLD, &comm);
  return comm;
}
#endif
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn void OrderedReduceToRoot()
//! \brief See ordered_reduce.hpp. Messages between one pair of ranks carry one tag per
//! kind, so MPI's non-overtaking rule matches them to receives in the order posted.

void OrderedReduceToRoot(const std::vector<OrderedReduceRow> &rows, int nslot, int len,
                         Real *result) {
  const int nranks = global_variable::nranks;
  const int me = global_variable::my_rank;
  if (nslot <= 0 || len <= 0) return;
  if (me == 0 && result == nullptr) Fail("rank 0 needs a result buffer");
  for (const auto &row : rows) {
    if (row.slot < 0 || row.slot >= nslot) Fail("row slot out of range");
  }
  const std::size_t width = static_cast<std::size_t>(len);

  // ---- 1. Move every row to the rank that sums its slot, rank (slot % nranks).
  std::vector<Entry> mine;
#if MPI_PARALLEL_ENABLED
  const MPI_Comm comm = ReduceComm();
  const int tag_head = 1, tag_row = 2, tag_sum = 3;
  std::vector<int> nsend(nranks, 0), nrecv(nranks, 0);
  for (const auto &row : rows) ++nsend[row.slot % nranks];
  MPI_Alltoall(nsend.data(), 1, MPI_INT, nrecv.data(), 1, MPI_INT, comm);

  std::vector<std::vector<std::int64_t>> send_head(nranks), recv_head(nranks);
  std::vector<std::vector<Real>> recv_rows(nranks);
  std::vector<MPI_Request> requests;
  for (int r=0; r<nranks; ++r) {
    if (r == me || nrecv[r] == 0) continue;
    recv_head[r].resize(2*static_cast<std::size_t>(nrecv[r]));
    recv_rows[r].resize(nrecv[r]*width);
    requests.emplace_back();
    MPI_Irecv(recv_head[r].data(), 2*nrecv[r], MPI_INT64_T, r, tag_head, comm,
              &requests.back());
    for (int q=0; q<nrecv[r]; ++q) {
      requests.emplace_back();
      MPI_Irecv(recv_rows[r].data() + q*width, len, MPI_ATHENA_REAL, r, tag_row, comm,
                &requests.back());
    }
  }
  for (const auto &row : rows) {
    const int owner = row.slot % nranks;
    if (owner == me) {
      mine.push_back({row.slot, row.key, row.data});
    } else {
      send_head[owner].push_back(row.slot);
      send_head[owner].push_back(row.key);
    }
  }
  for (int r=0; r<nranks; ++r) {
    if (r == me || nsend[r] == 0) continue;
    requests.emplace_back();
    MPI_Isend(send_head[r].data(), 2*nsend[r], MPI_INT64_T, r, tag_head, comm,
              &requests.back());
  }
  for (const auto &row : rows) {  // same order as the headers
    const int owner = row.slot % nranks;
    if (owner == me) continue;
    requests.emplace_back();
    MPI_Isend(row.data, len, MPI_ATHENA_REAL, owner, tag_row, comm, &requests.back());
  }
  MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
  for (int r=0; r<nranks; ++r) {
    for (int q=0; q<nrecv[r] && r != me; ++q) {
      mine.push_back({static_cast<int>(recv_head[r][2*q]), recv_head[r][2*q+1],
                      recv_rows[r].data() + q*width});
    }
  }
#else
  for (const auto &row : rows) mine.push_back({row.slot, row.key, row.data});
#endif

  // ---- 2. Sum the rows of each slot in key order, starting from zero.
  std::sort(mine.begin(), mine.end(), [](const Entry &a, const Entry &b) {
    return (a.slot != b.slot) ? (a.slot < b.slot) : (a.key < b.key);
  });
  // This rank sums slots me, me+nranks, ...; rank 0 sums straight into the result.
  const int nown = (me < nslot) ? (nslot - me + nranks - 1)/nranks : 0;
  std::vector<Real> sums;
  if (me == 0) {
    std::fill(result, result + nslot*width, 0.0);
  } else {
    sums.assign(nown*width, 0.0);
  }
  for (const auto &entry : mine) {
    Real *sum = (me == 0) ? result + entry.slot*width
                          : sums.data() + (entry.slot/nranks)*width;
    for (int n=0; n<len; ++n) sum[n] += entry.data[n];
  }

  // ---- 3. Deliver the sums to rank 0, one message per slot.
#if MPI_PARALLEL_ENABLED
  requests.clear();
  if (me == 0) {
    for (int slot=0; slot<nslot; ++slot) {
      if (slot % nranks == 0) continue;
      requests.emplace_back();
      MPI_Irecv(result + slot*width, len, MPI_ATHENA_REAL, slot % nranks, tag_sum, comm,
                &requests.back());
    }
  } else {
    for (int q=0; q<nown; ++q) {
      requests.emplace_back();
      MPI_Isend(sums.data() + q*width, len, MPI_ATHENA_REAL, 0, tag_sum, comm,
                &requests.back());
    }
  }
  MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
#endif
}
