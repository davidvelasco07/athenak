#ifndef UTILS_ORDERED_REDUCE_HPP_
#define UTILS_ORDERED_REDUCE_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ordered_reduce.hpp
//! \brief Sum rows of Reals held by different MPI ranks into numbered slots, in a fixed
//! order, and deliver the sums to rank 0.

#include <cstdint>
#include <vector>

#include "athena.hpp"

//! \struct OrderedReduceRow
//! \brief One row to be added into slot `slot`. Within a slot, rows are added in
//! ascending `key` order starting from zero, whichever rank holds them and in whatever
//! order messages arrive. Keys must be unique within a slot across all ranks.
struct OrderedReduceRow {
  int slot;
  std::int64_t key;
  const Real *data;  // len values in host memory, valid until the call returns
};

//! \fn void OrderedReduceToRoot()
//! \brief result[slot*len + n] = sum over the rows of that slot of data[n].
//!
//! Collective: every rank must call it, with the same nslot and len. result holds
//! nslot*len values and is written on rank 0 only (other ranks may pass nullptr); slots
//! without rows are zero. Unlike MPI_Allreduce over a dense (nslot x len) buffer, only
//! rows that exist are communicated: each slot is summed on rank (slot % nranks) and the
//! sum is then sent to rank 0.
void OrderedReduceToRoot(const std::vector<OrderedReduceRow> &rows, int nslot, int len,
                         Real *result);

#endif // UTILS_ORDERED_REDUCE_HPP_
