/* -*- c++ -*- ----------------------------------------------------------
   Copyright 2025 Yongchao Wu
   This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
   If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

   mirap: pair_style mirap/torch, a MIRAP model exported as an AOTInductor
   package (mirap export_pt2), run through libtorch.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(mirap/torch,PairMIRAPTorch);
// clang-format on
#else

#ifndef LMP_PAIR_MIRAP_TORCH_H
#define LMP_PAIR_MIRAP_TORCH_H

#include "pair.h"

#include <memory>
#include <string>
#include <vector>

namespace at {
class Tensor;
}
namespace torch {
namespace inductor {
class AOTIModelPackageLoader;
}
}    // namespace torch

namespace LAMMPS_NS {

class PairMIRAPTorch : public Pair {
 public:
  PairMIRAPTorch(class LAMMPS *);
  ~PairMIRAPTorch() override;
  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override;
  int pack_forward_comm(int, int *, double *, int, int *) override;
  void unpack_forward_comm(int, int, double *) override;
  int pack_reverse_comm(int, int, double *) override;
  void unpack_reverse_comm(int, int *, double *) override;

  // the ghost exchange of the package's operators (mirap::ghost_exchange / ghost_reverse)
  at::Tensor exchange_rows(const at::Tensor &x, bool reverse);
  struct Exchange;
  std::unique_ptr<Exchange> ex;    // its state during a step

 protected:
  std::unique_ptr<torch::inductor::AOTIModelPackageLoader> loader;
  std::string package;
  std::vector<std::string> elements;    // the model's elements, in its type order
  std::vector<int> type_map;            // LAMMPS type -> model element (-1: not mapped)
  double rc_rad, rc_ang, rc_x, rc_max;
  int exchange_width;                   // the widest rows the model exchanges (0: none)
  int device;                           // the GPU of this rank
  bool has_x, gpu, fp64;

  void allocate();
};

}    // namespace LAMMPS_NS

#endif
#endif
