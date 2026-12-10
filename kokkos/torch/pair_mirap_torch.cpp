/* ----------------------------------------------------------------------
   Copyright 2025 Yongchao Wu
   This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
   If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

   mirap: pair_style mirap/torch, a MIRAP model exported as an AOTInductor
   package (mirap export_pt2), run through libtorch.

   Per step: the pairs of the owned atoms within the model's largest cutoff
   from a full neighbour list (j an owned atom or a ghost), the types of all
   atoms and the mask of the owned ones. The package returns E_i and
   dE/dr_ij; the forces are F_i += dE/dr_ij, F_j -= dE/dr_ij, which LAMMPS'
   reverse communication adds to the ghosts' owners (newton on); the virial
   follows from f . r (fdotr).

   Models with message layers read the ghosts' features from their owners
   through the operators mirap::ghost_exchange and mirap::ghost_reverse,
   which the package calls and this file registers: on one MPI rank a
   gather of the owners' rows on the device (atom->map), on several ranks
   LAMMPS' forward and reverse communication of the rows.

   pair_style mirap/torch MODEL.pt2
   pair_coeff * * El_1 .. El_ntypes     (the model's element of each type)
------------------------------------------------------------------------- */

#include "pair_mirap_torch.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "update.h"
#include "utils.h"

#include <c10/core/DeviceGuard.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/library.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>

using namespace LAMMPS_NS;

struct PairMIRAPTorch::Exchange {
  torch::Tensor ghost, owner;    // one rank: the ghost rows and their owners' rows (device)
  double *rows = nullptr;        // several ranks: the (nall, width) rows on the host
  int width = 0;
};

// the pair style whose package runs (the operators below answer for it)
static PairMIRAPTorch *active = nullptr;

static torch::Tensor exchange(const torch::Tensor &x, bool reverse);

TORCH_LIBRARY_FRAGMENT(mirap, m)
{
  m.def("ghost_exchange(Tensor x) -> Tensor");
  m.def("ghost_reverse(Tensor g) -> Tensor");
}

TORCH_LIBRARY_IMPL(mirap, CompositeExplicitAutograd, m)
{
  m.impl("ghost_exchange", [](const torch::Tensor &x) { return exchange(x, false); });
  m.impl("ghost_reverse", [](const torch::Tensor &g) { return exchange(g, true); });
}

PairMIRAPTorch::PairMIRAPTorch(LAMMPS *lmp) : Pair(lmp)
{
  single_enable = 0;
  restartinfo = 0;
  one_coeff = 1;
  manybody_flag = 1;
  centroidstressflag = CENTROID_NOTAVAIL;
  rc_rad = rc_ang = rc_x = rc_max = 0.0;
  exchange_width = device = 0;
  has_x = gpu = fp64 = false;
  ex = std::make_unique<Exchange>();
  // PyTorch's GPU allocator with expandable segments (read at its first allocation; a setting of the
  // user's, also under the older names, is kept): the tensors of a step change size with the pair
  // count, and fixed segments fragment
  if (!getenv("PYTORCH_CUDA_ALLOC_CONF") && !getenv("PYTORCH_HIP_ALLOC_CONF"))
    setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True", 0);
}

PairMIRAPTorch::~PairMIRAPTorch()
{
  if (active == this) active = nullptr;
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
  }
}

void PairMIRAPTorch::allocate()
{
  allocated = 1;
  int n = atom->ntypes + 1;
  memory->create(setflag, n, n, "pair:setflag");
  memory->create(cutsq, n, n, "pair:cutsq");
  for (int i = 1; i < n; i++)
    for (int j = i; j < n; j++) setflag[i][j] = 0;
}

void PairMIRAPTorch::settings(int narg, char **arg)
{
  if (narg != 1) error->all(FLERR, "Illegal pair_style mirap/torch command: one argument, the .pt2 package");
  package = arg[0];
  auto meta = torch::inductor::AOTIModelPackageLoader::load_metadata_from_package(package, "model");
  if (meta["format"] != "mirap-pt2 2")
    error->all(FLERR, "pair_style mirap/torch: {} is not a MIRAP package of this version (mirap.export_pt2)",
               package);
  std::istringstream el(meta["elements"]);
  elements.clear();
  for (std::string e; el >> e;) elements.push_back(e);
  if (meta["cutoff_radial_per_type"] != "null" || meta["cutoff_angular_per_type"] != "null")
    error->all(FLERR, "pair_style mirap/torch: per-type cutoffs are not supported yet");
  rc_rad = std::stod(meta["cutoff_radial"]);
  rc_ang = std::stod(meta["cutoff_angular"]);
  rc_x = std::stod(meta["cutoff_x"]);
  has_x = rc_x > 0.0;
  rc_max = std::max(rc_rad, rc_ang);
  exchange_width = std::stoi(meta["exchange_width"]);
  comm_forward = comm_reverse = exchange_width;
  fp64 = meta["dtype"] == "float64";
  gpu = meta["AOTI_DEVICE_KEY"] != "cpu";
  device = 0;
  if (gpu) {
    const int ndev = static_cast<int>(torch::cuda::device_count());
    if (ndev == 0) error->all(FLERR, "pair_style mirap/torch: {} was compiled for a GPU, none is available", package);
    // one GPU per rank: the rank on its node (from the launcher) modulo the GPUs
    int local = comm->me;
    for (const char *v : {"SLURM_LOCALID", "OMPI_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID", "MV2_COMM_WORLD_LOCAL_RANK"})
      if (const char *s = std::getenv(v)) {
        local = std::atoi(s);
        break;
      }
    device = local % ndev;
  }
  loader = std::make_unique<torch::inductor::AOTIModelPackageLoader>(package, "model", false, 1,
                                                                    static_cast<c10::DeviceIndex>(gpu ? device : -1));
  if (comm->me == 0)
    utils::logmesg(lmp, "mirap/torch: {} ({} elements, cutoffs {} / {}{} A, {}, {}{})\n", package,
                   elements.size(), rc_rad, rc_ang, has_x ? fmt::format(" / {}", rc_x) : "",
                   fp64 ? "float64" : "float32", gpu ? "GPU (one per rank)" : "CPU",
                   exchange_width ? fmt::format(", ghost exchange of {} values per atom", exchange_width) : "");
}

void PairMIRAPTorch::coeff(int narg, char **arg)
{
  if (!allocated) allocate();
  int ntypes = atom->ntypes;
  if (narg != 2 + ntypes) error->all(FLERR, "pair_coeff * * needs one element per atom type");
  if (strcmp(arg[0], "*") != 0 || strcmp(arg[1], "*") != 0)
    error->all(FLERR, "pair_coeff for mirap/torch must be * *");
  type_map.assign(ntypes + 1, -1);
  for (int t = 1; t <= ntypes; t++) {
    std::string name = arg[1 + t];
    if (name == "NULL") continue;
    auto it = std::find(elements.begin(), elements.end(), name);
    if (it == elements.end()) error->all(FLERR, "pair_coeff: element {} is not in the model", name);
    type_map[t] = static_cast<int>(it - elements.begin());
  }
  for (int i = 1; i <= ntypes; i++)
    for (int j = i; j <= ntypes; j++) setflag[i][j] = (type_map[i] >= 0 && type_map[j] >= 0) ? 1 : 0;
}

void PairMIRAPTorch::init_style()
{
  if (force->newton_pair == 0) error->all(FLERR, "pair_style mirap/torch requires newton pair on");
  if (strcmp(update->unit_style, "metal") != 0) error->all(FLERR, "pair_style mirap/torch requires units metal");
  if (exchange_width && comm->nprocs == 1 && atom->map_style == Atom::MAP_NONE)
    error->all(FLERR, "pair_style mirap/torch with message layers on one rank requires an atom map: "
                      "atom_modify map yes");
  neighbor->add_request(this, NeighConst::REQ_FULL);
}

double PairMIRAPTorch::init_one(int, int)
{
  return rc_max;
}

void PairMIRAPTorch::compute(int eflag, int vflag)
{
  ev_init(eflag, vflag);
  if (vflag_atom) error->all(FLERR, "pair_style mirap/torch: no per-atom virial");

  double **x = atom->x, **f = atom->f;
  int *type = atom->type;
  const int nlocal = atom->nlocal, nall = atom->nlocal + atom->nghost;
  const int inum = list->inum;
  int *ilist = list->ilist, *numneigh = list->numneigh, **firstneigh = list->firstneigh;
  const double rr2 = rc_rad * rc_rad, ra2 = rc_ang * rc_ang, rx2 = rc_x * rc_x, rm2 = rc_max * rc_max;

  // the pairs of the owned atoms: vectors, the two atoms, the list memberships
  std::vector<double> rij;
  std::vector<int64_t> pi, pj, rad, ang, xs;
  for (int ii = 0; ii < inum; ii++) {
    const int i = ilist[ii];
    if (type_map[type[i]] < 0) continue;
    const int *jlist = firstneigh[i];
    for (int jj = 0; jj < numneigh[i]; jj++) {
      const int j = jlist[jj] & NEIGHMASK;
      if (type_map[type[j]] < 0) continue;
      const double dx = x[j][0] - x[i][0], dy = x[j][1] - x[i][1], dz = x[j][2] - x[i][2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (r2 >= rm2) continue;
      const int64_t p = static_cast<int64_t>(pi.size());
      rij.insert(rij.end(), {dx, dy, dz});
      pi.push_back(i);
      pj.push_back(j);
      if (r2 < rr2) rad.push_back(p);
      if (r2 < ra2) {
        if (has_x && r2 < rx2) xs.push_back(static_cast<int64_t>(ang.size()));
        ang.push_back(p);
      }
    }
  }
  const int64_t npair = static_cast<int64_t>(pi.size());
  if (nall < 2) error->one(FLERR, "pair_style mirap/torch needs at least two atoms per rank (owned and ghosts)");
  // the package's minimum list lengths (2 pairs, one per list): pairs beyond
  // every cutoff, between atom 0 and itself, contribute exactly zero
  auto dummy = [&]() {
    const int64_t p = static_cast<int64_t>(pi.size());
    rij.insert(rij.end(), {2.0 * rc_max, 0.0, 0.0});
    pi.push_back(0);
    pj.push_back(0);
    return p;
  };
  while (pi.size() < 2) dummy();
  if (rad.empty()) rad.push_back(dummy());
  if (ang.empty()) ang.push_back(dummy());
  if (has_x && xs.empty()) {
    xs.push_back(static_cast<int64_t>(ang.size()));
    ang.push_back(dummy());
  }

  const auto dev = gpu ? torch::Device(torch::kCUDA, static_cast<c10::DeviceIndex>(device)) : torch::Device(torch::kCPU);
  const auto fdt = fp64 ? torch::kFloat64 : torch::kFloat32;
  c10::OptionalDeviceGuard guard;    // this rank's GPU is the current device
  if (gpu) guard.reset_device(dev);
  auto lt = torch::TensorOptions().dtype(torch::kInt64);
  auto vec64 = [&](std::vector<int64_t> &v) {
    return torch::from_blob(v.data(), {static_cast<int64_t>(v.size())}, lt).to(dev);
  };
  std::vector<int64_t> types(nall);
  std::vector<double> own(nall, 0.0);
  for (int i = 0; i < nall; i++) types[i] = std::max(type_map[type[i]], 0);
  for (int i = 0; i < nlocal; i++) own[i] = 1.0;

  // one rank: the ghosts' owners for the exchange
  std::vector<int64_t> ghost, owner;
  if (exchange_width && comm->nprocs == 1) {
    tagint *tag = atom->tag;
    for (int k = nlocal; k < nall; k++) {
      const int o = atom->map(tag[k]);
      if (o < 0 || o >= nlocal) error->one(FLERR, "mirap/torch: the owner of a ghost atom is not on this rank");
      ghost.push_back(k);
      owner.push_back(o);
    }
    ex->ghost = vec64(ghost);
    ex->owner = vec64(owner);
  }

  auto dt64 = torch::TensorOptions().dtype(torch::kFloat64);
  std::vector<torch::Tensor> in;
  in.push_back(torch::from_blob(rij.data(), {static_cast<int64_t>(pi.size()), 3}, dt64).to(dev, fdt));
  in.push_back(vec64(pi));
  in.push_back(vec64(pj));
  in.push_back(vec64(types));
  in.push_back(torch::from_blob(own.data(), {nall}, dt64).to(dev, fdt));
  in.push_back(vec64(rad));
  in.push_back(vec64(ang));
  if (has_x) in.push_back(vec64(xs));
  active = this;
  auto out = loader->run(in);
  active = nullptr;
  auto ei = out[0].to(torch::kCPU, torch::kFloat64).contiguous();
  auto g = out[1].to(torch::kCPU, torch::kFloat64).contiguous();
  const double *pe = ei.data_ptr<double>(), *pg = g.data_ptr<double>();

  for (int64_t p = 0; p < npair; p++) {
    const int i = static_cast<int>(pi[p]), j = static_cast<int>(pj[p]);
    for (int d = 0; d < 3; d++) {
      f[i][d] += pg[3 * p + d];
      f[j][d] -= pg[3 * p + d];
    }
  }
  for (int ii = 0; ii < inum; ii++) {
    const int i = ilist[ii];
    if (type_map[type[i]] < 0) continue;
    if (eflag_global) eng_vdwl += pe[i];
    if (eflag_atom) eatom[i] += pe[i];
  }
  if (vflag_fdotr) virial_fdotr_compute();
}

/* ----------------------------------------------------------------------
   the exchange operators: x (nall, width) with the ghost rows replaced by
   their owners' rows; reverse: the ghosts' rows added to their owners',
   the ghost rows zero
------------------------------------------------------------------------- */

static torch::Tensor exchange(const torch::Tensor &x, bool reverse)
{
  if (!active) throw std::runtime_error("mirap::ghost_exchange called outside pair_style mirap/torch");
  return active->exchange_rows(x, reverse);
}

torch::Tensor PairMIRAPTorch::exchange_rows(const torch::Tensor &x, bool reverse)
{
  const int nlocal = atom->nlocal;
  if (comm->nprocs == 1) {
    auto out = x.clone();
    if (!ex->ghost.defined() || ex->ghost.numel() == 0) return out;
    if (!reverse) {
      out.index_copy_(0, ex->ghost, x.index_select(0, ex->owner));
    } else {
      out.index_add_(0, ex->owner, x.index_select(0, ex->ghost));
      out.index_fill_(0, ex->ghost, 0.0);
    }
    return out;
  }
  const int width = static_cast<int>(x.size(1));
  if (width > exchange_width) error->one(FLERR, "mirap/torch: exchanged rows wider than the package declares");
  // a copy (the operator must not write to or return its input)
  auto h = x.to(torch::kCPU, torch::kFloat64, false, true).contiguous();
  ex->rows = h.data_ptr<double>();
  ex->width = width;
  if (!reverse) {
    comm->forward_comm(this, width);
  } else {
    comm->reverse_comm(this, width);
    h.narrow(0, nlocal, h.size(0) - nlocal).zero_();
  }
  ex->rows = nullptr;
  return h.to(x.device(), x.scalar_type());
}

int PairMIRAPTorch::pack_forward_comm(int n, int *list, double *buf, int, int *)
{
  const int w = ex->width;
  for (int k = 0; k < n; k++) std::memcpy(buf + k * w, ex->rows + static_cast<int64_t>(list[k]) * w, w * sizeof(double));
  return n * w;
}

void PairMIRAPTorch::unpack_forward_comm(int n, int first, double *buf)
{
  const int w = ex->width;
  std::memcpy(ex->rows + static_cast<int64_t>(first) * w, buf, static_cast<size_t>(n) * w * sizeof(double));
}

int PairMIRAPTorch::pack_reverse_comm(int n, int first, double *buf)
{
  const int w = ex->width;
  std::memcpy(buf, ex->rows + static_cast<int64_t>(first) * w, static_cast<size_t>(n) * w * sizeof(double));
  return n * w;
}

void PairMIRAPTorch::unpack_reverse_comm(int n, int *list, double *buf)
{
  const int w = ex->width;
  for (int k = 0; k < n; k++) {
    double *row = ex->rows + static_cast<int64_t>(list[k]) * w;
    for (int c = 0; c < w; c++) row[c] += buf[k * w + c];
  }
}
