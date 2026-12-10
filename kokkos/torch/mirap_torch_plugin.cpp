// Copyright 2025 Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
/* mirap: the LAMMPS plugin of pair_style mirap/torch (plugin load mirap_torch.so). */

#include "lammpsplugin.h"
#include "version.h"

#include "pair_mirap_torch.h"

using namespace LAMMPS_NS;

static Pair *mirap_torch_creator(LAMMPS *lmp)
{
  return new PairMIRAPTorch(lmp);
}

extern "C" void lammpsplugin_init(void *lmp, void *handle, void *regfunc)
{
  lammpsplugin_t plugin;
  auto register_plugin = (lammpsplugin_regfunc) regfunc;
  plugin.version = LAMMPS_VERSION;
  plugin.style = "pair";
  plugin.name = "mirap/torch";
  plugin.info = "MIRAP models exported with mirap.export_pt2 (AOTInductor)";
  plugin.author = "Yongchao Wu";
  plugin.creator.v1 = (lammpsplugin_factory1 *) &mirap_torch_creator;
  plugin.handle = handle;
  (*register_plugin)(&plugin, lmp);
}
