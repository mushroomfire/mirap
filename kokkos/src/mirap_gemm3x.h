/* ----------------------------------------------------------------------
   Copyright 2025 Yongchao Wu
   This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
   If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

   mirap/kk: the FP32 fitting GEMMs as 3xTF32 on tensor cores
   (mirap_gemm3x.cu, compiled for sm_80 and sm_90a with the CUTLASS / CuTe
   headers: -D MIRAP_CUTLASS_DIR=<cutlass checkout>). Plain CUDA, no Kokkos.

   C (m x n) = A (m x k) op(B) (+ C), column-major. Each operand is split
   into two TF32 parts, three tensor-core products per k8 step. Hopper: our
   wgmma kernel (B split once per matrix, cached; A in registers; each k tile
   of 32 summed from zero and added to FP32 registers, as the tensor cores
   truncate their sums). Ampere / Ada: CUTLASS's sm80 3xTF32 GEMM.
------------------------------------------------------------------------- */

#ifndef MIRAP_GEMM3X_H
#define MIRAP_GEMM3X_H

#include <cuda_runtime.h>

namespace mirap_gemm3x {

struct Cache;    // the split weight matrices and the TMA descriptors of the shapes seen

// true: the current device has a kernel here (compute capability 9.0, or 8.x)
bool supported();
Cache *create();
void destroy(Cache *c);
// the weights changed (new model, merged experts): the split copies are dropped
void reset(Cache *c);
// C = A op(B) (+ C if beta); op(B) = B^T (B n x k, ldb) if tb, else B (k x n, ldb).
// false: not done here (alignment; the caller uses cuBLAS)
bool gemm(Cache *c, bool tb, int m, int n, int k, const float *A, int lda, const float *B, int ldb, float *C,
          int ldc, bool beta, cudaStream_t s);

}    // namespace mirap_gemm3x

#endif
