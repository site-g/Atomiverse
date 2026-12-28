#pragma once
#include "atomiverse/cpu/scf/grid.h"
#include "atomiverse/cuda/scf/scf_workspace.cuh"
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/thrust/device_vector.h>

namespace ATV::cuda::scf::internal {
/// Geometry-fixed molecular quadrature and its stream-local contraction scratch.
class LsdaGrid {
  public:
    void build(const cpu::scf::native::Atom* atoms, const SCFWorkspace& ws,
               cudaStream_t stream, bool polarized = false);
    // Total AO density in, symmetric Vxc and [Ngrid, Exc] out.
    // With beta, report [Nalpha, Exc, Nbeta]. Both panels share GEMM scratch.
    void integrate(const double* density, double* potential, double* totals,
                   cublasHandle_t blas, cudaStream_t stream,
                   const double* beta = nullptr, double* vbeta = nullptr);

  private:
    int n_ = 0, blocks_ = 0;
    thrust::device_vector<int> index_, inverse_;
    thrust::device_vector<double> weight_, phi_, product_, matrices_, rho_,
        eps_, v_;
    thrust::device_vector<unsigned char> scratch_;
};
} // namespace ATV::cuda::scf::internal
