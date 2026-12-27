/// @brief Standalone CUDA plane-wave solver using the registered PWResult.
#include "atomiverse/cuda/planewave/pw_solver.cuh"
#include "pw_method.h"

void bind_cuda_pw(nb::module_& m) {
    bind_pw_method<ATV::cuda::pw::PW>(m, "CudaPW");
}
