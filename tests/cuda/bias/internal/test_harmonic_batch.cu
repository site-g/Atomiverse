#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/bias/harmonic_bias.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include <gtest/gtest.h>

using namespace ATV;
TEST(HarmonicBatch, InvalidateInputsRejectsNewDuplicateAndRecovers) {
    cpu::Frame host(3);
    host.box = cpu::Box::cubic(10);
    for (int i = 0; i < 3; ++i) {
        host.span(kAtom_tag)[i] = i + 1;
        host.span(kAtom_mass)[i] = 1;
        host.span(kAtom_x)[i] = i;
        host.span(kAtom_y)[i] = host.span(kAtom_z)[i] = 0;
    }
    auto device = cpu::to_cuda(host);
    ATV::cuda::Context runtime;
    ATV::cuda::geom_t cell[] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    runtime.host_box.assign_cell(cell);
    ATV::cuda::bias::HarmonicBias first(
        std::make_unique<cpu::bias::DistanceCV>(1, 2), 2, 0),
        second(std::make_unique<cpu::bias::DistanceCV>(2, 1), 4, 0);
    ATV::cuda::bias::internal::HarmonicBatch batch;
    batch.append(first);
    batch.append(second);
    batch.build({runtime, device});
    ATV::cuda::LaunchContext step{runtime, device, 0, 0};
    step.forces_requested = step.stress_requested = false;
    for (std::int64_t tag : {1, 3}) {
        ATV_CUDA_CHECK(cudaMemcpy(device.atoms.tag + 2, &tag, sizeof(tag),
                                  cudaMemcpyHostToDevice));
        batch.invalidate_inputs(InputChange::Identity, {runtime, device});
        batch.launch(step);
        if (tag == 1) {
            EXPECT_THROW(batch.on_retrieve({runtime, device}),
                         std::runtime_error);
        } else {
            batch.on_retrieve({runtime, device});
            EXPECT_DOUBLE_EQ(first.last_bias_energy(), 1);
            EXPECT_DOUBLE_EQ(second.last_bias_energy(), 2);
        }
    }
    batch.destroy({runtime, device});
    ATV::cuda::destroy(device);
}
