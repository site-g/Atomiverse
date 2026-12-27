#include "atomiverse/cuda/bias/harmonic_bias.cuh"

#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/cub.cuh>
#include <atomiverse/cuda/device/compat/thrust/binary_search.h>
#include <atomiverse/cuda/device/compat/thrust/execution_policy.h>
#include <stdexcept>
#include <utility>

#include "../../../core/bias/internal/geometry_filter.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"

namespace ATV::cuda::bias::internal {
namespace {
enum Error { ok, invalid_tag, undefined_cv };

// Columns in arity order. The matching host pointers map back to the
// original windows, independent of their registration order.
struct Columns {
    const int* indices;
    const double *k, *center;
    double *cv, *energy;
    int* error;
    int count;
};

// The inverse maps the translation selected by min_image back to integer
// lattice coefficients. Expand from the original endpoints before rounding.
struct Lattice {
    const BoxGeometry<double>& box;
    __device__ void operator()(const double* from, const double* to,
                               const double* bond,
                               ATV::bias::internal::ExactBond& exact) const {
        for (int d = 0; d < 3; ++d) {
            exact[d].add(to[d]);
            exact[d].add(-from[d]);
        }
        for (int j = 0; j < 3; ++j) {
            double shift = 0;
            for (int d = 0; d < 3; ++d)
                shift +=
                    box.inv_cell[3 * j + d] * ((to[d] - from[d]) - bond[d]);
            const double n = -nearbyint(shift);
            if (n != 0)
                for (int d = 0; d < 3; ++d)
                    exact[d].add_product(n, box.cell[3 * d + j]);
        }
    }
};

__global__ void enumerate_rows(int* rows, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        rows[i] = i;
}

__global__ void resolve(const std::int64_t* sorted, const int* permutation,
                        int n, const std::int64_t* selected, int count,
                        int* rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    auto tag = selected[i];
    auto it = thrust::lower_bound(thrust::seq, sorted, sorted + n, tag);
    rows[i] =
        it == sorted + n || *it != tag || (it + 1 != sorted + n && it[1] == tag)
            ? -1
            : permutation[it - sorted];
}

// Internal sorts permute identities. Only moved slots need to be filled.
// Input refresh instead clears every slot to catch newly duplicated tags.
__global__ void validate(const std::int64_t* tags, int n,
                         const std::int64_t* selected, int count, int* rows,
                         int* moved) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    int row = rows[i];
    if (row < 0 || row >= n || tags[row] != selected[i]) {
        rows[i] = -1;
        atomicExch(moved, 1);
    }
}

__global__ void lookup(const std::int64_t* tags, int n,
                       const std::int64_t* selected, int count, int* rows,
                       const int* moved) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !*moved)
        return;
    const auto tag = tags[i];
    const auto it =
        thrust::lower_bound(thrust::seq, selected, selected + count, tag);
    if (it != selected + count && *it == tag) {
        int* slot = rows + (it - selected);
        const int prior = atomicCAS(slot, -1, i);
        if (prior != -1 && prior != i)
            atomicExch(slot, -2);
    }
}

using Totals = ::cuda::std::array<double, 7>;
template <int N, bool Exact>
__device__ void apply(Columns data, int index, const int* slots, Frame::Atoms a,
                      Box box_arg, ForceFault* fault, bool forces, bool stress,
                      double* scratch, int* pending, Totals& totals) {
    if (data.error[index] != ok)
        return;
    int rows[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        rows[i] = slots[data.indices[i * data.count + index]];
        if (rows[i] < 0) {
            data.error[index] = invalid_tag;
            return;
        }
    }
    double r[N][3];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int row = rows[i];
        r[i][0] = load_position(a.x, a.x_corr, row);
        r[i][1] = load_position(a.y, a.y_corr, row);
        r[i][2] = load_position(a.z, a.z_corr, row);
    }
    const auto box = box_arg.current().as<double>();
    ATV::bias::internal::Geometry g{};
    bool uncertain = false;
    const bool valid = ATV::bias::internal::evaluate(
        r, [&box](double& x, double& y, double& z) { box.min_image(x, y, z); },
        forces || stress, g,
        ATV::bias::internal::GeometryFilter<Lattice, !Exact>{
            Lattice{box}, scratch, &uncertain});
    if (uncertain) {
        pending[1 + atomicAdd(pending, 1)] = index;
        return;
    }
    if (!valid || !isfinite(g.value)) {
        data.error[index] = undefined_cv;
        return;
    }
    const double d = g.value - data.center[index], scale = -data.k[index] * d;
    data.cv[index] = g.value;
    data.energy[index] = 0.5 * data.k[index] * d * d;
    DeferredForceAdds<3 * N> adds;
    if (forces) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const auto* grad = g.gradient[i];
            adds.add(3 * i, a.fx, rows[i], scale * grad[0], fault);
            adds.add(3 * i + 1, a.fy, rows[i], scale * grad[1], fault);
            adds.add(3 * i + 2, a.fz, rows[i], scale * grad[2], fault);
        }
    }

    adds.check(fault);
    totals[0] = data.energy[index];
    if (stress)
        g.virial(N, scale, totals.data() + 1);
}

__host__ __device__ constexpr int scratch_size(int n) {
    return n == 4   ? ATV::bias::internal::torsion_words
           : n == 3 ? ATV::bias::internal::angle_words
                    : 0;
}
// Keep a subgroup on one tuple kind. A single grid lets the three
// kinds run concurrently without a launch per group or per window.
constexpr int block_size = warp::kSubgroupSize;
struct Group {
    int start, count, blocks;
    int* pending;
    double* scratch;
};

template <int N, bool Exact>
__device__ void apply_group(Group group, int block, Columns data,
                            const int* rows, Frame::Atoms atoms, Box box,
                            ForceFault* fault, bool forces, bool stress,
                            Totals& totals) {
    const int i = block * block_size + threadIdx.x;
    if (i >= group.count)
        return;
    int index = group.start + i;
    if constexpr (Exact) {
        if (i >= *group.pending)
            return;
        index = group.pending[i + 1];
        group.scratch += size_t(i) * scratch_size(N);
    }
    apply<N, Exact>(data, index, rows, atoms, box, fault, forces, stress,
                    group.scratch, group.pending, totals);
}

template <bool Exact>
__global__ void restrain(Columns data, Group distances, Group angles,
                         Group torsions, const int* rows, Frame::Atoms atoms,
                         Box box, ForceFault* fault, bool forces, acc_t* energy,
                         acc_t* stress) {
    Totals totals{};
    int block = blockIdx.x;
    if constexpr (!Exact) {
        if (block < distances.blocks)
            apply_group<2, false>(distances, block, data, rows, atoms, box,
                                  fault, forces, stress, totals);
        block -= distances.blocks;
    }
    if constexpr (Exact) {
        const bool angle = block < angles.blocks;
        const int first = (angle ? block : block - angles.blocks) * block_size;
        if (first >= *(angle ? angles.pending : torsions.pending))
            return;
    }
    if (block >= 0) {
        if (block < angles.blocks)
            apply_group<3, Exact>(angles, block, data, rows, atoms, box, fault,
                                  forces, stress, totals);
        else
            apply_group<4, Exact>(torsions, block - angles.blocks, data, rows,
                                  atoms, box, fault, forces, stress, totals);
    }
    if (!energy && !stress)
        return;
    using Reduce = cub::BlockReduce<Totals, block_size>;
    __shared__ typename Reduce::TempStorage temp;
    auto sum = Reduce(temp).Reduce(totals, SumComponents<double, 7>{});
    if (!threadIdx.x) {
        if (energy)
            atomicAdd(energy, acc_t(sum[0]));
        if (stress)
            for (int j = 0; j < 6; ++j)
                atomicAdd(stress + j, acc_t(sum[j + 1]));
    }
}
} // namespace

void HarmonicBatch::append(HarmonicBias& window) {
    if (window.cv_)
        throw std::invalid_argument("HarmonicBatch requires tagged tuples");
    windows_.push_back(&window);
    ++counts_[window.count_];
}

void HarmonicBatch::build(const BuildContext& ctx) {
    if (empty() || ctx.frame.row_counts)
        throw std::invalid_argument(
            "HarmonicBatch: use local windows on one GPU");
    std::sort(windows_.begin(), windows_.end(),
              [](auto a, auto b) { return a->count_ < b->count_; });
    std::vector<std::int64_t> tags;
    for (auto w : windows_)
        tags.insert(tags.end(), w->tags_, w->tags_ + w->count_);
    std::sort(tags.begin(), tags.end());
    tags.erase(std::unique(tags.begin(), tags.end()), tags.end());
    selected_ = tags.size();
    const int count = windows_.size();
    const int n = ctx.frame.n_local();
    if (!n)
        throw std::runtime_error(
            "HarmonicBias: provide each selected tag exactly once locally");
    std::vector<int> indices(4 * count);
    std::vector<double> parameters(2 * count);
    size_t words = 0;
    for (int j = 0; j < count; ++j) {
        auto w = windows_[j];
        parameters[j] = w->k_;
        parameters[count + j] = w->center_;
        for (int i = 0; i < w->count_; ++i)
            indices[i * count + j] =
                std::lower_bound(tags.begin(), tags.end(), w->tags_[i])
                - tags.begin();
        words += scratch_size(w->count_);
    }
    try {
        auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        ATV_CUDA_CHECK(
            device_malloc(&tags_, (tags.size() + n) * sizeof(*tags_)));
        ATV_CUDA_CHECK(
            device_malloc(&rows_, (tags.size() + 2ULL * n) * sizeof(int)));
        ATV_CUDA_CHECK(device_malloc(&indices_, indices.size() * sizeof(int)));
        ATV_CUDA_CHECK(
            device_malloc(&parameters_, parameters.size() * sizeof(double)));
        ATV_CUDA_CHECK(
            device_malloc(&results_, parameters.size() * sizeof(double)));
        ATV_CUDA_CHECK(device_malloc(&errors_, count * sizeof(int)));
        ATV_CUDA_CHECK(device_malloc(&pending_, (3 + counts_[3] + counts_[4])
                                                    * sizeof(int)));
        ATV_CUDA_CHECK(cudaMemcpy(tags_, tags.data(),
                                  tags.size() * sizeof(*tags_),
                                  cudaMemcpyHostToDevice));
        ATV_CUDA_CHECK(cudaMemcpy(indices_, indices.data(),
                                  indices.size() * sizeof(int),
                                  cudaMemcpyHostToDevice));
        ATV_CUDA_CHECK(cudaMemcpy(parameters_, parameters.data(),
                                  parameters.size() * sizeof(double),
                                  cudaMemcpyHostToDevice));
        ATV_CUDA_CHECK(
            cudaMemsetAsync(errors_, 0, count * sizeof(int), stream));
        ATV_CUDA_CHECK(cudaMemsetAsync(
            results_, 0, parameters.size() * sizeof(double), stream));

        // Sort only during setup. Reuse CUB's workspace for exact predicates.
        auto* sorted = tags_ + selected_;
        auto* original = rows_ + selected_;
        auto* permutation = original + n;
        enumerate_rows<<<grid_size(n), kDefaultBlock, 0, stream>>>(original, n);
        size_t bytes = 0;
        auto sort = [&](void* temp) {
            ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
                temp, bytes, ctx.frame.atoms.tag, sorted, original, permutation,
                n, 0, 64, stream));
        };
        sort(nullptr);
        ATV_CUDA_CHECK(
            device_malloc(&scratch_, std::max(bytes, words * sizeof(double))));
        sort(scratch_);
        resolve<<<grid_size(selected_), kDefaultBlock, 0, stream>>>(
            sorted, permutation, n, tags_, selected_, rows_);
        ATV_CUDA_CHECK(cudaStreamSynchronize(
            static_cast<cudaStream_t>(ctx.runtime.stream)));
        std::vector<int> rows(selected_);
        ATV_CUDA_CHECK(cudaMemcpy(rows.data(), rows_, rows.size() * sizeof(int),
                                  cudaMemcpyDeviceToHost));
        if (*std::min_element(rows.begin(), rows.end()) < 0)
            throw std::runtime_error(
                "HarmonicBias: provide each selected tag exactly once locally");
    } catch (...) {
        destroy({ctx.runtime, ctx.frame});
        throw;
    }
}

void HarmonicBatch::invalidate_inputs(InputChange, const BuildContext& ctx) {
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    ATV_CUDA_CHECK(
        cudaMemsetAsync(errors_, 0, windows_.size() * sizeof(int), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(rows_, -1, selected_ * sizeof(int), stream));
}

void HarmonicBatch::launch(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    int n = f.n_local();
    int count = windows_.size();
    Columns data{indices_, parameters_,      parameters_ + count,
                 results_, results_ + count, errors_,
                 count};
    // One flag for remapping and one compact queue per filtered arity.
    int* angles = pending_ + 1;
    int* torsions = angles + counts_[3] + 1;
    ATV_CUDA_CHECK(cudaMemsetAsync(pending_, 0, 2 * sizeof(int), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(torsions, 0, sizeof(int), stream));
    validate<<<grid_size(selected_), kDefaultBlock, 0, stream>>>(
        f.atoms.tag, n, tags_, selected_, rows_, pending_);
    lookup<<<grid_size(n), kDefaultBlock, 0, stream>>>(
        f.atoms.tag, n, tags_, selected_, rows_, pending_);
    Group groups[3];
    int blocks = 0, start = 0;
    auto* scratch = scratch_;
    for (int arity = 2; arity <= 4; ++arity) {
        const int size = counts_[arity];
        const int nb = size ? grid_size(size, block_size) : 0;
        groups[arity - 2] = {start, size, nb, arity == 3 ? angles : torsions,
                             scratch};
        start += size;
        blocks += nb;
        scratch += size_t(size) * scratch_size(arity);
    }
    auto submit = [&]<bool Exact>(int grid) {
        restrain<Exact><<<grid, block_size, 0, stream>>>(
            data, groups[0], groups[1], groups[2], rows_, f.atoms,
            ctx.runtime.host_box, f.force_fault, ctx.forces_requested,
            ctx.energy_requested ? &f.scalars->energy : nullptr,
            ctx.stress_requested ? f.scalars->stress : nullptr);
        ATV_CUDA_CHECK(cudaGetLastError());
    };
    submit.template operator()<false>(blocks);
    if (blocks > groups[0].blocks)
        submit.template operator()<true>(blocks - groups[0].blocks);
}

void HarmonicBatch::on_retrieve(const BuildContext&) {
    const size_t count = windows_.size();
    std::vector<double> results(2 * count);
    std::vector<int> errors(count);
    ATV_CUDA_CHECK(cudaMemcpy(results.data(), results_,
                              results.size() * sizeof(double),
                              cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(errors.data(), errors_, count * sizeof(int),
                              cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < count; ++i) {
        if (errors[i] == invalid_tag)
            throw std::runtime_error(
                "HarmonicBias: provide each selected tag exactly once locally");
        if (errors[i] == undefined_cv)
            throw std::runtime_error("HarmonicBias: undefined CV geometry");
        windows_[i]->last_cv_ = results[i];
        windows_[i]->last_u_ = results[count + i];
    }
}

void HarmonicBatch::destroy(const DestroyContext&) {
    ATV_CUDA_CHECK(cudaFree(std::exchange(scratch_, nullptr)));
    ATV_CUDA_CHECK(cudaFree(std::exchange(indices_, nullptr)));
    ATV_CUDA_CHECK(cudaFree(std::exchange(parameters_, nullptr)));
    ATV_CUDA_CHECK(cudaFree(std::exchange(results_, nullptr)));
    ATV_CUDA_CHECK(cudaFree(std::exchange(errors_, nullptr)));
    ATV_CUDA_CHECK(cudaFree(std::exchange(pending_, nullptr)));
    ATV_CUDA_CHECK(cudaFree(std::exchange(rows_, nullptr)));
    ATV_CUDA_CHECK(cudaFree(std::exchange(tags_, nullptr)));
}
} // namespace ATV::cuda::bias::internal
