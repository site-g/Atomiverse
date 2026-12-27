#include "atomiverse/cuda/bias/harmonic_bias.cuh"

#include <algorithm>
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
struct Record {
    int indices[4]{};
    double k, center, cv = 0, energy = 0;
    enum { ok, invalid_tag, undefined_cv } error = ok;
};
namespace {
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

// One thread per owned atom. A second match makes the slot ambiguous
// until the next lookup, even when the first match hasn't moved.
__global__ void lookup(const std::int64_t* tags, int n,
                       const std::int64_t* selected, int count, int* rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const auto tag = tags[i];
    const auto it =
        thrust::lower_bound(thrust::seq, selected, selected + count, tag);
    if (it != selected + count && *it == tag) {
        int* slot = rows + (it - selected);
        if (atomicCAS(slot, -1, i) != -1)
            atomicExch(slot, -2);
    }
}

__global__ void clear_errors(Record* records, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        records[i].error = Record::ok;
}

using Totals = ::cuda::std::array<double, 7>;
template <int N>
__device__ void apply(Record& rec, const int* slots, Frame::Atoms a,
                      Box box_arg, ForceFault* fault, bool forces, bool stress,
                      double* scratch, Totals& totals) {
    if (rec.error != Record::ok)
        return;
    int rows[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        rows[i] = slots[rec.indices[i]];
        if (rows[i] < 0) {
            rec.error = Record::invalid_tag;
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
    if (!ATV::bias::internal::evaluate(
            r,
            [&box](double& x, double& y, double& z) { box.min_image(x, y, z); },
            forces || stress, g,
            ATV::bias::internal::GeometryFilter{Lattice{box}, scratch})
        || !isfinite(g.value)) {
        rec.error = Record::undefined_cv;
        return;
    }
    const double d = g.value - rec.center, scale = -rec.k * d;
    rec.cv = g.value;
    rec.energy = 0.5 * rec.k * d * d;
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
    totals[0] = rec.energy;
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
    Record* records;
    double* scratch;
    int count, blocks;
};

template <int N>
__device__ void apply_group(Group group, int block, const int* rows,
                            Frame::Atoms atoms, Box box, ForceFault* fault,
                            bool forces, bool stress, Totals& totals) {
    const int i = block * block_size + threadIdx.x;
    if (i >= group.count)
        return;
    if constexpr (N > 2)
        group.scratch += size_t(i) * scratch_size(N);
    apply<N>(group.records[i], rows, atoms, box, fault, forces, stress,
             group.scratch, totals);
}

__global__ void restrain(Group distances, Group angles, Group torsions,
                         const int* rows, Frame::Atoms atoms, Box box,
                         ForceFault* fault, bool forces, acc_t* energy,
                         acc_t* stress) {
    Totals totals{};
    const int block = blockIdx.x;
    if (block < distances.blocks)
        apply_group<2>(distances, block, rows, atoms, box, fault, forces,
                       stress, totals);
    else if (block < distances.blocks + angles.blocks)
        apply_group<3>(angles, block - distances.blocks, rows, atoms, box,
                       fault, forces, stress, totals);
    else
        apply_group<4>(torsions, block - distances.blocks - angles.blocks, rows,
                       atoms, box, fault, forces, stress, totals);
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

void HarmonicBatch::resolve(const BuildContext& ctx) {
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    ATV_CUDA_CHECK(cudaMemsetAsync(rows_, -1, selected_ * sizeof(int), stream));
    int n = ctx.frame.n_local();
    if (n > 0)
        lookup<<<grid_size(n), kDefaultBlock, 0, stream>>>(
            ctx.frame.atoms.tag, n, tags_, selected_, rows_);
    ATV_CUDA_CHECK(cudaGetLastError());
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
    std::vector<Record> records;
    size_t words = 0;
    for (auto w : windows_) {
        Record rec{};
        rec.k = w->k_;
        rec.center = w->center_;
        for (int i = 0; i < w->count_; ++i)
            rec.indices[i] =
                std::lower_bound(tags.begin(), tags.end(), w->tags_[i])
                - tags.begin();
        records.push_back(rec);
        words += scratch_size(w->count_);
    }
    try {
        ATV_CUDA_CHECK(device_malloc(&tags_, tags.size() * sizeof(*tags_)));
        ATV_CUDA_CHECK(device_malloc(&rows_, tags.size() * sizeof(int)));
        ATV_CUDA_CHECK(
            device_malloc(&records_, records.size() * sizeof(Record)));
        if (words)
            ATV_CUDA_CHECK(device_malloc(&scratch_, words * sizeof(double)));
        ATV_CUDA_CHECK(cudaMemcpy(tags_, tags.data(),
                                  tags.size() * sizeof(*tags_),
                                  cudaMemcpyHostToDevice));
        ATV_CUDA_CHECK(cudaMemcpy(records_, records.data(),
                                  records.size() * sizeof(Record),
                                  cudaMemcpyHostToDevice));
        resolve(ctx);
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
    const int count = windows_.size();
    clear_errors<<<grid_size(count), kDefaultBlock, 0,
                   static_cast<cudaStream_t>(ctx.runtime.stream)>>>(records_,
                                                                    count);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void HarmonicBatch::launch(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    resolve({ctx.runtime, f});
    auto* rec = records_;
    auto* scratch = scratch_;
    Group groups[3];
    int blocks = 0;
    for (int n = 2; n <= 4; ++n) {
        const int count = counts_[n];
        const int nb = count ? grid_size(count, block_size) : 0;
        groups[n - 2] = {rec, scratch, count, nb};
        rec += count;
        blocks += nb;
        if (count && n > 2)
            scratch += size_t(count) * scratch_size(n);
    }
    restrain<<<blocks, block_size, 0,
               static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
        groups[0], groups[1], groups[2], rows_, f.atoms, ctx.runtime.host_box,
        f.force_fault, ctx.forces_requested,
        ctx.energy_requested ? &f.scalars->energy : nullptr,
        ctx.stress_requested ? f.scalars->stress : nullptr);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void HarmonicBatch::on_retrieve(const BuildContext&) {
    std::vector<Record> records(windows_.size());
    ATV_CUDA_CHECK(cudaMemcpy(records.data(), records_,
                              records.size() * sizeof(Record),
                              cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < records.size(); ++i) {
        auto& rec = records[i];
        if (rec.error == Record::invalid_tag)
            throw std::runtime_error(
                "HarmonicBias: provide each selected tag exactly once locally");
        if (rec.error == Record::undefined_cv)
            throw std::runtime_error("HarmonicBias: undefined CV geometry");
        windows_[i]->last_cv_ = rec.cv;
        windows_[i]->last_u_ = rec.energy;
    }
}

void HarmonicBatch::destroy(const DestroyContext&) {
    ATV_CUDA_CHECK(cudaFree(std::exchange(scratch_, nullptr)));
    ATV_CUDA_CHECK(cudaFree(std::exchange(records_, nullptr)));
    ATV_CUDA_CHECK(cudaFree(std::exchange(rows_, nullptr)));
    ATV_CUDA_CHECK(cudaFree(std::exchange(tags_, nullptr)));
}
} // namespace ATV::cuda::bias::internal
