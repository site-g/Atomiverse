/// @file cuda/planewave/internal/device_solver.cu
/// @brief Device-resident plane-wave band solver (block Davidson).
///
/// Shares the CPU independent seed pool and preconditioner. Restricted
/// smeared SCF also retains per-k Ritz vectors and tightens the residual
/// target as the density settles. The per-G hot loops run as CUDA kernels;
/// subspace algebra runs as cuBLAS ZGEMM on column-major matrices whose
/// column j is subspace vector j. A padded Hermitian cuSOLVER problem
/// keeps the active rank on device throughout graph execution.

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/planewave/internal/convergence.h"
#include "atomiverse/cpu/planewave/internal/projector_harmonics.h"
#include "atomiverse/cpu/planewave/internal/pw_final_state.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/internal/pw_subspace.h"
#include "atomiverse/cpu/planewave/internal/xc_builder.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cub/cub.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/planewave/internal/device_density.cuh"
#include "atomiverse/cuda/planewave/internal/device_solver.cuh"
#include "atomiverse/cuda/planewave/internal/ts_dispersion.cuh"
#include <algorithm>
#include <climits>
#include <cmath>
#include <complex>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ATV {
namespace cuda {
namespace pw {
namespace internal {

static_assert(std::is_same<AccReal, double>::value,
              "cuda::pw requires ATV_REAL=double (cuFFT Z2Z path, matching "
              "the CPU PW solver which always runs FFTW in double)");

namespace {

constexpr int kBlock = 256;

// A single scatter covers all k spheres, including ragged panels.
__global__ void scatter_kinetic_seeds(cufftDoubleComplex* columns,
                                      const std::size_t* offsets,
                                      std::size_t count) {
    const std::size_t j = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j < count)
        columns[offsets[j]].x = 1.;
}

inline void check_cufft(cufftResult r, const char* what) {
    if (r != CUFFT_SUCCESS)
        throw std::runtime_error(std::string("cuda::pw cuFFT error in ") + what
                                 + ": " + std::to_string(r));
}

inline void check_cublas(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuda::pw cuBLAS error in ") + what
                                 + ": " + std::to_string(s));
}

inline int n_blocks(int n) { return (n + kBlock - 1) / kBlock; }

// ── Kernels ──────────────────────────────────────────────────────────

__global__ void k_scatter(const cufftDoubleComplex* __restrict__ psi,
                          const int* __restrict__ idx, int ng,
                          cufftDoubleComplex* __restrict__ grid, int nr = 0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ng)
        grid[size_t(blockIdx.y) * nr + idx[i]] =
            psi[size_t(blockIdx.y) * ng + i];
}

__global__ void k_mul_veff(cufftDoubleComplex* __restrict__ grid,
                           const double* __restrict__ veff, int nr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nr) {
        double v = veff[i];
        grid += size_t(blockIdx.y) * nr;
        grid[i].x *= v;
        grid[i].y *= v;
    }
}

/// hpsi[i] = grid[idx[i]]·inv_nr + T(G_i)·psi[i]
__global__ void
k_gather_combine(const cufftDoubleComplex* __restrict__ grid,
                 const int* __restrict__ idx, const double* __restrict__ tg,
                 const cufftDoubleComplex* __restrict__ psi, double inv_nr,
                 int ng, cufftDoubleComplex* __restrict__ hpsi, int nr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ng) {
        grid += size_t(blockIdx.y) * nr;
        psi += size_t(blockIdx.y) * ng;
        hpsi += size_t(blockIdx.y) * ng;
        cufftDoubleComplex g = grid[idx[i]];
        hpsi[i].x = g.x * inv_nr + tg[i] * psi[i].x;
        hpsi[i].y = g.y * inv_nr + tg[i] * psi[i].y;
    }
}

__global__ void k_accum_density(const cufftDoubleComplex* __restrict__ grid,
                                double scale, int nr, double* __restrict__ rho,
                                const double* occupation = nullptr,
                                int bands = 1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nr)
        return;
    double density = rho[i];
    for (int band = 0; band < bands; ++band) {
        const auto value = grid[size_t(band) * nr + i];
        const double weight = occupation ? scale * occupation[band] : scale;
        density += weight * (value.x * value.x + value.y * value.y);
    }
    rho[i] = density;
}

__global__ void k_scale_cols(cufftDoubleComplex* __restrict__ c,
                             const double* __restrict__ d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c += size_t(blockIdx.y) * n;
        c[i].x *= d[i];
        c[i].y *= d[i];
    }
}

// Keep rejected directions finite. The projection is unconditional.
__global__ void k_normalize(cufftDoubleComplex* delta, const double* norm,
                            int ng, double cutoff = 0.) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ng) {
        const double length = norm[blockIdx.y];
        const double scale = length > cutoff ? 1. / length : 0.;
        const size_t j = size_t(blockIdx.y) * ng + i;
        delta[j].x *= scale;
        delta[j].y *= scale;
    }
}

struct DavidsonState {
    int active, previous, failure, remaining;
    bool frozen;
    // Per-solve residual threshold [Ha] and the warm-start guess block
    // (columns seeds..seeds+guesses) until the first capacity restart.
    double tolerance;
    int seeds, guesses;
    int predictor_round = 0;
    double initial_worst = 0, worst = 0;
    int poor = 0;
    int expanding = 0;
    double bound = 0;
};

// Keep the projected matrix a fixed size without reading rank back to the
// host. A dependent guess is a zero column. Move its decoupled eigenvalue
// above the entire seed spectrum using the seed block's infinity norm.
// By Rayleigh-Ritz at least nb physical roots lie below that bound.
constexpr double kSeedCutoff = 1e-12;
__global__ void projection_bound(DavidsonState* state, const cuDoubleComplex* h,
                                 int width) {
    using Reduce = cub::BlockReduce<double, kBlock>;
    __shared__ Reduce::TempStorage temp;
    // Bound the Hermitian matrix represented by its upper triangle.
    // A width-times-peak shift amplifies absolute eigensolver roundoff
    // even when the physical spectrum is narrow.
    const int col = blockIdx.x;
    double value = 0;
    for (int row = threadIdx.x; row < width; row += kBlock) {
        const auto v = h[min(row, col) + width * max(row, col)];
        value += fabs(v.x) + fabs(v.y);
    }
    double peak = Reduce(temp).Sum(value);
    if (!threadIdx.x)
        atomic_max_nonneg(&state->bound, peak);
}
__global__ void pad_projection(const DavidsonState* state, cuDoubleComplex* h,
                               int width, const double* norms) {
    int i = blockIdx.x * kBlock + threadIdx.x;
    if (i >= width * width)
        return;
    int row = i % width, col = i / width;
    auto excluded = [&](int j) {
        int b = j - state->seeds;
        return j >= state->active
               || (b >= 0 && b < state->guesses && !(norms[b] > kSeedCutoff));
    };
    if (excluded(row) || excluded(col))
        h[i] = {row == col ? 1.5 * state->bound + 1 : 0., 0.};
    else if (row == col)
        h[i].y = 0;
}
__global__ void check_roots(DavidsonState* state, const double* roots,
                            int bands, const int* info) {
    int b = blockIdx.x * kBlock + threadIdx.x;
    if (b < bands && (*info || !isfinite(roots[b])))
        atomicCAS(&state->failure, 0, -3);
}

__device__ double fermi_fraction(double argument) {
    const double tail = exp(-fabs(argument));
    return (argument > 0 ? tail : 1.) / (1. + tail);
}

struct Levels {
    const double* energy;
    const double* weight;
    int bands, channels, points, electrons, alpha;
    double width;
    electronic::Smearing kind;

    __device__ int count() const { return bands * channels * points; }
    __device__ double factor(int i) const {
        return (2. / channels) * (weight ? weight[i / bands % points] : 1.);
    }
    __device__ bool mp1() const {
        return kind == electronic::Smearing::methfessel_paxton;
    }
    __device__ double gaussian(double x) const {
        return fabs(x) > 40 ? 0. : exp(-x * x) / 1.77245385090551602729;
    }
    __device__ double fraction(double x, bool seed) const {
        if (kind == electronic::Smearing::fermi_dirac)
            return fermi_fraction(x);
        if (fabs(x) > 40)
            return x < 0 ? 1. : 0.;
        return .5 * erfc(x) - (mp1() && !seed ? .5 * x * gaussian(x) : 0.);
    }
};

__global__ void reset_filling(FermiState* state) {
    state->root = {};
    state->root.minimum = INFINITY;
    state->root.maximum = -INFINITY;
    state->mu = state->band = state->charge = state->magnetization =
        state->entropy_energy = 0;
}

using LevelReduce = cub::BlockReduce<double, kBlock>;
__global__ void validate_levels(Levels levels, FermiState* state) {
    __shared__ LevelReduce::TempStorage temp;
    int i = blockIdx.x * kBlock + threadIdx.x;
    bool valid = i < levels.count();
    double e = valid ? levels.energy[i] : 0, w = valid ? levels.factor(i) : 0;
    if (!isfinite(e) || !isfinite(w) || w < 0)
        atomicCAS(&state->failure, 0, 1);
    double lo =
        LevelReduce(temp).Reduce(valid ? e : INFINITY, ::cuda::minimum<>{});
    __syncthreads();
    double hi =
        LevelReduce(temp).Reduce(valid ? e : -INFINITY, ::cuda::maximum<>{});
    __syncthreads();
    double capacity = LevelReduce(temp).Sum(w);
    if (!threadIdx.x) {
        atomic_extremum<true>(&state->root.minimum, lo);
        atomic_extremum<false>(&state->root.maximum, hi);
        atomicAdd(&state->root.capacity, capacity);
    }
}

#if CUDART_VERSION >= 12040
__global__ void start_root(Levels levels, FermiState* state,
                           cudaGraphConditionalHandle loop) {
    auto& r = state->root;
    if (r.capacity < levels.electrons)
        state->failure = 1;
    r.minimum -= 10 * levels.width;
    r.maximum += 10 * levels.width;
    r.lower = state->mu = r.minimum;
    r.upper = r.maximum;
    r.gaussian = levels.mp1();
    cudaGraphSetConditional(loop, 1);
}

__global__ void count_levels(Levels levels, FermiState* state) {
    __shared__ LevelReduce::TempStorage temp;
    int i = blockIdx.x * kBlock + threadIdx.x;
    auto& r = state->root;
    double count = 0, first = 0, second = 0;
    const bool refine = levels.channels == 1
                        && levels.kind == electronic::Smearing::fermi_dirac;
    if (i < levels.count()) {
        double x = (levels.energy[i] - state->mu) / levels.width;
        count = levels.factor(i) * levels.fraction(x, r.gaussian);
        if (refine)
            first = count * (1. - fermi_fraction(x));
        if (r.phase >= FermiState::Root::newton && fabs(x) <= 40) {
            double g = levels.factor(i) * levels.gaussian(x);
            first = g * (1.5 - x * x) / levels.width;
            second = g * x * (5. - 2 * x * x) / (levels.width * levels.width);
        }
    }
    double total = LevelReduce(temp).Sum(count);
    if (!threadIdx.x)
        atomicAdd(&r.count, total);
    if (refine || r.phase >= FermiState::Root::newton) {
        __syncthreads();
        first = LevelReduce(temp).Sum(first);
        __syncthreads();
        second = LevelReduce(temp).Sum(second);
        if (!threadIdx.x) {
            atomicAdd(&r.first, first);
            atomicAdd(&r.second, second);
        }
    }
}

// QE efermig: seed signed MP1 with a Gaussian root. Accept Newton
// steps only on decreasing squared error, then retry a signed bracket.
__global__ void advance_root(Levels levels, FermiState* state,
                             cudaGraphConditionalHandle loop) {
    using Root = FermiState::Root;
    auto& r = state->root;
    auto& mu = state->mu;
    double error = r.count - levels.electrons;
    double first = r.first, second = r.second;
    r.count = r.first = r.second = 0;
    if (r.phase == Root::lower_edge || r.phase == Root::upper_edge) {
        if (r.phase == Root::lower_edge && error <= 0) {
            mu = r.upper;
            r.phase = Root::upper_edge;
            return;
        }
        if ((r.phase == Root::lower_edge || error < 0) && r.expansions++ < 20) {
            mu = r.lower -= 20 * levels.width;
            r.upper += 20 * levels.width;
            r.phase = Root::lower_edge;
            return;
        }
        r.phase = Root::bisect;
        mu = .5 * r.lower + .5 * r.upper;
        return;
    }
    if (fabs(error) <= 1e-10) {
        // RestrictedBands::refine_mu uses the same linear-regime guard.
        if (levels.channels == 1
            && levels.kind == electronic::Smearing::fermi_dirac
            && fabs(error) < first * 1e-3)
            mu -= levels.width * error / first;
        if (r.gaussian) {
            r.gaussian = false;
            r.phase = Root::newton;
            r.iterations = 0;
        } else
            cudaGraphSetConditional(loop, 0);
        return;
    }
    if (r.phase == Root::bisect) {
        if (!isfinite(error) || mu == r.lower || mu == r.upper
            || ++r.iterations >= 300) {
            state->failure = 1;
            cudaGraphSetConditional(loop, 0);
            return;
        }
        (error < 0 ? r.lower : r.upper) = mu;
        mu = .5 * r.lower + .5 * r.upper;
        return;
    }
    if (r.phase == Root::newton || fabs(error) < fabs(r.error)) {
        double denominator = fabs(first * first + error * second);
        r.error = error;
        r.accepted = mu;
        r.step = error * first / denominator;
        r.trials =
            denominator > 0 && isfinite(denominator) && ++r.iterations <= 300
                ? 0
                : 30;
        r.phase = Root::trial;
    }
    while (r.trials++ < 30) {
        mu = r.accepted - r.step;
        r.step *= .5;
        if (mu >= r.minimum && mu <= r.maximum)
            return;
    }
    r.phase = Root::lower_edge;
    r.iterations = r.expansions = 0;
    mu = r.lower = r.minimum;
    r.upper = r.maximum;
}
#endif

__global__ void assign_levels(Levels levels, double* occupations,
                              FermiState* state) {
    __shared__ LevelReduce::TempStorage temp;
    int i = blockIdx.x * kBlock + threadIdx.x;
    double occupation = 0, magnetic = 0, band = 0, entropy = 0;
    if (i < levels.count()) {
        int spin = i / levels.bands / levels.points,
            k = i / levels.bands % levels.points, b = i % levels.bands;
        bool fixed = levels.kind == electronic::Smearing::none;
        int prefix =
            levels.channels == 1
                ? levels.bands
                : (spin ? levels.electrons - levels.alpha : levels.alpha);
        double x = fixed ? 0. : (levels.energy[i] - state->mu) / levels.width;
        occupation = levels.factor(i)
                     * (fixed ? double(b < prefix) : levels.fraction(x, false));
        // Spin-major eigenvalues feed k-major derivative panels.
        occupations[(k * levels.channels + spin) * levels.bands + b] =
            occupation;
        if (levels.channels == 2)
            magnetic = spin ? -occupation : occupation;
        band = occupation * levels.energy[i];
        double distance = fabs(x);
        if (!fixed && distance <= 40) {
            // QE w1gauss, per spin. factor() already counts degeneracy.
            double per_spin;
            if (levels.kind == electronic::Smearing::fermi_dirac)
                per_spin =
                    log1p(exp(-distance)) + distance * fermi_fraction(distance);
            else
                per_spin =
                    .5 * levels.gaussian(x) * (levels.mp1() ? .5 - x * x : 1.);
            entropy = -levels.width * levels.factor(i) * per_spin;
        }
    }
    auto accumulate = [&](double value, double* output) {
        double sum = LevelReduce(temp).Sum(value);
        if (!threadIdx.x)
            atomicAdd(output, sum);
        __syncthreads();
    };
    accumulate(occupation, &state->charge);
    accumulate(magnetic, &state->magnetization);
    accumulate(band, &state->band);
    accumulate(entropy, &state->entropy_energy);
}
__global__ void check_filling(FermiState* state, int electrons) {
    if (!isfinite(state->band) || !isfinite(state->entropy_energy)
        || fabs(state->charge - electrons) > 1e-9)
        state->failure = 1;
}

__global__ void initialize(DavidsonState* state, int initial, int rounds,
                           double tolerance, int seeds, int guesses,
                           const FermiState* scf, bool adaptive) {
    if (scf && !scf->iterations) {
        initial = seeds;
        guesses = 0;
    }
    if (adaptive)
        tolerance =
            scf->iterations
                ? scf->band_threshold
                : fmax(tolerance, cpu::pw::internal::BandTolerance::kInitialHa);
    *state = {initial, initial, 0, rounds, false, tolerance, seeds, guesses};
}

// Non-accepting SCF sweeps may start from only the previous
// Ritz block. Preserve the independent pool and its H images for the same
// first-residual restart as cpu::pw::internal::DavidsonSolver::step.
__global__ void predict_panel(const FermiState* scf, double target, int budget,
                              int ng, int bands, int initial,
                              const cuDoubleComplex* previous,
                              const cuDoubleComplex* image,
                              cuDoubleComplex* basis, cuDoubleComplex* h_basis,
                              cuDoubleComplex* backup, DavidsonState* state) {
    if (!scf->iterations || scf->iterations + 1 >= budget
        || (!scf->spin_trial && scf->band_threshold <= target))
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ng * initial) {
        backup[i] = basis[i];
        backup[ng * initial + i] = h_basis[i];
        basis[i] = i < ng * bands ? previous[i] : cuDoubleComplex{};
        h_basis[i] = i < ng * bands ? image[i] : cuDoubleComplex{};
    }
    if (!i) {
        state->active = state->previous = bands;
        state->guesses = 0;
        state->predictor_round = 1;
    }
}

__global__ void restore_seeds(const DavidsonState* state, int size,
                              const cuDoubleComplex* backup,
                              cuDoubleComplex* basis,
                              cuDoubleComplex* h_basis) {
    if (!state->poor)
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        basis[i] = backup[i];
        h_basis[i] = backup[size + i];
    }
}

// As in DavidsonSolver::step, reserve space only for unconverged
// directions. Restarting when a full block would overflow discards useful
// Ritz directions and changes the SCF trajectory near the residual cutoff.
__global__ void count_expansion(DavidsonState* state, int bands,
                                const double* residual) {
    int b = blockIdx.x * kBlock + threadIdx.x;
    if (b < bands && state->predictor_round)
        atomic_max_nonneg(&state->worst, residual[b]);
    if (b < bands && residual[b] > state->tolerance)
        atomicAdd(&state->expanding, 1);
}

__global__ void restart_panel(const DavidsonState* state, int ng, int bands,
                              int capacity, const cuDoubleComplex* ritz,
                              const cuDoubleComplex* hritz,
                              cuDoubleComplex* basis, cuDoubleComplex* image) {
    if (capacity == ng || state->active + state->expanding <= capacity
        || state->frozen)
        return;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < capacity * ng) {
        basis[index] = index < bands * ng ? ritz[index] : cuDoubleComplex{};
        image[index] = index < bands * ng ? hritz[index] : cuDoubleComplex{};
    }
}

__global__ void prepare_expansion(DavidsonState* state, int ng, int bands,
                                  int capacity) {
    if (state->predictor_round == 1) {
        state->initial_worst = state->worst;
        state->poor = state->expanding && state->worst > .01;
    }
    // Match DavidsonSolver::step: two improving corrections suffice for
    // a trial density. Only an independent sweep can accept the density.
    if (state->predictor_round == 3 && state->worst < state->initial_worst)
        state->frozen = true;
    if (capacity < ng && state->active + state->expanding > capacity) {
        state->previous = state->active = bands;
        state->guesses = 0;
    }
}

#if CUDART_VERSION >= 12040
// The active prefix includes holes from rejected guesses. Rank here is
// the physical storage extent, not the number of independent directions.
__global__ void select_projection(const DavidsonState* state, int lower,
                                  int upper,
                                  cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle,
                            lower < state->active && state->active <= upper);
}

__global__ void begin_sweep(cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle, 1);
}

// A capped forces-only calculation can use the last density, as on CPU.
// Never publish a stress or start the auxiliary solves on a failed SCF.
__global__ void admit_derivatives(FermiState* state, bool require_convergence,
                                  cudaGraphConditionalHandle handle) {
    if (!state->failure && require_convergence && !state->converged)
        state->failure = FermiState::unconverged_stress;
    cudaGraphSetConditional(handle, !state->failure);
}

__global__ void check_projection(const DavidsonState* panel,
                                 FermiState* state) {
    if (panel->failure)
        state->failure = panel->failure;
}

__global__ void finish_iteration(FermiState* state, const double* terms,
                                 double ewald, double tolerance, int budget,
                                 double target, bool adaptive, bool spin_smear,
                                 const double* ts,
                                 cudaGraphConditionalHandle handle) {
    state->previous = state->energy;
    state->energy = state->band - 2 * terms[1] - terms[2] + terms[1] + terms[0]
                    + ewald + state->entropy_energy;
    if (state->iterations
        && state->residual <= cpu::pw::internal::XcPredictor::kAnchorResidual)
        state->anchored = true;
    if (ts)
        state->energy += *ts;
    state->residual = terms[4];
    const double current =
        state->iterations
            ? state->band_threshold
            : fmax(target, cpu::pw::internal::BandTolerance::kInitialHa);
    state->band_threshold =
        fmax(target, fmin(current, cpu::pw::internal::BandTolerance::kTightening
                                       * state->residual));
    ++state->iterations;
    if (!isfinite(state->energy) || !isfinite(state->residual))
        state->failure = 1;
    const bool settled = state->iterations > 2 && state->residual < tolerance;
    state->converged = !state->failure && (!adaptive || current == target)
                       && settled && !state->spin_trial;
    state->spin_trial =
        spin_smear && !settled && state->iterations + 1 < budget;
    cudaGraphSetConditional(handle, !state->failure && !state->converged
                                        && state->iterations < budget);
}

__global__ void repeat_sweep(const DavidsonState* state,
                             cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle, !state->failure && !state->frozen);
}
#endif

#if CUDART_VERSION >= 12040
void check_projection_solver(cusolverStatus_t status) {
    if (status != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("PW projected cuSOLVER error "
                                 + std::to_string(status));
}
#endif

/// Keep small problems restart-free. For larger problems cuSOLVER
/// diagonalizes even the padded columns on every graph replay. Reserve
/// space for the seeds, a warm start and one residual block, with room
/// for four blocks after a Ritz restart.
inline int panel_capacity(int ng, int seeds, int bands) {
    if (ng <= 2 * std::max(seeds, 8 * bands))
        return ng;
    return std::max(seeds + 2 * bands, 4 * bands);
}

// A successful predictor uses the cached Ritz block and at most two
// corrections. Retain the full restart capacity for independent solves.
template <class Visit>
void projection_widths(int bands, int capacity, Visit visit) {
    for (int width = bands; width < capacity && width <= 3 * bands;
         width += bands)
        visit(width);
    visit(capacity);
}

__global__ void commit_ritz(const DavidsonState* state, int ng, int bands,
                            const cuDoubleComplex* trial, const double* roots,
                            cuDoubleComplex* committed, double* spectrum) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (state->failure || state->frozen)
        return;
    if (index < bands)
        spectrum[index] = roots[index];
    if (index < ng * bands)
        committed[index] = trial[index];
}

// Rejected directions stay zero throughout projection, so the panel can
// be ranked once and appended without reading its width on the host.
__global__ void normalize_direction(DavidsonState* state, cuDoubleComplex* x,
                                    int ng, const double* length,
                                    const double* residual, int bands,
                                    int* accepted) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool finite =
        isfinite(*length) && isfinite(residual[0]) && isfinite(residual[bands]);
    const bool keep = finite && !state->frozen && residual[0] > state->tolerance
                      && residual[bands] > 0 && *length >= kSeedCutoff;
    if (!i) {
        if (!finite && !state->frozen)
            atomicCAS(&state->failure, 0, -3);
        *accepted = keep;
    }
    if (i < ng) {
        const double scale = keep ? 1. / *length : 0.;
        x[i] = keep ? cuDoubleComplex{x[i].x * scale, x[i].y * scale}
                    : cuDoubleComplex{};
    }
}

__global__ void append_directions(const DavidsonState* state, int ng,
                                  int capacity, const int* ranks,
                                  cuDoubleComplex* panel, int* destinations,
                                  cuDoubleComplex* basis) {
    const int b = blockIdx.y;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int destination = state->active + ranks[b];
    const bool keep =
        ranks[b + 1] != ranks[b] && destination < capacity && !state->failure;
    if (!index)
        destinations[b] = keep ? destination : -1;
    if (index < ng) {
        auto& x = panel[size_t(b) * ng + index];
        if (keep)
            basis[size_t(destination) * ng + index] = x;
        else
            x = {};
    }
}

__global__ void append_images(int ng, const int* destinations,
                              const cuDoubleComplex* images,
                              cuDoubleComplex* hsub) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int column = destinations[blockIdx.y];
    if (index < ng && column >= 0)
        hsub[size_t(column) * ng + index] =
            images[size_t(blockIdx.y) * ng + index];
}

__global__ void finish_round(DavidsonState* state, int bands, int capacity,
                             const int* ranks) {
    if (!state->failure)
        state->active = min(capacity, state->active + ranks[bands]);
    state->bound = 0;
    state->expanding = 0;
    state->worst = 0;
    if (state->predictor_round)
        ++state->predictor_round;
    if (state->poor) {
        state->guesses = bands;
        state->active = state->previous = state->seeds + bands;
        state->poor = false;
        state->predictor_round = 0;
        return;
    }
    state->frozen = state->active == state->previous || --state->remaining == 0;
    state->previous = state->active;
}

// One block per G tile and band. The same pass certifies the final
// orbitals (no kinetic diagonal) or builds the next correction panel.
__global__ void panel_residual(const cuDoubleComplex* hpsi,
                               const cuDoubleComplex* psi, const double* eps,
                               const double* kinetic, int ng, int bands,
                               cuDoubleComplex* direction, double* norms) {
    int g = blockIdx.x * kBlock + threadIdx.x;
    double r2 = 0, d2 = 0;
    if (g < ng) {
        int b = blockIdx.y;
        size_t index = size_t(b) * ng + g;
        auto c = psi[index], h = hpsi[index];
        cuDoubleComplex r{h.x - eps[b] * c.x, h.y - eps[b] * c.y};
        r2 = r.x * r.x + r.y * r.y;
        if (kinetic) {
            double denom = kinetic[g] - eps[b];
            if (fabs(denom) < 1e-2)
                denom = denom >= 0 ? 1e-2 : -1e-2;
            double scale = -1. / denom;
            c = direction[index] = {scale * r.x, scale * r.y};
        }
        d2 = c.x * c.x + c.y * c.y;
    }
    __shared__ LevelReduce::TempStorage temp;
    r2 = LevelReduce(temp).Sum(r2);
    __syncthreads();
    d2 = LevelReduce(temp).Sum(d2);
    if (!threadIdx.x) {
        atomicAdd(norms + blockIdx.y, r2);
        atomicAdd(norms + bands + blockIdx.y, d2);
    }
}
__global__ void norm_roots(double* norms, int count) {
    int i = blockIdx.x * kBlock + threadIdx.x;
    if (i < count)
        norms[i] = sqrt(norms[i]);
}

void residual_norms(const cuDoubleComplex* hpsi, const cuDoubleComplex* psi,
                    const double* eps, const double* kinetic, int ng, int bands,
                    cuDoubleComplex* direction, double* norms,
                    cudaStream_t stream) {
    ATV_CUDA_CHECK(
        cudaMemsetAsync(norms, 0, 2 * bands * sizeof(double), stream));
    panel_residual<<<dim3(n_blocks(ng), bands), kBlock, 0, stream>>>(
        hpsi, psi, eps, kinetic, ng, bands, direction, norms);
    norm_roots<<<n_blocks(2 * bands), kBlock, 0, stream>>>(norms, 2 * bands);
    ATV_CUDA_CHECK(cudaGetLastError());
}

/// β_{j}(G_i) = (4π/√Ω)·(−i)^l·Y_lm(Ĝ)·f_l(G)·exp(−iG·R_a), column-major
/// (ng × ncol). Zero outside the radial table. Retain every nonzero amplitude.
__global__ void
k_build_beta(const double* __restrict__ gx, const double* __restrict__ gy,
             const double* __restrict__ gz, const int* __restrict__ col_l,
             const int* __restrict__ col_m, const double* __restrict__ col_pos,
             const int* __restrict__ col_fgoff,
             const int* __restrict__ col_fglen, const double* __restrict__ fg,
             double pref, int ng, int ncol,
             cufftDoubleComplex* __restrict__ beta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    if (i >= ng || j >= ncol)
        return;

    cufftDoubleComplex out{0.0, 0.0};
    double fl = (i < col_fglen[j]) ? fg[col_fgoff[j] + i] : 0.0;
    if (fl != 0.0) {
        double Gx = gx[i], Gy = gy[i], Gz = gz[i];
        double Gr = sqrt(Gx * Gx + Gy * Gy + Gz * Gz);
        const int l = col_l[j];
        const double y = cpu::pw::internal::real_spherical_harmonic(
            l, col_m[j], Gx, Gy, Gz, Gr);
        double phase = Gx * col_pos[3 * j] + Gy * col_pos[3 * j + 1]
                       + Gz * col_pos[3 * j + 2];
        double c = cos(phase), s = sin(phase);
        const auto il = cpu::pw::internal::minus_i_power(l);
        const double re_il = il.re, im_il = il.im;
        // im_l · exp(−i·phase) = (re_il + i·im_il)(c − i·s)
        double pr = re_il * c + im_il * s;
        double pi = im_il * c - re_il * s;
        double amp = pref * y * fl;
        out.x = amp * pr;
        out.y = amp * pi;
    }
    beta[static_cast<size_t>(j) * ng + i] = out;
}

/// work[i] = scale[i] * psi[i]  (real scale × complex).
__global__ void k_mul_real_scale(const cufftDoubleComplex* __restrict__ psi,
                                 const double* __restrict__ scale, int n,
                                 cufftDoubleComplex* __restrict__ work) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        double s = scale[i];
        work[i].x = s * psi[i].x;
        work[i].y = s * psi[i].y;
    }
}

/// F[ia] += 2 D pref Im(c* s_α) for each projector column (CPU twin).
__global__ void k_nl_force_from_proj(const cufftDoubleComplex* __restrict__ c,
                                     const cufftDoubleComplex* __restrict__ sx,
                                     const cufftDoubleComplex* __restrict__ sy,
                                     const cufftDoubleComplex* __restrict__ sz,
                                     const double* __restrict__ D,
                                     const int* __restrict__ atom, double pref,
                                     int ncol, double* __restrict__ forces) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= ncol)
        return;
    const double Dj = D[j];
    if (Dj == 0.0)
        return;
    const int ia = atom[j];
    if (ia < 0)
        return;
    // Im(conj(c) * s) = c.x * s.y - c.y * s.x
    const cufftDoubleComplex cj = c[j];
    const double scale = 2.0 * Dj * pref;
    const cufftDoubleComplex sjx = sx[j], sjy = sy[j], sjz = sz[j];
    atomicAdd(forces + 3 * ia + 0, scale * (cj.x * sjx.y - cj.y * sjx.x));
    atomicAdd(forces + 3 * ia + 1, scale * (cj.x * sjy.y - cj.y * sjy.x));
    atomicAdd(forces + 3 * ia + 2, scale * (cj.x * sjz.y - cj.y * sjz.x));
}

template <typename T>
void device_free(T*& p) {
    if (p) {
        cudaFree(p);
        p = nullptr;
    }
}

template <typename T>
T* device_alloc(size_t n) {
    T* p = nullptr;
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&p, n * sizeof(T)));
    return p;
}

} // namespace

// ── DeviceBandSolver ─────────────────────────────────────────────────

DeviceBandSolver::DeviceBandSolver(int fft_nx, int fft_ny, int fft_nz,
                                   int n_bands, cudaStream_t stream,
                                   double tolerance)
    : tolerance_(tolerance), nx_(fft_nx), ny_(fft_ny), nz_(fft_nz),
      nr_(fft_nx * fft_ny * fft_nz), n_bands_(n_bands), stream_(stream) {
    if (!(tolerance > 0) || !std::isfinite(tolerance))
        throw std::invalid_argument(
            "Davidson requires a finite positive tolerance");
    // A throwing handle or allocation must not leak the ones created before
    // it: release() tolerates partially constructed state.
    try {
        if (!stream_) {
            ATV_CUDA_CHECK(cudaStreamCreate(&stream_));
            owns_stream_ = true;
        }
        // FFTW plans in fft.cpp are (nz, ny, nx) with x fastest; match exactly.
        int shape[]{nz_, ny_, nx_};
        size_t workspace = 0;
        for (auto* plan : {&fft_plan_, &panel_plan_}) {
            size_t bytes = 0;
            check_cufft(cufftCreate(plan), "create band FFT");
            check_cufft(cufftSetAutoAllocation(*plan, 0),
                        "disable FFT allocation");
            check_cufft(cufftMakePlanMany(*plan, 3, shape, nullptr, 1, nr_,
                                          nullptr, 1, nr_, CUFFT_Z2Z,
                                          plan == &fft_plan_ ? 1 : n_bands_,
                                          &bytes),
                        "plan band FFT");
            check_cufft(cufftSetStream(*plan, stream_), "band FFT stream");
            workspace = std::max(workspace, bytes);
        }
        if (workspace) {
            d_fft_work_ = device_alloc<unsigned char>(workspace);
            for (auto plan : {fft_plan_, panel_plan_})
                check_cufft(cufftSetWorkArea(plan, d_fft_work_),
                            "band FFT workspace");
        }
        check_cublas(cublasCreate(&blas_), "cublasCreate");
        check_cublas(cublasSetStream(blas_, stream_), "cublasSetStream");
        check_cublas(cublasCreate(&blas_dev_), "cublasCreate device-pointer");
        check_cublas(
            cublasSetPointerMode(blas_dev_, CUBLAS_POINTER_MODE_DEVICE),
            "cublasSetPointerMode");
        check_cublas(cublasSetStream(blas_dev_, stream_),
                     "cublasSetStream device-pointer");
        constexpr size_t work_bytes = 4 * 1024 * 1024;
        d_blas_work_ = device_alloc<unsigned char>(work_bytes);
        for (auto handle : {blas_, blas_dev_})
            check_cublas(cublasSetWorkspace(handle, d_blas_work_, work_bytes),
                         "Davidson workspace");
        d_grid_ = device_alloc<cufftDoubleComplex>(size_t(nr_) * n_bands_);
        d_destinations_ = device_alloc<int>(n_bands_);
        d_ranks_ = device_alloc<int>(n_bands_ + 1);
        ATV_CUDA_CHECK(cudaMemsetAsync(d_ranks_, 0, sizeof(int), stream_));
        ATV_CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, scan_bytes_,
                                                     d_ranks_ + 1, d_ranks_ + 1,
                                                     n_bands_, stream_));
        d_scan_ = device_alloc<unsigned char>(scan_bytes_);
        d_nrm_ = device_alloc<double>(1 + 3 * n_bands_);
        d_state_ = device_alloc<unsigned char>(sizeof(DavidsonState));
        d_spectrum_ = device_alloc<double>(n_bands_);
    } catch (...) {
        release();
        throw;
    }
}

void DeviceBandSolver::free_tables() {
    for (auto sweep : sweeps_)
        if (sweep)
            cudaGraphExecDestroy(sweep);
    sweeps_.clear();
    device_free(d_idx_all_);
    device_free(d_tg_all_);
    device_free(d_qx_all_);
    device_free(d_qy_all_);
    device_free(d_qz_all_);
    device_free(d_cl_all_);
    device_free(d_cm_all_);
    device_free(d_co_all_);
    device_free(d_cn_all_);
    device_free(d_cia_all_);
    device_free(d_cd_all_);
    device_free(d_cp_all_);
    device_free(d_fg_all_);
    device_free(d_sub0_all_);
    device_free(d_ritz_cache_);
    ritz_stride_ = 0;
    ritz_spins_ = 0;
    device_free(d_beta_storage_);
    d_beta_ = nullptr;
    device_free(d_proj_c_);
    // Views into what was just freed.
    d_idx_ = nullptr;
    d_tg_ = nullptr;
    d_betad_ = nullptr;
    d_sub0_ = nullptr;
    ng_ = 0;
    n_proj_ = 0;
    n_sub0_ = 0;
    bound_k_ = -1;
}

DeviceBandSolver::~DeviceBandSolver() { release(); }

void DeviceBandSolver::release() noexcept {
    if (capturing_) {
        cudaGraph_t graph{};
        cudaStreamEndCapture(stream_, &graph);
    }
    if (run_)
        cudaGraphDestroy(run_);
    if (stream_)
        cudaStreamSynchronize(stream_);
    if (scf_graph_)
        cudaGraphExecDestroy(scf_graph_);
    device_free(d_seed_backup_);
    device_free(d_grid_);
    free_tables();
    device_free(d_sub_);
    device_free(d_hsub_);
    device_free(d_ritz_);
    device_free(d_hritz_);
    device_free(d_trial_);
    device_free(d_hdelta_);
    device_free(d_hs_);
    device_free(d_eig_);
#if CUDART_VERSION >= 12040
    device_free(d_eigen_work_);
    device_free(d_info_);
    if (params_)
        cusolverDnDestroyParams(params_);
    if (solver_)
        cusolverDnDestroy(solver_);
#endif
    device_free(d_work_);
    device_free(d_ovlp_);
    device_free(d_nrm_);
    device_free(d_state_);
    device_free(d_levels_);
    device_free(d_fermi_);
    if (h_fermi_)
        cudaFreeHost(h_fermi_);
    device_free(d_spectrum_);
    device_free(d_blas_work_);
    if (fft_plan_)
        cufftDestroy(fft_plan_);
    if (panel_plan_)
        cufftDestroy(panel_plan_);
    device_free(d_fft_work_);
    device_free(d_destinations_);
    device_free(d_ranks_);
    device_free(d_scan_);
    if (blas_)
        cublasDestroy(blas_);
    if (blas_dev_)
        cublasDestroy(blas_dev_);
    if (owns_stream_ && stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

void DeviceBandSolver::bind_grids(double* d_rho_accum, const double* d_veff_r) {
    rho_accum_ = d_rho_accum;
    veff_r_ = d_veff_r;
}

namespace {
/// Shared guard for every entry point that touches the borrowed grids.
inline void require_bound(const void* rho_accum, const void* veff_r) {
    if (!rho_accum || !veff_r)
        throw std::runtime_error(
            "cuda::pw::internal::DeviceBandSolver: bind_grids() must run "
            "before solve()/accumulate_density()");
}
} // namespace

void DeviceBandSolver::build_kpoints(
    const cpu::pw::internal::PWKMesh& mesh, std::span<const Vec3> positions,
    AccReal volume, const xt::xarray<std::complex<AccReal>>& trial) {
    const int n_k = static_cast<int>(mesh.gv_k.size());
    if (n_k <= 0)
        throw std::runtime_error(
            "DeviceBandSolver::build_kpoints: mesh.gv_k is empty — "
            "setup_pw_problem() must run first");

    n_kpts_ = n_k;
    pref_ = 4.0 * M_PI / std::sqrt(static_cast<double>(volume));

    k_ng_.assign(n_k, 0);
    k_ncol_.assign(n_k, 0);
    k_nsub_.assign(n_k, 0);
    k_goff_.assign(n_k, 0);
    k_coff_.assign(n_k, 0);
    k_fgoff_.assign(n_k, 0);
    k_soff_.assign(n_k, 0);

    // Host staging, filled once for every k-point. These are the exact
    // arrays the old per-iteration set_kpoint() rebuilt from scratch.
    std::vector<int> h_idx, h_cl, h_cm, h_co, h_cn, h_cia;
    std::vector<double> h_tg, h_qx, h_qy, h_qz, h_cd, h_cp, h_fg;
    std::vector<std::complex<AccReal>> h_sub0;

    std::vector<int> kinetic_rows, kinetic_points;
    std::vector<std::size_t> unit_offsets;
    std::size_t kinetic_size = 0;

    int max_ng = 0, max_ncol = 0;

    for (int ik = 0; ik < n_k; ++ik) {
        const auto point = mesh.point(ik);
        const auto& gv = point.modes;
        const int ng = gv.count();
        k_ng_[ik] = ng;
        k_goff_[ik] = h_idx.size();
        max_ng = std::max(max_ng, ng);

        // G → flat c2c FFT-grid index map (same modular fold as pad_to_fft).
        for (int ig = 0; ig < ng; ++ig) {
            const int ix = ((gv.h[ig] % nx_) + nx_) % nx_;
            const int iy = ((gv.k[ig] % ny_) + ny_) % ny_;
            const int iz = ((gv.l[ig] % nz_) + nz_) % nz_;
            h_idx.push_back(ix + nx_ * (iy + ny_ * iz));
            h_tg.push_back(static_cast<double>(gv.ekin[ig]));
            // Bloch states live on q = k+G (Y_lm direction, phase).
            h_qx.push_back(gv.g[ig][0] + gv.kvec[0]);
            h_qy.push_back(gv.g[ig][1] + gv.kvec[1]);
            h_qz.push_back(gv.g[ig][2] + gv.kvec[2]);
        }

        // ── KB projector columns ──
        // Flatten (atom, projector, m) into β columns. f_G offsets are
        // relative to this k's block, so the kernel receives a base pointer.
        k_coff_[ik] = h_cl.size();
        k_fgoff_[ik] = h_fg.size();
        const std::size_t fg_base = h_fg.size();
        for (std::size_t ia = 0; ia < point.projectors.size(); ++ia) {
            const auto& pos = positions[ia];
            for (std::size_t ip = 0; ip < point.projectors[ia].size(); ++ip) {
                const auto& proj = point.projectors[ia][ip];
                if (proj.d == AccReal(0))
                    continue;
                const int fg_off = static_cast<int>(h_fg.size() - fg_base);
                const int fg_len = static_cast<int>(std::min<std::size_t>(
                    proj.f_G.size(), static_cast<std::size_t>(ng)));
                for (int ig = 0; ig < fg_len; ++ig)
                    h_fg.push_back(static_cast<double>(proj.f_G[ig]));
                const int nm = 2 * proj.l + 1;
                for (int m = 0; m < nm; ++m) {
                    h_cl.push_back(proj.l);
                    h_cm.push_back(m);
                    h_cia.push_back(static_cast<int>(ia));
                    h_cd.push_back(static_cast<double>(proj.d));
                    h_cp.push_back(pos[0]);
                    h_cp.push_back(pos[1]);
                    h_cp.push_back(pos[2]);
                    h_co.push_back(fg_off);
                    h_cn.push_back(fg_len);
                }
            }
        }
        k_ncol_[ik] = static_cast<int>(h_cl.size() - k_coff_[ik]);
        max_ncol = std::max(max_ncol, k_ncol_[ik]);

        // ── Initial Davidson subspace ──
        // Preserve the CPU ordering at degenerate kinetic cutoffs. Pack
        // atomic and warm-start panels first, then expand unit columns
        // directly in the device tail without staging dense zeros.
        std::vector<std::complex<AccReal>> sub_host;
        k_nsub_[ik] = cpu::pw::internal::init_subspace(
            gv, point.orbitals, positions, trial, n_bands_, sub_host, nullptr,
            {}, nullptr, &kinetic_rows);
        if (kinetic_rows.empty()) {
            k_soff_[ik] = h_sub0.size();
            h_sub0.insert(h_sub0.end(), sub_host.begin(), sub_host.end());
        } else {
            kinetic_points.push_back(ik);
            k_soff_[ik] = kinetic_size;
            for (int row : kinetic_rows) {
                unit_offsets.push_back(kinetic_size + row);
                kinetic_size += ng;
            }
        }
    }
    for (int ik : kinetic_points)
        k_soff_[ik] += h_sub0.size();
    const auto seed_size = h_sub0.size() + kinetic_size;

    // Cache immutable, rotated KB columns for small meshes. Limit extra
    // storage to kBetaCacheBytes so a dense mesh retains the single-sphere
    // footprint (policy: a few % of the smallest supported device).
    constexpr std::size_t kBetaCacheBytes = std::size_t(64) << 20;
    const auto largest = std::size_t(max_ng) * max_ncol;
    constexpr std::size_t extra = kBetaCacheBytes / sizeof(cufftDoubleComplex);
    k_beta_offset_.resize(n_k);
    std::size_t beta_count = 0;
    for (int ik = 0; ik < n_k; ++ik) {
        const auto count = std::size_t(k_ng_[ik]) * k_ncol_[ik];
        if (count > largest + extra - beta_count) {
            k_beta_offset_.clear();
            beta_count = largest;
            break;
        }
        k_beta_offset_[ik] = beta_count;
        beta_count += count;
    }

    // Fail with the figure rather than a bare cudaMalloc error. The subspace
    // block dominates; k-batching is the answer if a cell ever exceeds this.
    const std::size_t bytes =
        h_idx.size() * sizeof(int) + h_tg.size() * sizeof(double)
        + (h_qx.size() + h_qy.size() + h_qz.size()) * sizeof(double)
        + (h_cl.size() + h_cm.size() + h_co.size() + h_cn.size() + h_cia.size())
              * sizeof(int)
        + (h_cd.size() + h_cp.size() + h_fg.size()) * sizeof(double)
        + seed_size * sizeof(cufftDoubleComplex)
        + unit_offsets.size() * sizeof(std::size_t)
        + beta_count * sizeof(cufftDoubleComplex);
    std::size_t free_b = 0, total_b = 0;
    ATV_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    if (bytes >= free_b)
        throw std::runtime_error(
            "DeviceBandSolver::build_kpoints: the per-k tables for "
            + std::to_string(n_k) + " k-points need "
            + std::to_string(bytes / (1024 * 1024)) + " MiB but only "
            + std::to_string(free_b / (1024 * 1024)) + " of "
            + std::to_string(total_b / (1024 * 1024))
            + " MiB is free on this device. Reduce k_mesh or ecut_ry; "
              "batching the k-tables is not implemented. (The Davidson "
              "subspace is allocated after this and is not counted here.)");

    auto upload_i = [this](const std::vector<int>& h, int*& d) {
        if (h.empty())
            return;
        d = device_alloc<int>(h.size());
        ATV_CUDA_CHECK(cudaMemcpyAsync(d, h.data(), h.size() * sizeof(int),
                                       cudaMemcpyHostToDevice, stream_));
    };
    auto upload_d = [this](const std::vector<double>& h, double*& d) {
        if (h.empty())
            return;
        d = device_alloc<double>(h.size());
        ATV_CUDA_CHECK(cudaMemcpyAsync(d, h.data(), h.size() * sizeof(double),
                                       cudaMemcpyHostToDevice, stream_));
    };

    free_tables();
    upload_i(h_idx, d_idx_all_);
    upload_d(h_tg, d_tg_all_);
    upload_d(h_qx, d_qx_all_);
    upload_d(h_qy, d_qy_all_);
    upload_d(h_qz, d_qz_all_);
    upload_i(h_cl, d_cl_all_);
    upload_i(h_cm, d_cm_all_);
    upload_i(h_co, d_co_all_);
    upload_i(h_cn, d_cn_all_);
    upload_i(h_cia, d_cia_all_);
    upload_d(h_cd, d_cd_all_);
    upload_d(h_cp, d_cp_all_);
    upload_d(h_fg, d_fg_all_);

    if (seed_size)
        d_sub0_all_ = device_alloc<cufftDoubleComplex>(seed_size);
    if (!h_sub0.empty()) {
        // std::complex<double> and cufftDoubleComplex are both two adjacent
        // doubles; the CPU path already relies on this layout equivalence.
        static_assert(sizeof(std::complex<AccReal>)
                          == sizeof(cufftDoubleComplex),
                      "initial subspace upload assumes layout equivalence");
        ATV_CUDA_CHECK(
            cudaMemcpyAsync(d_sub0_all_, h_sub0.data(),
                            h_sub0.size() * sizeof(cufftDoubleComplex),
                            cudaMemcpyHostToDevice, stream_));
    }
    std::unique_ptr<std::size_t, decltype(&cudaFree)> offsets(nullptr,
                                                              cudaFree);
    if (kinetic_size) {
        auto* columns = d_sub0_all_ + h_sub0.size();
        offsets.reset(device_alloc<std::size_t>(unit_offsets.size()));
        ATV_CUDA_CHECK(
            cudaMemcpyAsync(offsets.get(), unit_offsets.data(),
                            unit_offsets.size() * sizeof(std::size_t),
                            cudaMemcpyHostToDevice, stream_));
        ATV_CUDA_CHECK(cudaMemsetAsync(
            columns, 0, kinetic_size * sizeof(*columns), stream_));
        scatter_kinetic_seeds<<<(unit_offsets.size() + kBlock - 1) / kBlock,
                                kBlock, 0, stream_>>>(columns, offsets.get(),
                                                      unit_offsets.size());
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    // Host vectors go out of scope after this call — fence before return.
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));

    int max_capacity = 0;
    for (int point = 0; point < n_k; ++point)
        max_capacity =
            std::max(max_capacity,
                     panel_capacity(k_ng_[point], k_nsub_[point], n_bands_));
    ensure_subspace_capacity(max_ng, std::max(max_capacity, n_bands_ + 2));

    // Packed β per k when it fits the cache budget, else one sphere rebuilt
    // by bind_kpoint; ⟨β|ψ⟩ for at most one n_bands panel.
    if (max_ncol > 0) {
        d_beta_storage_ = device_alloc<cufftDoubleComplex>(beta_count);
        if (!k_beta_offset_.empty())
            for (int ik = 0; ik < n_k; ++ik)
                if (k_ncol_[ik])
                    build_beta(ik, d_beta_storage_ + k_beta_offset_[ik]);
        d_proj_c_ =
            device_alloc<cufftDoubleComplex>(size_t(max_ncol) * n_bands_);
    }
    sweeps_.resize(n_k);
    if (veff_r_) {
        for (int point = 0; point < n_k; ++point) {
            bind_kpoint(point);
            capture_sweep();
        }
    }
    bound_k_ = -1;
}

void DeviceBandSolver::bind_kpoint(int ik) {
    if (ik < 0 || ik >= n_kpts_)
        throw std::runtime_error(
            "DeviceBandSolver::bind_kpoint: k-point index " + std::to_string(ik)
            + " out of range for " + std::to_string(n_kpts_)
            + " built k-points (build_kpoints() must run first)");

    ng_ = k_ng_[ik];
    n_proj_ = k_ncol_[ik];
    n_sub0_ = k_nsub_[ik];
    bound_k_ = ik;

    const std::size_t go = k_goff_[ik], co = k_coff_[ik];
    d_idx_ = d_idx_all_ + go;
    d_tg_ = d_tg_all_ + go;
    d_betad_ = d_cd_all_ ? d_cd_all_ + co : nullptr;
    d_sub0_ = d_sub0_all_ ? d_sub0_all_ + k_soff_[ik] : nullptr;

    d_beta_ = nullptr;
    if (n_proj_ > 0) {
        if (k_beta_offset_.empty())
            build_beta(ik, d_beta_storage_);
        d_beta_ =
            d_beta_storage_ + (k_beta_offset_.empty() ? 0 : k_beta_offset_[ik]);
    }
}

void DeviceBandSolver::build_beta(int ik, cufftDoubleComplex* destination) {
    const auto go = k_goff_[ik], co = k_coff_[ik];
    const dim3 grid(n_blocks(k_ng_[ik]), k_ncol_[ik]);
    k_build_beta<<<grid, kBlock, 0, stream_>>>(
        d_qx_all_ + go, d_qy_all_ + go, d_qz_all_ + go, d_cl_all_ + co,
        d_cm_all_ + co, d_cp_all_ + 3 * co, d_co_all_ + co, d_cn_all_ + co,
        d_fg_all_ ? d_fg_all_ + k_fgoff_[ik] : nullptr, pref_, k_ng_[ik],
        k_ncol_[ik], destination);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void DeviceBandSolver::ensure_subspace_capacity(int ng, int cap) {
    // Per-vector length must cover the largest k-sphere bound so far —
    // k-spheres differ in size, so growth in EITHER dimension reallocates.
    if (cap <= cap_sub_ && ng <= ng_cap_ && d_sub_ != nullptr)
        return;
    device_free(d_sub_);
    device_free(d_hsub_);
    device_free(d_ritz_);
    device_free(d_hritz_);
    device_free(d_trial_);
    device_free(d_hdelta_);
    device_free(d_hs_);
    device_free(d_eig_);

    device_free(d_work_);
    device_free(d_ovlp_);
    cap_sub_ = std::max(cap, cap_sub_);
    ng_cap_ = std::max(ng, ng_cap_);
    cap = cap_sub_;
    size_t ngs = static_cast<size_t>(ng_cap_);
    d_sub_ = device_alloc<cufftDoubleComplex>(ngs * cap);
    d_hsub_ = device_alloc<cufftDoubleComplex>(ngs * cap);
    d_ritz_ = device_alloc<cufftDoubleComplex>(ngs * n_bands_);
    d_trial_ = device_alloc<cufftDoubleComplex>(ngs * n_bands_);
    d_hdelta_ = device_alloc<cufftDoubleComplex>(ngs * n_bands_);
    d_hritz_ = device_alloc<cufftDoubleComplex>(ngs * n_bands_);
    d_hs_ = device_alloc<cufftDoubleComplex>(static_cast<size_t>(cap) * cap);
    d_eig_ = device_alloc<double>(cap);
    d_work_ = device_alloc<cufftDoubleComplex>(ngs * n_bands_);
    d_ovlp_ = device_alloc<cufftDoubleComplex>(size_t(cap) * n_bands_);

#if CUDART_VERSION >= 12040
    if (!solver_) {
        check_projection_solver(cusolverDnCreate(&solver_));
        check_projection_solver(cusolverDnSetStream(solver_, stream_));
        check_projection_solver(cusolverDnCreateParams(&params_));
        d_info_ = device_alloc<int>(1);
    }
    // Workspace size can jump at a cuSOLVER algorithm crossover. Query
    // each captured order, including the ragged end of each k sphere.
    size_t bytes = 0;
    auto reserve = [&](int width) {
        size_t host = 0, device = 0;
        check_projection_solver(cusolverDnXsyevBatched_bufferSize(
            solver_, params_, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
            width, CUDA_C_64F, d_hs_, width, CUDA_R_64F, d_eig_, CUDA_C_64F,
            &device, &host, 1));
        if (host)
            throw std::runtime_error(
                "PW projection requires device-only workspace");
        bytes = std::max(bytes, device);
    };
    for (int k = 0; k < n_kpts_; ++k)
        projection_widths(
            n_bands_, panel_capacity(k_ng_[k], k_nsub_[k], n_bands_), reserve);
    if (bytes > eigen_bytes_) {
        device_free(d_eigen_work_);
        d_eigen_work_ = device_alloc<unsigned char>(bytes);
        eigen_bytes_ = bytes;
    }
#endif
}

void DeviceBandSolver::inverse_panel(const cufftDoubleComplex* psi,
                                     int columns) {
    // The batched FFT plan always transforms its complete width.
    const int width = columns == 1 ? 1 : n_bands_;
    ATV_CUDA_CHECK(cudaMemsetAsync(
        d_grid_, 0, size_t(width) * nr_ * sizeof(*d_grid_), stream_));
    k_scatter<<<dim3(n_blocks(ng_), columns), kBlock, 0, stream_>>>(
        psi, d_idx_, ng_, d_grid_, nr_);
    check_cufft(cufftExecZ2Z(columns == 1 ? fft_plan_ : panel_plan_, d_grid_,
                             d_grid_, CUFFT_INVERSE),
                "inverse band FFT");
}

void DeviceBandSolver::apply_h(const cufftDoubleComplex* psi,
                               cufftDoubleComplex* hpsi, int columns) {
    inverse_panel(psi, columns);
    k_mul_veff<<<dim3(n_blocks(nr_), columns), kBlock, 0, stream_>>>(
        d_grid_, veff_r_, nr_);
    check_cufft(cufftExecZ2Z(columns == 1 ? fft_plan_ : panel_plan_, d_grid_,
                             d_grid_, CUFFT_FORWARD),
                "Z2Z forward (H·psi)");
    k_gather_combine<<<dim3(n_blocks(ng_), columns), kBlock, 0, stream_>>>(
        d_grid_, d_idx_, d_tg_, psi, 1.0 / static_cast<double>(nr_), ng_, hpsi,
        nr_);
    ATV_CUDA_CHECK(cudaGetLastError());

    if (n_proj_ > 0) {
        const cuDoubleComplex one{1.0, 0.0}, zero{0.0, 0.0};
        // c = βᴴ ψ
        check_cublas(cublasZgemm(blas_, CUBLAS_OP_C, CUBLAS_OP_N, n_proj_,
                                 columns, ng_, &one, d_beta_, ng_, psi, ng_,
                                 &zero, d_proj_c_, n_proj_),
                     "Zgemm beta^H psi");
        k_scale_cols<<<dim3(n_blocks(n_proj_), columns), kBlock, 0, stream_>>>(
            d_proj_c_, d_betad_, n_proj_);
        ATV_CUDA_CHECK(cudaGetLastError());
        // Hψ += β (D∘c)
        check_cublas(cublasZgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, ng_, columns,
                                 n_proj_, &one, d_beta_, ng_, d_proj_c_,
                                 n_proj_, &one, hpsi, ng_),
                     "Zgemm beta c");
    }
}

void DeviceBandSolver::solve(xt::xarray<AccReal>& eigenvalues, int max_iter,
                             double tolerance, bool reuse, int spin) {
    require_bound(rho_accum_, veff_r_);
    if (bound_k_ < 0)
        throw std::runtime_error(
            "DeviceBandSolver::solve: bind_kpoint() must select a k-point "
            "built by build_kpoints() first");
    if (!(tolerance > 0) || !std::isfinite(tolerance))
        throw std::invalid_argument(
            "Davidson requires a finite positive tolerance");
    int nb = n_bands_;

    eigenvalues.resize({static_cast<std::size_t>(nb)});
    enqueue_solve(max_iter, tolerance,
                  reuse ? cached_ritz(bound_k_, spin) : nullptr);
    DavidsonState result{};
    ATV_CUDA_CHECK(cudaMemcpyAsync(&result, d_state_, sizeof(result),
                                   cudaMemcpyDeviceToHost, stream_));
    ATV_CUDA_CHECK(cudaMemcpyAsync(eigenvalues.data(), d_spectrum_,
                                   nb * sizeof(double), cudaMemcpyDeviceToHost,
                                   stream_));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (result.failure)
        throw std::runtime_error("CUDA Davidson projection failed: "
                                 + std::to_string(result.failure));
}

void DeviceBandSolver::solve(xt::xarray<AccReal>& eigenvalues, int max_iter) {
    solve(eigenvalues, max_iter, tolerance_, false, 0);
}

void DeviceBandSolver::enqueue_solve(int max_iter, double tolerance,
                                     const cufftDoubleComplex* guesses) {
    initialize_panel(max_iter, tolerance, guesses);
    if (capturing_)
        append_sweep(derivatives_);
    else if (sweeps_[bound_k_])
        ATV_CUDA_CHECK(cudaGraphLaunch(sweeps_[bound_k_], stream_));
    else
        for (int round = 0; round < max_iter; ++round)
            enqueue_sweep();
}

// A tall, narrow Q†X gives GEMM too few output tiles. Split its
// contracted dimension over G tiles and reduce complex partial dots.
__global__ void panel_overlap(const cuDoubleComplex* q,
                              const cuDoubleComplex* x, int ng, int rank,
                              cuDoubleComplex* out) {
    const int pair = blockIdx.y;
    const int g = blockIdx.x * kBlock + threadIdx.x;
    double re = 0, im = 0;
    if (g < ng) {
        auto a = q[size_t(pair % rank) * ng + g],
             b = x[size_t(pair / rank) * ng + g];
        re = a.x * b.x + a.y * b.y;
        im = a.x * b.y - a.y * b.x;
    }
    __shared__ LevelReduce::TempStorage temp;
    re = LevelReduce(temp).Sum(re);
    __syncthreads();
    im = LevelReduce(temp).Sum(im);
    if (!threadIdx.x) {
        atomicAdd(&out[pair].x, re);
        atomicAdd(&out[pair].y, im);
    }
}

// Match pw_subspace.cpp's recursive two-pass projection. Each right
// subpanel depends on the normalized left half, including its zero
// columns. Only the leaf norm is scalar. Seed norms must survive restarts.
void DeviceBandSolver::orthogonalize_panel(cufftDoubleComplex* panel,
                                           int retained,
                                           const double* residual) {
    const int ng = ng_;
    const cuDoubleComplex one{1., 0.}, zero{0., 0.}, minus_one{-1., 0.};
    auto append = [&](auto&& self, const cuDoubleComplex* q, int rank,
                      int first, int count) -> void {
        auto* x = panel + size_t(first) * ng;
        for (int pass = 0; rank && pass < 2; ++pass) {
            if (rank * count < n_blocks(ng) && rank * count <= 65535) {
                ATV_CUDA_CHECK(cudaMemsetAsync(
                    d_ovlp_, 0, sizeof(*d_ovlp_) * rank * count, stream_));
                panel_overlap<<<dim3(n_blocks(ng), rank * count), kBlock, 0,
                                stream_>>>(q, x, ng, rank, d_ovlp_);
            } else
                check_cublas(cublasZgemm(blas_, CUBLAS_OP_C, CUBLAS_OP_N, rank,
                                         count, ng, &one, q, ng, x, ng, &zero,
                                         d_ovlp_, rank),
                             "panel overlap");
            check_cublas(cublasZgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, ng, count,
                                     rank, &minus_one, q, ng, d_ovlp_, rank,
                                     &one, x, ng),
                         "panel projection");
        }
        if (count > 1) {
            const int left = count / 2;
            self(self, nullptr, 0, first, left);
            self(self, x, left, first + left, count - left);
            return;
        }
        auto* norm = residual ? d_nrm_ : d_nrm_ + 1 + first;
        check_cublas(cublasDznrm2(blas_dev_, ng, x, 1, norm), "panel norm");
        if (residual)
            normalize_direction<<<n_blocks(ng), kBlock, 0, stream_>>>(
                reinterpret_cast<DavidsonState*>(d_state_), x, ng, norm,
                residual + first, n_bands_, d_ranks_ + 1 + first);
        else
            k_normalize<<<n_blocks(ng), kBlock, 0, stream_>>>(x, norm, ng,
                                                              kSeedCutoff);
    };
    append(append, d_sub_, retained, 0, n_bands_);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void DeviceBandSolver::initialize_panel(int max_iter, double tolerance,
                                        const cufftDoubleComplex* guesses,
                                        const FermiState* scf, bool adaptive) {
    const int ng = ng_, nb = n_bands_;

    // ── Initial subspace ──
    // Identical to the CPU solver, but built once per k-point by
    // build_kpoints() rather than per SCF iteration: init_subspace() is a
    // pure function of the geometry, so this copy is device→device and no
    // O(n_G) array crosses PCIe here.
    if (max_iter < 1)
        throw std::invalid_argument(
            "Davidson requires a positive iteration budget");
    const int rounds = n_sub0_ == ng ? 1 : max_iter;
    const int capacity = panel_capacity(ng, n_sub0_, nb);
    // Warm-start guesses (this k-point's previous orbitals) need one free
    // block beyond the seeds; a full panel solves without them.
    const int guess_count = guesses && n_sub0_ + nb < capacity ? nb : 0;
    auto* state = reinterpret_cast<DavidsonState*>(d_state_);
    initialize<<<1, 1, 0, stream_>>>(state, n_sub0_ + guess_count, rounds,
                                     tolerance, n_sub0_, guess_count, scf,
                                     adaptive);
    const auto bytes = static_cast<size_t>(ng) * sizeof(cufftDoubleComplex);
    ATV_CUDA_CHECK(cudaMemsetAsync(d_ritz_, 0, nb * bytes, stream_));
    ATV_CUDA_CHECK(
        cudaMemsetAsync(d_spectrum_, 0, nb * sizeof(double), stream_));
    ATV_CUDA_CHECK(cudaMemsetAsync(d_sub_, 0, capacity * bytes, stream_));
    ATV_CUDA_CHECK(cudaMemsetAsync(d_hsub_, 0, capacity * bytes, stream_));
    ATV_CUDA_CHECK(cudaMemcpyAsync(d_sub_, d_sub0_, n_sub0_ * bytes,
                                   cudaMemcpyDeviceToDevice, stream_));
    if (guess_count > 0) {
        // Retain the independent pool: project each guess twice against the
        // columns before it and zero the numerically dependent ones, whose
        // projected roots exclude_dependent then lifts above the window.
        auto* panel = d_sub_ + size_t(n_sub0_) * ng;
        ATV_CUDA_CHECK(cudaMemcpyAsync(panel, guesses, guess_count * bytes,
                                       cudaMemcpyDeviceToDevice, stream_));
        orthogonalize_panel(panel, n_sub0_, nullptr);
    }
    const int initial = n_sub0_ + guess_count;
    for (int col = 0; col < initial;) {
        const auto offset = static_cast<size_t>(col) * ng;
        const int columns = std::min(initial - col, nb);
        apply_h(d_sub_ + offset, d_hsub_ + offset, columns);
        col += columns;
    }
}

void DeviceBandSolver::fill_fermi(const double* spectrum, double* occupations,
                                  FermiState* state, int bands, int channels,
                                  int electrons, double width,
                                  cudaStream_t stream,
                                  electronic::Smearing filling, int points,
                                  const double* weights, int alpha) {
    const bool fixed = filling == electronic::Smearing::none;
    const bool valid =
        fixed
            ? (channels == 1 ? electrons == 2LL * bands
                             : alpha > 0 && alpha <= bands && electrons >= alpha
                                   && electrons - alpha <= bands)
            : (filling == electronic::Smearing::fermi_dirac
               || filling == electronic::Smearing::gaussian
               || filling == electronic::Smearing::methfessel_paxton)
                  && std::isfinite(width) && width > 0;
    if (points < 1 || (points > 1 && !weights) || bands < 1
        || (channels != 1 && channels != 2) || electrons <= 0
        || bands > INT_MAX / channels / points || electrons > 2LL * bands
        || !valid)
        throw std::invalid_argument("invalid PW spectrum or width");
    Levels levels{spectrum,  weights, bands, channels, points,
                  electrons, alpha,   width, filling};
    int blocks = n_blocks(bands * channels * points);
    reset_filling<<<1, 1, 0, stream>>>(state);
    validate_levels<<<blocks, kBlock, 0, stream>>>(levels, state);
    if (!fixed) {
#if CUDART_VERSION >= 12040
        cudaStreamCaptureStatus status;
        cudaGraph_t graph{};
        ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(
            stream, &status, nullptr, &graph, nullptr, nullptr, nullptr));
        // Standalone fill calls own a temporary graph. SCF and derivatives
        // append the same WHILE directly to their setup-time capture.
        bool standalone = status == cudaStreamCaptureStatusNone;
        if (standalone) {
            ATV_CUDA_CHECK(cudaGraphCreate(&graph, 0));
            ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
                stream, graph, nullptr, nullptr, 0,
                cudaStreamCaptureModeThreadLocal));
        }
        cudaGraphConditionalHandle handle;
        ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
            &handle, graph, 0, cudaGraphCondAssignDefault));
        start_root<<<1, 1, 0, stream>>>(levels, state, handle);
        const cudaGraphNode_t* tails = nullptr;
        size_t count = 0;
        ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(
            stream, &status, nullptr, nullptr, &tails, nullptr, &count));
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.type = cudaGraphCondTypeWhile;
        params.conditional.size = 1;
        params.conditional.handle = handle;
        cudaGraphNode_t node;
        ATV_CUDA_CHECK(
            cudaGraphAddNode(&node, graph, tails, nullptr, count, &params));
        cudaGraph_t captured{};
        ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
        ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
            stream, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
            cudaStreamCaptureModeThreadLocal));
        count_levels<<<blocks, kBlock, 0, stream>>>(levels, state);
        advance_root<<<1, 1, 0, stream>>>(levels, state, handle);
        ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
        if (standalone) {
            cudaGraphExec_t exec{};
            ATV_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
            ATV_CUDA_CHECK(cudaGraphLaunch(exec, stream));
            ATV_CUDA_CHECK(cudaGraphExecDestroy(exec));
            ATV_CUDA_CHECK(cudaGraphDestroy(graph));
        } else {
            ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
                stream, graph, &node, nullptr, 1,
                cudaStreamCaptureModeThreadLocal));
        }
#else
        throw std::runtime_error("PW smearing graph requires CUDA 12.4");
#endif
    }
    assign_levels<<<blocks, kBlock, 0, stream>>>(levels, occupations, state);
    check_filling<<<1, 1, 0, stream>>>(state, electrons);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void DeviceBandSolver::enqueue_fermi(DeviceDensity& density, int channels,
                                     int electrons, double width, double volume,
                                     double ewald, double tolerance, int budget,
                                     FermiState* destination,
                                     electronic::Smearing filling, int alpha,
                                     std::span<const double> weights,
                                     DeviceDensity* predictor,
                                     FinalState requested) {
#if CUDART_VERSION >= 12040
    const bool energy_only =
        requested == FinalState::energy || requested == FinalState::strain;
    if (budget < 1 || weights.size() != std::size_t(n_kpts_)
        || density.stream() != stream_ || d_levels_
        || (destination && energy_only) || (channels != 1 && channels != 2)
        || ritz_spins_ < channels)
        throw std::invalid_argument("invalid PW smearing graph binding");
    bind_kpoint(0);
    const bool adaptive =
        channels == 1 && filling != electronic::Smearing::none;
    const bool spin_smear =
        channels == 2 && filling != electronic::Smearing::none;
    if (adaptive || spin_smear)
        d_seed_backup_ = device_alloc<cufftDoubleComplex>(
            2 * std::size_t(ng_cap_) * cap_sub_);
    const std::size_t levels = std::size_t(channels) * n_bands_ * n_kpts_;
    d_levels_ = device_alloc<double>(2 * levels + n_kpts_);
    auto* d_weights = d_levels_ + 2 * levels;
    ATV_CUDA_CHECK(cudaMemcpyAsync(d_weights, weights.data(),
                                   weights.size_bytes(), cudaMemcpyHostToDevice,
                                   stream_));
    ATV_CUDA_CHECK(cudaMemsetAsync(
        d_ritz_cache_, 0, ritz_stride_ * channels * sizeof(cufftDoubleComplex),
        stream_));
    if (!destination) {
        if (requested == FinalState::strain) {
            strain_channels_ = channels;
            packet_bytes_ +=
                channels * ritz_stride_ * sizeof(cufftDoubleComplex)
                + levels * sizeof(double);
        }
        ATV_CUDA_CHECK(cuda::device_malloc(&d_fermi_, packet_bytes_));
        ATV_CUDA_CHECK(cudaMallocHost(&h_fermi_, packet_bytes_));
    }
    auto* state = destination ? destination : d_fermi_;
    double* occupations = d_levels_ + levels;
    ATV_CUDA_CHECK(cudaMemsetAsync(state, 0, sizeof(FermiState), stream_));
    ATV_CUDA_CHECK(cudaGraphCreate(&run_, 0));
    cudaGraphConditionalHandle outer;
    ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
        &outer, run_, 1, cudaGraphCondAssignDefault));
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;
    params.conditional.handle = outer;
    cudaGraphNode_t loop;
    ATV_CUDA_CHECK(cudaGraphAddNode(&loop, run_, nullptr, nullptr, 0, &params));
    const auto body = params.conditional.phGraph_out[0];
    begin_capture(body);
    if (channels == 2)
        density.sync_total_rho();
    density.hartree();
    if (channels == 2)
        density.exchange_correlation_spin();
    else {
        density.exchange_correlation(predictor, state, tolerance_, budget);
        if (density.ts)
            density.update_ts();
        density.assemble_veff();
    }
    for (int spin = 0; spin < channels; ++spin) {
        if (channels == 2)
            density.assemble_veff_spin(spin);
        for (int k = 0; k < n_kpts_; ++k) {
            bind_kpoint(k);
            initialize_panel(40, tolerance_, cached_ritz(k, spin), state,
                             adaptive);
            if ((adaptive || spin_smear)
                && n_sub0_ + n_bands_
                       < panel_capacity(ng_, n_sub0_, n_bands_)) {
                const auto* previous = cached_ritz(k, spin);
                apply_h(previous, d_hritz_, n_bands_);
                predict_panel<<<n_blocks(ng_ * (n_sub0_ + n_bands_)), kBlock, 0,
                                stream_>>>(
                    state, spin_smear ? INFINITY : tolerance_, budget, ng_,
                    n_bands_, n_sub0_ + n_bands_, previous, d_hritz_, d_sub_,
                    d_hsub_, d_seed_backup_,
                    reinterpret_cast<DavidsonState*>(d_state_));
            }
            append_sweep(body);
            auto* panel = reinterpret_cast<DavidsonState*>(d_state_);
            check_projection<<<1, 1, 0, stream_>>>(panel, state);
            ATV_CUDA_CHECK(cudaMemcpyAsync(
                d_levels_ + (spin * n_kpts_ + k) * n_bands_, d_spectrum_,
                n_bands_ * sizeof(double), cudaMemcpyDeviceToDevice, stream_));
            stash_ritz(spin);
        }
    }
    fill_fermi(d_levels_, occupations, state, n_bands_, channels, electrons,
               width, stream_, filling, n_kpts_, d_weights, alpha);
    for (int spin = 0; spin < channels; ++spin) {
        density.zero_accumulator();
        for (int k = 0; k < n_kpts_; ++k) {
            bind_kpoint(k);
            accumulate_device_density(
                cached_ritz(k, spin),
                occupations + (k * channels + spin) * n_bands_, volume);
        }
        if (channels == 2)
            density.collect_spin_out(spin);
        else
            density.collect();
    }
    // Contract the potentials against their input density, before Pulay
    // replaces it. Spin mixing writes the joint residual to terms[4].
    const double* terms = channels == 2 ? density.reduce_spin_device(volume)
                                        : density.reduce_device(volume, true);
    if (channels == 2)
        density.mix_spin(0, &state->iterations);
    else
        density.mix(0, &state->iterations);
    finish_iteration<<<1, 1, 0, stream_>>>(
        state, terms, ewald, tolerance, budget, tolerance_, adaptive,
        spin_smear, density.ts ? density.ts->correction() : nullptr, outer);
    end_capture();
    // finish_iteration already wrote the free energy. In particular, the
    // twelve independent strain solves consume no final potential or bands.
    if (energy_only) {
        launch_fermi();
        return;
    }
    // A large mesh can saturate the host launch queue even within a
    // straight-line graph. Keep the complete derivative tail in one
    // conditional body, dispatched by the device after the SCF loop.
    cudaGraphConditionalHandle accepted;
    ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
        &accepted, run_, 0, cudaGraphCondAssignDefault));
    begin_capture(run_, loop);
    const bool require_convergence =
        requested == FinalState::converged_derivatives;
    admit_derivatives<<<1, 1, 0, stream_>>>(state, require_convergence,
                                            accepted);
    cudaStreamCaptureStatus status;
    const cudaGraphNode_t* tails = nullptr;
    size_t count = 0;
    ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream_, &status, nullptr, nullptr,
                                            &tails, nullptr, &count));
    cudaGraphNodeParams branch{};
    branch.type = cudaGraphNodeTypeConditional;
    branch.conditional.type = cudaGraphCondTypeIf;
    branch.conditional.size = 1;
    branch.conditional.handle = accepted;
    cudaGraphNode_t node;
    ATV_CUDA_CHECK(
        cudaGraphAddNode(&node, run_, tails, nullptr, count, &branch));
    end_capture();
    derivatives_ = branch.conditional.phGraph_out[0];
    begin_capture(derivatives_);
    // Rebuild from the accepted mixed density. Derivative consumers assemble
    // each spin potential just before its k sweep on this same stream.
    density.hartree();
    if (channels == 2)
        density.exchange_correlation_spin();
    else {
        density.exchange_correlation();
        if (density.ts)
            density.update_ts();
        density.assemble_veff();
    }
    if (!destination) {
        if (channels == 2)
            density.assemble_veff_spin(0);
        launch_fermi();
    }
#else
    throw std::runtime_error("PW smearing graph requires CUDA 12.4");
#endif
}

void DeviceBandSolver::begin_capture(cudaGraph_t graph,
                                     cudaGraphNode_t dependency) {
#if CUDART_VERSION >= 12040
    ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
        stream_, graph, dependency ? &dependency : nullptr, nullptr,
        dependency ? 1 : 0, cudaStreamCaptureModeThreadLocal));
    capturing_ = true;
#else
    throw std::runtime_error("PW smearing graph requires CUDA 12.4");
#endif
}

void DeviceBandSolver::end_capture() {
    cudaGraph_t captured{};
    capturing_ = false;
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream_, &captured));
}

void DeviceBandSolver::append_sweep(cudaGraph_t graph) {
#if CUDART_VERSION >= 12040
    cudaGraphConditionalHandle inner;
    ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
        &inner, graph, 0, cudaGraphCondAssignDefault));
    begin_sweep<<<1, 1, 0, stream_>>>(inner);
    cudaStreamCaptureStatus status;
    const cudaGraphNode_t* tails = nullptr;
    size_t count = 0;
    ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream_, &status, nullptr, nullptr,
                                            &tails, nullptr, &count));
    std::vector<cudaGraphNode_t> dependencies(tails, tails + count);
    end_capture();
    cudaGraphNodeParams sweep{};
    sweep.type = cudaGraphNodeTypeConditional;
    sweep.conditional.type = cudaGraphCondTypeWhile;
    sweep.conditional.size = 1;
    sweep.conditional.handle = inner;
    cudaGraphNode_t node;
    ATV_CUDA_CHECK(cudaGraphAddNode(&node, graph, dependencies.data(), nullptr,
                                    count, &sweep));
    begin_capture(sweep.conditional.phGraph_out[0]);
    enqueue_sweep(sweep.conditional.phGraph_out[0]);
    auto* panel = reinterpret_cast<DavidsonState*>(d_state_);
    repeat_sweep<<<1, 1, 0, stream_>>>(panel, inner);
    end_capture();
    begin_capture(graph, node);
#else
    throw std::runtime_error("PW smearing graph requires CUDA 12.4");
#endif
}

void DeviceBandSolver::launch_fermi() {
    if (!run_ || scf_graph_)
        throw std::logic_error("no pending PW graph to launch");
    if (capturing_)
        end_capture();
    // Retain both graphs through retrieval. Destroying an executing
    // conditional graph can block until the last iteration.
    ATV_CUDA_CHECK(cudaGraphInstantiate(&scf_graph_, run_, 0));
#if CUDART_VERSION >= 12040
    // Separate upload from execution. With sixteen spin/k panels a lazy
    // first upload can keep cudaGraphLaunch blocked through the SCF loop.
    ATV_CUDA_CHECK(cudaGraphUpload(scf_graph_, stream_));
#endif
    ATV_CUDA_CHECK(cudaGraphLaunch(scf_graph_, stream_));
}

FermiState DeviceBandSolver::retrieve_fermi(
    std::vector<cpu::pw::internal::FinalBandBlock>* bands,
    std::span<const double> weights) {
    if (!h_fermi_)
        throw std::logic_error("no standalone PW smearing result");
    if (bool(bands) != bool(strain_channels_)
        || (bands && weights.size() != std::size_t(n_kpts_)))
        throw std::invalid_argument("PW strain packet output mismatch");
    // Both caches are already spin-major. Append them in two bulk copies,
    // independent of the number of distinct plane-wave spheres.
    const auto orbitals =
        strain_channels_ * ritz_stride_ * sizeof(cufftDoubleComplex);
    if (bands) {
        auto* data = reinterpret_cast<std::byte*>(d_fermi_ + 1);
        ATV_CUDA_CHECK(cudaMemcpyAsync(data, d_ritz_cache_, orbitals,
                                       cudaMemcpyDeviceToDevice, stream_));
        ATV_CUDA_CHECK(
            cudaMemcpyAsync(data + orbitals, d_levels_,
                            packet_bytes_ - sizeof(FermiState) - orbitals,
                            cudaMemcpyDeviceToDevice, stream_));
    }
    ATV_CUDA_CHECK(cudaMemcpyAsync(h_fermi_, d_fermi_, packet_bytes_,
                                   cudaMemcpyDeviceToHost, stream_));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (h_fermi_->failure)
        throw std::runtime_error("PW projection, filling or reduction failed");
    if (bands && h_fermi_->converged) {
        const auto* data = reinterpret_cast<const std::byte*>(h_fermi_ + 1);
        const auto* levels = data + orbitals;
        for (int spin = 0; spin < strain_channels_; ++spin) {
            for (int k = 0; k < n_kpts_; ++k) {
                auto& block = bands->emplace_back();
                block.spin = spin;
                block.ik = k;
                block.k_weight = weights[k];
                block.coefficients.resize(
                    {std::size_t(n_bands_), std::size_t(k_ng_[k])});
                block.epsilon_ha.resize(n_bands_);
                const auto bytes =
                    block.coefficients.size() * sizeof(cufftDoubleComplex);
                std::memcpy(block.coefficients.data(), data, bytes);
                std::memcpy(block.epsilon_ha.data(), levels,
                            n_bands_ * sizeof(double));
                data += bytes;
                levels += n_bands_ * sizeof(double);
            }
        }
    }
    return *h_fermi_;
}

void DeviceBandSolver::accumulate_device_density(
    const cufftDoubleComplex* panel, const double* occupations, double volume) {
    inverse_panel(panel, n_bands_);
    k_accum_density<<<n_blocks(nr_), kBlock, 0, stream_>>>(
        d_grid_, 1. / volume, nr_, rho_accum_, occupations, n_bands_);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void DeviceBandSolver::capture_sweep() {
#if CUDART_VERSION >= 12040
    cudaGraph_t graph = nullptr;
    ATV_CUDA_CHECK(cudaGraphCreate(&graph, 0));
    try {
        begin_capture(graph);
        append_sweep(graph);
        end_capture();
        ATV_CUDA_CHECK(cudaGraphInstantiate(&sweeps_[bound_k_], graph, 0));
    } catch (...) {
        if (capturing_) {
            cudaGraph_t captured{};
            cudaStreamEndCapture(stream_, &captured);
            capturing_ = false;
        }
        cudaGraphDestroy(graph);
        throw;
    }
    ATV_CUDA_CHECK(cudaGraphDestroy(graph));
#endif
}

void DeviceBandSolver::project_ritz(int n_sub) {
    const int ng = ng_, nb = n_bands_;
    auto* state = reinterpret_cast<DavidsonState*>(d_state_);
    const cuDoubleComplex c_one{1.0, 0.0}, c_zero{0.0, 0.0};
    // Subspace Hamiltonian Hs = Vᴴ (HV)
    check_cublas(
        cublasZgemm(blas_, CUBLAS_OP_C, CUBLAS_OP_N, n_sub, n_sub, ng, &c_one,
                    reinterpret_cast<const cuDoubleComplex*>(d_sub_), ng,
                    reinterpret_cast<const cuDoubleComplex*>(d_hsub_), ng,
                    &c_zero, reinterpret_cast<cuDoubleComplex*>(d_hs_), n_sub),
        "Zgemm V^H HV");
    projection_bound<<<n_sub, kBlock, 0, stream_>>>(state, d_hs_, n_sub);
    pad_projection<<<n_blocks(n_sub * n_sub), kBlock, 0, stream_>>>(
        state, d_hs_, n_sub, d_nrm_ + 1);
#if CUDART_VERSION >= 12040
    check_projection_solver(cusolverDnXsyevBatched(
        solver_, params_, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
        n_sub, CUDA_C_64F, d_hs_, n_sub, CUDA_R_64F, d_eig_, CUDA_C_64F,
        d_eigen_work_, eigen_bytes_, nullptr, 0, d_info_, 1));
    check_roots<<<n_blocks(nb), kBlock, 0, stream_>>>(state, d_eig_, nb,
                                                      d_info_);
#else
    throw std::runtime_error("PW projection requires CUDA 12.4");
#endif
    ATV_CUDA_CHECK(cudaGetLastError());

    // ritz = V·X ; H·ritz = (HV)·X (H is linear, so no re-apply needed)
    check_cublas(
        cublasZgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, ng, nb, n_sub, &c_one,
                    reinterpret_cast<const cuDoubleComplex*>(d_sub_), ng,
                    reinterpret_cast<const cuDoubleComplex*>(d_hs_), n_sub,
                    &c_zero, reinterpret_cast<cuDoubleComplex*>(d_trial_), ng),
        "Zgemm ritz");
    check_cublas(
        cublasZgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, ng, nb, n_sub, &c_one,
                    reinterpret_cast<const cuDoubleComplex*>(d_hsub_), ng,
                    reinterpret_cast<const cuDoubleComplex*>(d_hs_), n_sub,
                    &c_zero, reinterpret_cast<cuDoubleComplex*>(d_hritz_), ng),
        "Zgemm Hritz");
}

void DeviceBandSolver::enqueue_sweep(cudaGraph_t graph) {
    const int ng = ng_, nb = n_bands_;
    const int capacity = panel_capacity(ng, n_sub0_, nb);
    auto* state = reinterpret_cast<DavidsonState*>(d_state_);
#if CUDART_VERSION >= 12040
    if (graph && capacity > nb) {
        // Exactly one IF runs. Keep the projection, diagonalization and
        // both rotations together so the leading dimension never crosses
        // a branch boundary. The residual always consumes nb Ritz vectors.
        int lower = 0;
        projection_widths(nb, capacity, [&](int width) {
            cudaGraphConditionalHandle handle;
            ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
                &handle, graph, 0, cudaGraphCondAssignDefault));
            select_projection<<<1, 1, 0, stream_>>>(state, lower, width,
                                                    handle);
            cudaStreamCaptureStatus status;
            const cudaGraphNode_t* tails = nullptr;
            size_t count = 0;
            ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(
                stream_, &status, nullptr, nullptr, &tails, nullptr, &count));
            cudaGraphNodeParams branch{};
            branch.type = cudaGraphNodeTypeConditional;
            branch.conditional.type = cudaGraphCondTypeIf;
            branch.conditional.size = 1;
            branch.conditional.handle = handle;
            cudaGraphNode_t node;
            ATV_CUDA_CHECK(
                cudaGraphAddNode(&node, graph, tails, nullptr, count, &branch));
            end_capture();
            begin_capture(branch.conditional.phGraph_out[0]);
            project_ritz(width);
            end_capture();
            begin_capture(graph, node);
            lower = width;
        });
    } else
#endif
        project_ritz(capacity);

    commit_ritz<<<n_blocks(ng * nb), kBlock, 0, stream_>>>(
        state, ng, nb, d_trial_, d_eig_, d_ritz_, d_spectrum_);
    ATV_CUDA_CHECK(cudaGetLastError());
    double* norms = d_nrm_ + 1 + nb;
    residual_norms(d_hritz_, d_ritz_, d_eig_, d_tg_, ng, nb, d_work_, norms,
                   stream_);
    count_expansion<<<n_blocks(nb), kBlock, 0, stream_>>>(state, nb, norms);
    restart_panel<<<n_blocks(capacity * ng), kBlock, 0, stream_>>>(
        state, ng, nb, capacity, d_ritz_, d_hritz_, d_sub_, d_hsub_);
    prepare_expansion<<<1, 1, 0, stream_>>>(state, ng, nb, capacity);
    k_normalize<<<dim3(n_blocks(ng), nb), kBlock, 0, stream_>>>(d_work_,
                                                                norms + nb, ng);
    orthogonalize_panel(d_work_, capacity, norms);
    ATV_CUDA_CHECK(cub::DeviceScan::InclusiveSum(
        d_scan_, scan_bytes_, d_ranks_ + 1, d_ranks_ + 1, nb, stream_));
    append_directions<<<dim3(n_blocks(ng), nb), kBlock, 0, stream_>>>(
        state, ng, capacity, d_ranks_, d_work_, d_destinations_, d_sub_);
    apply_h(d_work_, d_hdelta_, nb);
    append_images<<<dim3(n_blocks(ng), nb), kBlock, 0, stream_>>>(
        ng, d_destinations_, d_hdelta_, d_hsub_);
    if (d_seed_backup_ && n_sub0_ + nb < capacity)
        restore_seeds<<<n_blocks(ng * (n_sub0_ + nb)), kBlock, 0, stream_>>>(
            state, ng * (n_sub0_ + nb), d_seed_backup_, d_sub_, d_hsub_);
    finish_round<<<1, 1, 0, stream_>>>(state, nb, capacity, d_ranks_);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void DeviceBandSolver::apply_h_host(const std::complex<AccReal>* psi,
                                    std::complex<AccReal>* hpsi, int columns) {
    require_bound(rho_accum_, veff_r_);
    if (columns < 1 || columns > n_bands_)
        throw std::invalid_argument("apply_h_host: invalid band count");
    ensure_subspace_capacity(ng_, columns);
    const auto bytes = std::size_t(ng_) * columns * sizeof(cufftDoubleComplex);
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(d_sub_, psi, bytes, cudaMemcpyHostToDevice, stream_));
    apply_h(d_sub_, d_hsub_, columns);
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(hpsi, d_hsub_, bytes, cudaMemcpyDeviceToHost, stream_));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void DeviceBandSolver::accumulate_density(AccReal weight, AccReal omega,
                                          int n_occ, double occ) {
    require_bound(rho_accum_, veff_r_);
    // require_bound covers the borrowed grids only. This method also reads
    // d_ritz_ / d_idx_, which stay null until bind_kpoint() + solve() have
    // run — dereferencing them would be a silent out-of-bounds read rather
    // than a named error.
    if (!d_ritz_ || !d_idx_ || ng_ <= 0)
        throw std::runtime_error(
            "cuda::pw::internal::DeviceBandSolver::accumulate_density: "
            "bind_kpoint() and solve() must run first (no Ritz vectors "
            "bound)");
    if (n_occ < 0 || n_occ > n_bands_)
        throw std::invalid_argument(
            "cuda::pw::internal::DeviceBandSolver::accumulate_density: "
            "n_occ must be in [0, n_bands]");
    if (n_occ == 0)
        return;
    double scale =
        static_cast<double>(weight) * occ / static_cast<double>(omega);
    for (int b = 0; b < n_occ; ++b) {
        ATV_CUDA_CHECK(cudaMemsetAsync(
            d_grid_, 0, nr_ * sizeof(cufftDoubleComplex), stream_));
        k_scatter<<<n_blocks(ng_), kBlock, 0, stream_>>>(
            d_ritz_ + static_cast<size_t>(b) * ng_, d_idx_, ng_, d_grid_, nr_);
        check_cufft(cufftExecZ2Z(fft_plan_, d_grid_, d_grid_, CUFFT_INVERSE),
                    "Z2Z inverse (density)");
        k_accum_density<<<n_blocks(nr_), kBlock, 0, stream_>>>(d_grid_, scale,
                                                               nr_, rho_accum_);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
}

void DeviceBandSolver::accumulate_density(AccReal weight, AccReal omega,
                                          const AccReal* occ, int n_use) {
    accumulate_fractional_density_(weight, omega, occ, n_use, false, d_ritz_);
}
void DeviceBandSolver::accumulate_final_density(
    AccReal weight, AccReal omega, std::span<const AccReal> occupations,
    const cufftDoubleComplex* coefficients) {
    if (occupations.size() > static_cast<std::size_t>(n_bands_))
        throw std::invalid_argument("final-density occupation shape");
    accumulate_fractional_density_(weight, omega, occupations.data(),
                                   static_cast<int>(occupations.size()), true,
                                   coefficients ? coefficients : d_ritz_);
}
void DeviceBandSolver::accumulate_fractional_density_(
    AccReal weight, AccReal omega, const AccReal* occ, int n_use, bool exact,
    const cufftDoubleComplex* coefficients) {
    require_bound(rho_accum_, veff_r_);
    if (!coefficients || !d_idx_ || ng_ <= 0)
        throw std::runtime_error(
            "cuda::pw::internal::DeviceBandSolver::accumulate_density: "
            "bind_kpoint()/solve() or load_ritz() must run first");
    if (!occ && (!exact || n_use != 0))
        throw std::invalid_argument(
            "cuda::pw::internal::DeviceBandSolver::accumulate_density: "
            "occ pointer is null");
    if (n_use < 0 || n_use > n_bands_)
        throw std::invalid_argument(
            "cuda::pw::internal::DeviceBandSolver::accumulate_density: "
            "n_use must be in [0, n_bands]");
    if (n_use == 0)
        return;
    if (exact) {
        if (!std::isfinite(weight) || !std::isfinite(omega) || omega <= 0)
            throw std::invalid_argument("final-density weight/volume");
        for (int b = 0; b < n_use; ++b)
            if (!std::isfinite(occ[b]))
                throw std::invalid_argument(
                    "nonfinite final-density occupation");
    }
    const double inv_omega = 1.0 / static_cast<double>(omega);
    const double w = static_cast<double>(weight);
    for (int b = 0; b < n_use; ++b) {
        const double f = static_cast<double>(occ[b]);
        if (exact ? f == 0. : std::abs(f) < 1e-14)
            continue;
        const double scale = w * f * inv_omega;
        ATV_CUDA_CHECK(cudaMemsetAsync(
            d_grid_, 0, nr_ * sizeof(cufftDoubleComplex), stream_));
        k_scatter<<<n_blocks(ng_), kBlock, 0, stream_>>>(
            coefficients + static_cast<size_t>(b) * ng_, d_idx_, ng_, d_grid_,
            nr_);
        check_cufft(cufftExecZ2Z(fft_plan_, d_grid_, d_grid_, CUFFT_INVERSE),
                    "Z2Z inverse (density, fractional occ)");
        k_accum_density<<<n_blocks(nr_), kBlock, 0, stream_>>>(d_grid_, scale,
                                                               nr_, rho_accum_);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
}

void DeviceBandSolver::ensure_ritz_cache(int spins) {
    if (spins != 1 && spins != 2)
        throw std::invalid_argument(
            "DeviceBandSolver::ensure_ritz_cache: one or two spin channels");
    if (d_ritz_cache_ && ritz_spins_ >= spins)
        return;
    if (n_kpts_ <= 0 || n_bands_ <= 0 || k_ng_.empty())
        throw std::runtime_error(
            "DeviceBandSolver::ensure_ritz_cache: build_kpoints() must run "
            "first");
    const std::size_t total = (k_goff_.back() + k_ng_.back()) * n_bands_;
    if (total == 0)
        throw std::runtime_error(
            "DeviceBandSolver::ensure_ritz_cache: empty Ritz pack");
    // Setup-time growth only: a cache is sized once before the SCF loop.
    device_free(d_ritz_cache_);
    d_ritz_cache_ = device_alloc<cufftDoubleComplex>(total * spins);
    ritz_stride_ = total;
    ritz_spins_ = spins;
}

void DeviceBandSolver::stash_ritz(int spin) {
    if (bound_k_ < 0 || !d_ritz_ || ng_ <= 0)
        throw std::runtime_error(
            "DeviceBandSolver::stash_ritz: bind_kpoint() and solve() must "
            "run first");
    if (!d_ritz_cache_)
        ensure_ritz_cache(spin + 1);
    const std::size_t n =
        static_cast<std::size_t>(ng_) * static_cast<std::size_t>(n_bands_);
    ATV_CUDA_CHECK(cudaMemcpyAsync(
        const_cast<cufftDoubleComplex*>(cached_ritz(bound_k_, spin)), d_ritz_,
        n * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToDevice, stream_));
}

void DeviceBandSolver::load_ritz(int ik, int spin) {
    if (ik < 0 || ik >= n_kpts_)
        throw std::invalid_argument(
            "DeviceBandSolver::load_ritz: ik out of range");
    const auto* cached = cached_ritz(ik, spin);
    bind_kpoint(ik);
    // build_kpoints() allocates d_ritz_ via ensure_subspace_capacity; tests that
    // only stash/load still need a live buffer.
    ensure_subspace_capacity(ng_, std::max(n_bands_ + 2, 2));
    const std::size_t n =
        static_cast<std::size_t>(ng_) * static_cast<std::size_t>(n_bands_);
    ATV_CUDA_CHECK(cudaMemcpyAsync(d_ritz_, cached,
                                   n * sizeof(cufftDoubleComplex),
                                   cudaMemcpyDeviceToDevice, stream_));
}

void DeviceBandSolver::accumulate_nl_forces(double weight, int n_atoms,
                                            double* d_forces, int n_occ,
                                            double occ) {
    const int nb = (n_occ < 0) ? n_bands_ : std::min(n_occ, n_bands_);
    if (nb <= 0)
        return;
    std::vector<double> occ_v(static_cast<std::size_t>(nb), occ);
    accumulate_nl_forces(weight, n_atoms, d_forces, occ_v.data(), nb);
}

void DeviceBandSolver::accumulate_nl_forces(double weight, int n_atoms,
                                            double* d_forces, const double* occ,
                                            int n_use) {
    if (n_proj_ <= 0 || !d_beta_ || !d_betad_ || !d_cia_all_)
        return; // pure-local potential (e.g. GTH-PBE-q1 H): F_nl = 0
    if (!d_ritz_ || bound_k_ < 0 || ng_ <= 0)
        throw std::runtime_error(
            "cuda::pw::internal::DeviceBandSolver::accumulate_nl_forces: "
            "bind_kpoint() and solve() must run first");
    if (n_atoms <= 0 || !d_forces || !occ)
        throw std::runtime_error(
            "cuda::pw::internal::DeviceBandSolver::accumulate_nl_forces: "
            "n_atoms must be > 0 and d_forces/occ non-null");

    // Ensure d_work_ is live (solve always allocates it via
    // ensure_subspace_capacity; force a capacity if a unit test skips solve).
    ensure_subspace_capacity(ng_, std::max(n_bands_ + 2, 2));

    const std::size_t go = k_goff_[bound_k_];
    const std::size_t co = k_coff_[bound_k_];
    const double* qx = d_qx_all_ + go;
    const double* qy = d_qy_all_ + go;
    const double* qz = d_qz_all_ + go;
    const int* cia = d_cia_all_ + co;

    cufftDoubleComplex* d_c = device_alloc<cufftDoubleComplex>(n_proj_);
    cufftDoubleComplex* d_sx = device_alloc<cufftDoubleComplex>(n_proj_);
    cufftDoubleComplex* d_sy = device_alloc<cufftDoubleComplex>(n_proj_);
    cufftDoubleComplex* d_sz = device_alloc<cufftDoubleComplex>(n_proj_);

    const cuDoubleComplex one{1.0, 0.0}, zero{0.0, 0.0};
    const int nb = std::min(std::max(n_use, 0), n_bands_);

    for (int b = 0; b < nb; ++b) {
        const double f_b = occ[static_cast<std::size_t>(b)];
        if (std::abs(f_b) < 1e-14)
            continue;
        // pref = weight * f_b: restricted smear f∈[0,2]; fixed f=2; spin f=1.
        const double pref = weight * f_b;
        const cufftDoubleComplex* psi = d_ritz_ + static_cast<size_t>(b) * ng_;

        // c = βᴴ ψ
        check_cublas(
            cublasZgemv(blas_, CUBLAS_OP_C, ng_, n_proj_, &one,
                        reinterpret_cast<const cuDoubleComplex*>(d_beta_), ng_,
                        reinterpret_cast<const cuDoubleComplex*>(psi), 1, &zero,
                        reinterpret_cast<cuDoubleComplex*>(d_c), 1),
            "Zgemv beta^H psi (nl force c)");

        // s_α = βᴴ (q_α ⊙ ψ)
        auto proj_q = [&](const double* q, cufftDoubleComplex* s) {
            k_mul_real_scale<<<n_blocks(ng_), kBlock, 0, stream_>>>(psi, q, ng_,
                                                                    d_work_);
            ATV_CUDA_CHECK(cudaGetLastError());
            check_cublas(
                cublasZgemv(blas_, CUBLAS_OP_C, ng_, n_proj_, &one,
                            reinterpret_cast<const cuDoubleComplex*>(d_beta_),
                            ng_,
                            reinterpret_cast<const cuDoubleComplex*>(d_work_),
                            1, &zero, reinterpret_cast<cuDoubleComplex*>(s), 1),
                "Zgemv beta^H (q*psi) (nl force s)");
        };
        proj_q(qx, d_sx);
        proj_q(qy, d_sy);
        proj_q(qz, d_sz);

        k_nl_force_from_proj<<<n_blocks(n_proj_), kBlock, 0, stream_>>>(
            d_c, d_sx, d_sy, d_sz, d_betad_, cia, pref, n_proj_, d_forces);
        ATV_CUDA_CHECK(cudaGetLastError());
        (void)n_atoms; // bounds already enforced by column atom indices
    }

    device_free(d_c);
    device_free(d_sx);
    device_free(d_sy);
    device_free(d_sz);
}

} // namespace internal
} // namespace pw
} // namespace cuda
} // namespace ATV

namespace ATV::cuda::pw::internal {
namespace {
__global__ void reset_status(const DavidsonState* panel, FinalBandStatus* out) {
    *out = {!panel->failure, 0., 0.};
}
__global__ void certify_bands(const double* norms, int bands, double tolerance,
                              FinalBandStatus* out) {
    int b = blockIdx.x * kBlock + threadIdx.x;
    if (b >= bands)
        return;
    double residual = norms[b], norm = norms[bands + b],
           error = fabs(norm * norm - 1.);
    if (!isfinite(residual) || !isfinite(norm) || residual > tolerance
        || error > 1e-8)
        atomicAnd(&out->complete, 0);
    atomic_max_nonneg(&out->max_residual_ha, residual);
    atomic_max_nonneg(&out->max_normalization_error, error);
}
} // namespace

void DeviceBandSolver::enqueue_final_bands(FinalBandDestination out,
                                           double* spectrum,
                                           FinalBandStatus* status,
                                           double tolerance,
                                           const cufftDoubleComplex* trial) {
    if (bound_k_ < 0 || out.expected_k != bound_k_ || out.ng != ng_
        || out.bands != n_bands_ || !out.coefficients || !out.residual_work
        || !out.device_norms || !spectrum || !status || !(tolerance > 0)
        || !std::isfinite(tolerance))
        throw std::invalid_argument("invalid device final-band destination");
    // Certify at `tolerance`; stop the solve with the shared CPU/CUDA margin
    // so the independent Hψ − εψ recheck is not decided by roundoff.
    enqueue_solve(cpu::pw::internal::kFinalSolveSweeps,
                  cpu::pw::internal::final_band_solve_target(tolerance), trial);
    enqueue_norms(out);
    reset_status<<<1, 1, 0, stream_>>>(
        reinterpret_cast<DavidsonState*>(d_state_), status);
    certify_bands<<<n_blocks(n_bands_), kBlock, 0, stream_>>>(
        out.device_norms, n_bands_, tolerance, status);
    ATV_CUDA_CHECK(cudaMemcpyAsync(spectrum, d_spectrum_,
                                   n_bands_ * sizeof(double),
                                   cudaMemcpyDeviceToDevice, stream_));
    ATV_CUDA_CHECK(cudaMemcpyAsync(out.coefficients, d_ritz_,
                                   static_cast<size_t>(ng_) * n_bands_
                                       * sizeof(cufftDoubleComplex),
                                   cudaMemcpyDeviceToDevice, stream_));
}

FinalBandStatus
DeviceBandSolver::solve_final_bands(xt::xarray<AccReal>& eigenvalues,
                                    FinalBandDestination out, double tolerance,
                                    int max_iter) {
    if (max_iter < 1 || out.expected_k != bound_k_ || out.ng != ng_
        || out.bands != n_bands_ || !out.coefficients || !out.residual_work
        || !out.device_norms
        || out.host_norms.size() != static_cast<std::size_t>(2 * n_bands_))
        throw std::invalid_argument(
            "final-band fresh solve binding/dimensions/budget");
    // Certify at `tolerance`; stop the solve with the shared CPU/CUDA margin
    // so the independent Hψ − εψ recheck is not decided by roundoff.
    solve(eigenvalues, max_iter,
          cpu::pw::internal::final_band_solve_target(tolerance), false, 0);
    return copy_final_bands(out, {eigenvalues.data(), eigenvalues.size()},
                            tolerance);
}
FinalBandStatus
DeviceBandSolver::copy_final_bands(FinalBandDestination out,
                                   std::span<const AccReal> eigenvalues,
                                   double tolerance) {
    if (!d_ritz_ || bound_k_ < 0 || out.expected_k != bound_k_ || out.ng != ng_
        || out.bands != n_bands_
        || eigenvalues.size() != static_cast<std::size_t>(n_bands_)
        || out.host_norms.size() != static_cast<std::size_t>(2 * n_bands_)
        || !out.coefficients || !out.residual_work || !out.device_norms)
        throw std::invalid_argument(
            "final-band destination or bound state mismatch");
    enqueue_norms(out);
    return retrieve_norms(out, tolerance);
}

void DeviceBandSolver::enqueue_norms(FinalBandDestination out) {
    apply_h(d_ritz_, out.residual_work, n_bands_);
    residual_norms(out.residual_work, d_ritz_, d_spectrum_, nullptr, ng_,
                   n_bands_, nullptr, out.device_norms, stream_);
}

FinalBandStatus DeviceBandSolver::retrieve_norms(FinalBandDestination out,
                                                 double tolerance) {
    ATV_CUDA_CHECK(cudaMemcpyAsync(out.host_norms.data(), out.device_norms,
                                   2 * n_bands_ * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream_));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    FinalBandStatus status;
    status.complete = true;
    for (int b = 0; b < n_bands_; ++b) {
        const double r = out.host_norms[b], n = out.host_norms[n_bands_ + b];
        status.max_residual_ha = std::max(status.max_residual_ha, r);
        status.max_normalization_error =
            std::max(status.max_normalization_error, std::abs(n * n - 1));
        status.complete = status.complete && std::isfinite(r)
                          && std::isfinite(n) && r <= tolerance
                          && std::abs(n * n - 1) <= 1e-8;
    }
    if (status.complete)
        ATV_CUDA_CHECK(cudaMemcpyAsync(out.coefficients, d_ritz_,
                                       static_cast<std::size_t>(ng_) * n_bands_
                                           * sizeof(cufftDoubleComplex),
                                       cudaMemcpyDeviceToDevice, stream_));
    return status;
}
} // namespace ATV::cuda::pw::internal
