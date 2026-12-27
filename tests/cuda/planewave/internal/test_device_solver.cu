/// @file tests/cuda/planewave/internal/test_device_solver.cu
/// @brief Unit tests of `cuda::pw::internal::DeviceBandSolver`
///        (cuda/planewave/internal/device_solver.cuh): the constructor's
///        stream contract, `accumulate_final_density` against the legacy
///        `accumulate_density`, and `apply_h_host` against the CPU full
///        Hamiltonian under a rescaled NC projector gauge. No SCF.
#include "../../../cpu/planewave/nc_gauge_fixture.h"
#include "atomiverse/cpu/planewave/internal/davidson.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/planewave/internal/device_solver.cuh"
#include "atomiverse/electronic/smearing.h"
#include <algorithm>
#include <array>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace ATV;
namespace host = cpu::pw::internal;
namespace dev = cuda::pw::internal;

struct Resources {
    cudaStream_t stream = nullptr;
    std::vector<void*> p;
    Resources() {
        ATV_CUDA_CHECK(
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    ~Resources() {
        cudaStreamSynchronize(stream);
        for (auto* q : p)
            cudaFree(q);
        cudaStreamDestroy(stream);
    }
    template <class T>
    T* allocate(std::size_t n) {
        T* q = nullptr;
        ATV_CUDA_CHECK(cudaMalloc(&q, n * sizeof(T)));
        p.push_back(q);
        return q;
    }
};
void require(bool ok, const char* s) {
    if (!ok)
        throw std::runtime_error(s);
}

TEST(DeviceBandSolver, FillFermiWeightsUnequalFixedPrefixesOnce) {
    Resources gpu;
    auto* state = gpu.allocate<dev::FermiState>(1);
    auto* spectrum = gpu.allocate<double>(8);
    auto* weights = gpu.allocate<double>(2);
    auto* occupations = gpu.allocate<double>(8);
    const double levels[] = {1, 2, 3, 4, 5, 6, 7, 8}, wk[] = {.25, .75};
    ATV_CUDA_CHECK(cudaMemsetAsync(state, 0, sizeof(*state), gpu.stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(spectrum, levels, sizeof(levels),
                                   cudaMemcpyHostToDevice, gpu.stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(weights, wk, sizeof(wk),
                                   cudaMemcpyHostToDevice, gpu.stream));
    for (int electrons : {3, 2}) {
        dev::DeviceBandSolver::fill_fermi(
            spectrum, occupations, state, 2, 2, electrons, 0, gpu.stream,
            electronic::Smearing::none, 2, weights, 2);
        dev::FermiState result{};
        double values[8];
        ATV_CUDA_CHECK(cudaMemcpyAsync(&result, state, sizeof(result),
                                       cudaMemcpyDeviceToHost, gpu.stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(values, occupations, sizeof(values),
                                       cudaMemcpyDeviceToHost, gpu.stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(gpu.stream));
        EXPECT_EQ(result.failure, 0);
        EXPECT_EQ(result.charge, electrons);
        EXPECT_EQ(result.magnetization, 4 - electrons);
        // Eigenvalues are spin-major. The majority contributes
        // .25 * (1 + 2) + .75 * (3 + 4), the minority .25 * 5 + .75 * 7.
        EXPECT_EQ(result.band, electrons == 3 ? 12.5 : 6.);
        EXPECT_EQ(result.mu, 0);
        EXPECT_EQ(result.entropy_energy, 0);
        for (int i = 0; i < 8; ++i)
            EXPECT_EQ(values[i], i % 4 < electrons ? wk[i / 4] : 0.);
    }
}

TEST(DeviceBandSolver, FillFermiRejectsInvalidFixedPopulations) {
    for (int alpha : {0, 3, 4})
        EXPECT_THROW(dev::DeviceBandSolver::fill_fermi(
                         nullptr, nullptr, nullptr, 2, 2, 3, 0, nullptr,
                         electronic::Smearing::none, 1, nullptr, alpha),
                     std::invalid_argument);
}

TEST(DeviceBandSolver, FillFermiSharesChemicalPotentialAcrossSpinChannels) {
    Resources resources;
    auto* spectrum = resources.allocate<double>(4);
    auto* occupations = resources.allocate<double>(4);
    auto* state = resources.allocate<dev::FermiState>(1);
    const double levels[] = {-1000., -std::log(3.), std::log(3.), 1000.};
    ATV_CUDA_CHECK(cudaMemcpyAsync(spectrum, levels, sizeof(levels),
                                   cudaMemcpyHostToDevice, resources.stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(state, 0, sizeof(*state), resources.stream));
    dev::DeviceBandSolver::fill_fermi(spectrum, occupations, state, 2, 2, 2, 1.,
                                      resources.stream);
    dev::FermiState result{};
    double values[4];
    ATV_CUDA_CHECK(cudaMemcpyAsync(&result, state, sizeof(result),
                                   cudaMemcpyDeviceToHost, resources.stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(values, occupations, sizeof(values),
                                   cudaMemcpyDeviceToHost, resources.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(resources.stream));
    EXPECT_EQ(result.failure, 0);
    EXPECT_NEAR(result.mu, 0., 1e-13);
    EXPECT_NEAR(result.charge, 2., 1e-13);
    EXPECT_NEAR(result.magnetization, 1.5, 1e-13);
    EXPECT_NEAR(values[1], .75, 1e-13);
    EXPECT_NEAR(values[2], .25, 1e-13);
    EXPECT_NEAR(result.band, -1000. - .5 * std::log(3.), 1e-12);
    EXPECT_NEAR(result.entropy_energy, 1.5 * std::log(.75) + .5 * std::log(.25),
                1e-13);
}

TEST(DeviceBandSolver, FillFermiPreservesSignedWeightedMp1Panels) {
    Resources resources;
    const std::vector<double> levels = {-1.3, .25, -1.5, .6,
                                        -.4,  1.6, -.7,  1.4};
    const std::vector<double> weights = {.25, .25, .75, .75,
                                         .25, .25, .75, .75};
    const double k[] = {.25, .75};
    auto* spectrum = resources.allocate<double>(8);
    auto* occupations = resources.allocate<double>(8);
    auto* wk = resources.allocate<double>(2);
    auto* state = resources.allocate<dev::FermiState>(1);
    ATV_CUDA_CHECK(cudaMemcpyAsync(spectrum, levels.data(), 8 * sizeof(double),
                                   cudaMemcpyHostToDevice, resources.stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(wk, k, sizeof(k), cudaMemcpyHostToDevice,
                                   resources.stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(state, 0, sizeof(*state), resources.stream));
    dev::DeviceBandSolver::fill_fermi(
        spectrum, occupations, state, 2, 2, 2, 1., resources.stream,
        electronic::Smearing::methfessel_paxton, 2, wk);
    dev::FermiState result{};
    double values[8];
    ATV_CUDA_CHECK(cudaMemcpyAsync(&result, state, sizeof(result),
                                   cudaMemcpyDeviceToHost, resources.stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(values, occupations, sizeof(values),
                                   cudaMemcpyDeviceToHost, resources.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(resources.stream));
    constexpr auto mp = electronic::Smearing::methfessel_paxton;
    const double mu =
        electronic::find_fermi_level(levels, weights, 2, 1., mp, 1, 1.);
    EXPECT_EQ(result.failure, 0);
    EXPECT_NEAR(result.mu, mu, 1e-11);
    EXPECT_NEAR(result.charge, 2., 1e-10);
    EXPECT_GT(values[0], k[0]);
    EXPECT_LT(values[7], 0.);
    double entropy = 0, band = 0, up = 0, down = 0;
    for (int i = 0; i < 8; ++i) {
        const int j = (i / 2 % 2) * 4 + (i / 4) * 2 + i % 2;
        const double occupation =
            weights[i] * electronic::smear_f_spinor(levels[i], mu, 1., mp);
        EXPECT_NEAR(values[j], occupation, 1e-11);
        band += occupation * levels[i];
        (i < 4 ? up : down) += occupation;
        entropy += weights[i]
                   * electronic::smear_entropy_spinor(levels[i], mu, 1., mp);
    }
    EXPECT_NEAR(result.band, band, 1e-11);
    EXPECT_NEAR(result.magnetization, up - down, 1e-11);
    EXPECT_NEAR(result.entropy_energy, -entropy, 1e-11);
}

TEST(DeviceBandSolver, FillFermiReducesRaggedLevelTilesAgainstCpu) {
    Resources gpu;
    constexpr int bands = 131, points = 3, count = 2 * points * bands;
    constexpr double width = .07;
    const double k[] = {.125, .25, .625};
    std::vector<double> levels(count), weights(count), values(count);
    for (int i = 0; i < count; ++i) {
        levels[i] = .025 * (i % bands - 63) + .003 * (i / bands);
        weights[i] = k[i / bands % points];
    }
    auto* spectrum = gpu.allocate<double>(count);
    auto* wk = gpu.allocate<double>(points);
    auto* occupations = gpu.allocate<double>(count);
    auto* state = gpu.allocate<dev::FermiState>(1);
    ATV_CUDA_CHECK(cudaMemcpyAsync(spectrum, levels.data(),
                                   count * sizeof(double),
                                   cudaMemcpyHostToDevice, gpu.stream));
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(wk, k, sizeof(k), cudaMemcpyHostToDevice, gpu.stream));
    for (auto kind :
         {electronic::Smearing::fermi_dirac, electronic::Smearing::gaussian}) {
        const double mu = electronic::find_fermi_level(levels, weights, 127,
                                                       width, kind, 1, 1.);
        ATV_CUDA_CHECK(cudaMemsetAsync(state, 0, sizeof(*state), gpu.stream));
        dev::DeviceBandSolver::fill_fermi(spectrum, occupations, state, bands,
                                          2, 127, width, gpu.stream, kind,
                                          points, wk);
        dev::FermiState result{};
        ATV_CUDA_CHECK(cudaMemcpyAsync(&result, state, sizeof(result),
                                       cudaMemcpyDeviceToHost, gpu.stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(values.data(), occupations,
                                       count * sizeof(double),
                                       cudaMemcpyDeviceToHost, gpu.stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(gpu.stream));
        EXPECT_EQ(result.failure, 0);
        EXPECT_NEAR(result.charge, 127., 1e-10);
        EXPECT_NEAR(result.mu, mu, 1e-11);
        double entropy = 0;
        for (int i = 0; i < count; ++i) {
            entropy +=
                weights[i]
                * electronic::smear_entropy_spinor(levels[i], mu, width, kind);
            int spin = i / (bands * points), point = i / bands % points;
            EXPECT_NEAR(
                values[(point * 2 + spin) * bands + i % bands],
                weights[i]
                    * electronic::smear_f_spinor(levels[i], mu, width, kind),
                1e-11);
        }
        EXPECT_NEAR(result.entropy_energy, -width * entropy, 1e-11);
    }
}

TEST(DeviceBandSolver, FillFermiRefinesRestrictedElectronCount) {
    Resources gpu;
    const double data[] = {-.11, -.04, .05};
    auto* levels = gpu.allocate<double>(3);
    auto* state = gpu.allocate<dev::FermiState>(1);
    ATV_CUDA_CHECK(cudaMemsetAsync(state, 0, sizeof(*state), gpu.stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(levels, data, sizeof(data),
                                   cudaMemcpyHostToDevice, gpu.stream));
    dev::DeviceBandSolver::fill_fermi(levels, gpu.allocate<double>(3), state, 3,
                                      1, 3, .05, gpu.stream);
    dev::FermiState result{};
    ATV_CUDA_CHECK(cudaMemcpyAsync(&result, state, sizeof(result),
                                   cudaMemcpyDeviceToHost, gpu.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(gpu.stream));
    EXPECT_EQ(result.failure, 0);
    EXPECT_NEAR(result.charge, 3., 1e-14);
}

TEST(DeviceBandSolver, FillFermiStopsOnAnInsulatingPlateau) {
    Resources gpu;
    const double levels[] = {-2., 1.};
    auto* spectrum = gpu.allocate<double>(2);
    auto* occupations = gpu.allocate<double>(2);
    auto* state = gpu.allocate<dev::FermiState>(1);
    ATV_CUDA_CHECK(cudaMemcpyAsync(spectrum, levels, sizeof(levels),
                                   cudaMemcpyHostToDevice, gpu.stream));
    for (auto kind : {electronic::Smearing::fermi_dirac,
                      electronic::Smearing::methfessel_paxton}) {
        ATV_CUDA_CHECK(cudaMemsetAsync(state, 0, sizeof(*state), gpu.stream));
        dev::DeviceBandSolver::fill_fermi(spectrum, occupations, state, 2, 1, 2,
                                          .01, gpu.stream, kind);
        dev::FermiState result{};
        ATV_CUDA_CHECK(cudaMemcpyAsync(&result, state, sizeof(result),
                                       cudaMemcpyDeviceToHost, gpu.stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(gpu.stream));
        EXPECT_EQ(result.failure, 0);
        EXPECT_DOUBLE_EQ(result.mu, -.5);
        EXPECT_DOUBLE_EQ(result.charge, 2.);
        EXPECT_DOUBLE_EQ(result.entropy_energy, 0.);
    }
}

TEST(DeviceBandSolver, FillFermiRetriesSignedBracketForOverflowingCurvature) {
    // Scaling both the spectrum and sigma leaves the occupations invariant.
    // At this scale the squared count derivative exceeds DBL_MAX, so the
    // Gaussian seed must be corrected by signed bisection.
    constexpr double width = 1e-155;
    const double levels[] = {0., width};
    Resources gpu;
    auto* spectrum = gpu.allocate<double>(2);
    auto* state = gpu.allocate<dev::FermiState>(1);
    ATV_CUDA_CHECK(cudaMemcpyAsync(spectrum, levels, sizeof(levels),
                                   cudaMemcpyHostToDevice, gpu.stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(state, 0, sizeof(*state), gpu.stream));
    dev::DeviceBandSolver::fill_fermi(spectrum, gpu.allocate<double>(2), state,
                                      2, 1, 1, width, gpu.stream,
                                      electronic::Smearing::methfessel_paxton);
    dev::FermiState result{};
    ATV_CUDA_CHECK(cudaMemcpyAsync(&result, state, sizeof(result),
                                   cudaMemcpyDeviceToHost, gpu.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(gpu.stream));
    const auto reference = electronic::find_fermi_level(
        {0., 1.}, {1., 1.}, 1., 1., electronic::Smearing::methfessel_paxton);
    EXPECT_EQ(result.failure, 0);
    EXPECT_NEAR(result.charge, 1., 1e-10);
    EXPECT_NEAR(result.mu / width, reference, 2e-10);
}

TEST(DeviceBandSolver, FillFermiSpansBlocksAndClearsEntropyForEmptyBeta) {
    constexpr int bands = 513;
    Resources r;
    auto* levels = r.allocate<double>(2 * bands);
    auto* occupations = r.allocate<double>(2 * bands);
    auto* state = r.allocate<dev::FermiState>(1);
    ATV_CUDA_CHECK(cudaMemsetAsync(state, 0, sizeof(*state), r.stream));
    std::array<double, 2 * bands> data;
    data.fill(-2);
    ATV_CUDA_CHECK(cudaMemcpyAsync(levels, data.data(), sizeof(data),
                                   cudaMemcpyHostToDevice, r.stream));
    for (int alpha : {-1, bands}) {
        dev::DeviceBandSolver::fill_fermi(
            levels, occupations, state, bands, 2, bands, 1., r.stream,
            alpha < 0 ? electronic::Smearing::fermi_dirac
                      : electronic::Smearing::none,
            1, nullptr, alpha);
        dev::FermiState result{};
        ATV_CUDA_CHECK(cudaMemcpyAsync(&result, state, sizeof(result),
                                       cudaMemcpyDeviceToHost, r.stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(data.data(), occupations, sizeof(data),
                                       cudaMemcpyDeviceToHost, r.stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(r.stream));
        ASSERT_EQ(result.failure, 0);
        EXPECT_NEAR(result.charge, bands, 1e-10);
        EXPECT_NEAR(result.band, -2 * bands, 1e-10);
        EXPECT_NEAR(result.magnetization, alpha < 0 ? 0 : bands, 1e-10);
        if (alpha < 0)
            EXPECT_NEAR(result.entropy_energy, -2 * bands * std::log(2.),
                        1e-10);
        else
            EXPECT_EQ(result.entropy_energy, 0);
        for (int i = 0; i < 2 * bands; ++i)
            EXPECT_NEAR(data[i], alpha < 0 ? .5 : double(i < bands), 1e-13);
    }
}

TEST(DeviceBandSolver, FillFermiRejectsImpossiblePopulations) {
    for (int alpha : {-2, 0, 3})
        EXPECT_THROW(dev::DeviceBandSolver::fill_fermi(
                         nullptr, nullptr, nullptr, 2, 2, 3, 1., nullptr,
                         electronic::Smearing::none, 1, nullptr, alpha),
                     std::invalid_argument);
    EXPECT_THROW(dev::DeviceBandSolver::fill_fermi(nullptr, nullptr, nullptr, 2,
                                                   1, 2, 0., nullptr),
                 std::invalid_argument);
}

TEST(DeviceBandSolver, FillFermiLatchesNonfiniteSpectrum) {
    Resources resources;
    auto* level = resources.allocate<double>(1);
    auto* occupation = resources.allocate<double>(1);
    auto* state = resources.allocate<dev::FermiState>(1);
    ATV_CUDA_CHECK(cudaMemsetAsync(state, 0, sizeof(*state), resources.stream));
    ATV_CUDA_CHECK(
        cudaMemsetAsync(level, 255, sizeof(double), resources.stream));
    dev::DeviceBandSolver::fill_fermi(level, occupation, state, 1, 1, 1, .01,
                                      resources.stream);
    ATV_CUDA_CHECK(cudaMemsetAsync(level, 0, sizeof(double), resources.stream));
    dev::DeviceBandSolver::fill_fermi(level, occupation, state, 1, 1, 1, .01,
                                      resources.stream);
    dev::FermiState result{};
    ATV_CUDA_CHECK(cudaMemcpyAsync(&result, state, sizeof(result),
                                   cudaMemcpyDeviceToHost, resources.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(resources.stream));
    EXPECT_NE(result.failure, 0);
    EXPECT_NEAR(result.charge, 1., 1e-13);
}

constexpr int kN = 4, kNr = 64;
constexpr double kVolume = 120, kTiny = 5e-15;
// Band residual threshold [Ha] of the solve tests below: the eigenvalue error
// is second order in the residual (~1e-12), inside their 1e-10 checks.
constexpr double kBandTolerance = 1e-6;

/// Free-electron two-band solver on a 4³ grid (three G vectors, no
/// projectors), solved once, with its density and V_eff grids bound.
struct FinalDensityCase {
    std::vector<double> actual = std::vector<double>(kNr);
    std::vector<double> sentinel = std::vector<double>(kNr, .125);
    host::PWKMesh mesh;
    xt::xarray<AccReal> eigenvalues;
    Resources gpu;
    dev::DeviceBandSolver solver{kN, kN, kN, 2, gpu.stream};
    double* rho = nullptr;
    double* veff = nullptr;

    FinalDensityCase() {
        host::GVectorList g;
        g.nx = g.ny = g.nz = kN;
        g.h = {0, 1, 0};
        g.k = {0, 0, 1};
        g.l = {0, 0, 0};
        g.g = {{0, 0, 0}, {2 * M_PI / 4, 0, 0}, {0, 2 * M_PI / 5, 0}};
        for (const auto& q : g.g)
            g.ekin.push_back(.5 * q.norm_squared());
        mesh.gv_k = {g};
        mesh.kb_proj_k.resize(1);
        mesh.atom_wfc_k.resize(1);
        rho = gpu.allocate<double>(kNr);
        veff = gpu.allocate<double>(kNr);
        ATV_CUDA_CHECK(
            cudaMemsetAsync(rho, 0, kNr * sizeof(double), gpu.stream));
        ATV_CUDA_CHECK(
            cudaMemsetAsync(veff, 0, kNr * sizeof(double), gpu.stream));
        solver.bind_grids(rho, veff);
        solver.build_kpoints(mesh, {}, kVolume, {});
        solver.bind_kpoint(0);
        solver.solve(eigenvalues, 20, 1e-10, false, 0);
        require(eigenvalues.size() == 2, "free-electron two-band shape");
    }

    /// Density of occupations `f` through `accumulate_final_density`
    /// (`exact`) or the legacy `accumulate_density`, from a zeroed grid.
    std::vector<double> capture(bool exact, const std::array<double, 2>& f,
                                const cufftDoubleComplex* saved = nullptr) {
        ATV_CUDA_CHECK(
            cudaMemsetAsync(rho, 0, kNr * sizeof(double), gpu.stream));
        if (exact)
            solver.accumulate_final_density(1., kVolume, f, saved);
        else
            solver.accumulate_density(1., kVolume, f.data(), 2);
        ATV_CUDA_CHECK(cudaMemcpyAsync(actual.data(), rho, kNr * sizeof(double),
                                       cudaMemcpyDeviceToHost, gpu.stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(gpu.stream));
        return actual;
    }
};

TEST(DeviceBandSolver, RetrieveFermiRejectsMissingPacket) {
    dev::DeviceBandSolver solver(kN, kN, kN, 2);
    EXPECT_THROW(solver.retrieve_fermi(), std::logic_error);
}

TEST(DeviceBandSolver, LaunchFermiRejectsMissingGraph) {
    dev::DeviceBandSolver solver(kN, kN, kN, 2);
    EXPECT_THROW(solver.launch_fermi(), std::logic_error);
}

TEST(DeviceBandSolver, EnqueueFinalBandsCertifiesFreeElectronSpectrum) {
    FinalDensityCase fixture;
    auto& gpu = fixture.gpu;
    auto* spectrum = gpu.allocate<double>(2);
    auto* status = gpu.allocate<dev::FinalBandStatus>(1);
    fixture.solver.enqueue_final_bands({3,
                                        2,
                                        gpu.allocate<cuDoubleComplex>(6),
                                        gpu.allocate<cuDoubleComplex>(6),
                                        gpu.allocate<double>(4),
                                        {}},
                                       spectrum, status, 1e-6);
    dev::FinalBandStatus result{};
    double levels[2];
    ATV_CUDA_CHECK(cudaMemcpyAsync(&result, status, sizeof(result),
                                   cudaMemcpyDeviceToHost, gpu.stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(levels, spectrum, sizeof(levels),
                                   cudaMemcpyDeviceToHost, gpu.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(gpu.stream));
    ASSERT_TRUE(result.complete);
    EXPECT_NEAR(levels[0], 0., 1e-12);
    EXPECT_NEAR(levels[1], 2 * M_PI * M_PI / 25, 1e-12);
    EXPECT_LT(result.max_residual_ha, 1e-12);
    EXPECT_LT(result.max_normalization_error, 1e-12);
}

TEST(DeviceBandSolver, EnqueueFinalBandsKeepsRaggedPanelDestinationsSeparate) {
    FinalDensityCase fixture;
    auto& gpu = fixture.gpu;
    auto& mesh = fixture.mesh;
    auto smaller = mesh.gv_k.front();
    smaller.h.pop_back();
    smaller.k.pop_back();
    smaller.l.pop_back();
    smaller.g.pop_back();
    smaller.ekin.pop_back();
    mesh.gv_k.push_back(smaller);
    mesh.kb_proj_k.resize(2);
    mesh.atom_wfc_k.resize(2);
    dev::DeviceBandSolver solver(kN, kN, kN, 2, gpu.stream);
    solver.bind_grids(fixture.rho, fixture.veff);
    solver.build_kpoints(mesh, {}, kVolume, {});
    auto* spectrum = gpu.allocate<double>(4);
    auto* status = gpu.allocate<dev::FinalBandStatus>(2);
    auto* panels = gpu.allocate<cuDoubleComplex>(10);
    auto* work = gpu.allocate<cuDoubleComplex>(6);
    auto* norms = gpu.allocate<double>(4);
    for (int k = 0; k < 2; ++k) {
        solver.bind_kpoint(k);
        solver.enqueue_final_bands(
            {mesh.gv_k[k].count(), 2, panels + 6 * k, work, norms, {}, k},
            spectrum + 2 * k, status + k, 1e-6);
    }
    dev::FinalBandStatus result[2]{};
    double levels[4];
    ATV_CUDA_CHECK(cudaMemcpyAsync(result, status, sizeof(result),
                                   cudaMemcpyDeviceToHost, gpu.stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(levels, spectrum, sizeof(levels),
                                   cudaMemcpyDeviceToHost, gpu.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(gpu.stream));
    ASSERT_TRUE(result[0].complete && result[1].complete);
    EXPECT_NEAR(levels[1], 2 * M_PI * M_PI / 25, 1e-12);
    EXPECT_NEAR(levels[3], 2 * M_PI * M_PI / 16, 1e-12);
}

TEST(DeviceBandSolver, SolveFinalBandsResolvesSubThresholdFourierCoupling) {
    FinalDensityCase fixture;
    auto& gpu = fixture.gpu;
    // A point potential gives every Fourier pair an 8e-15 Ha coupling.
    // Ignoring entries below 1e-14 Ha cannot certify either Ritz vector.
    fixture.actual[0] = kNr * 8e-15;
    ATV_CUDA_CHECK(cudaMemcpyAsync(fixture.veff, fixture.actual.data(),
                                   kNr * sizeof(double), cudaMemcpyHostToDevice,
                                   gpu.stream));
    std::vector<double> norms(4);
    dev::FinalBandDestination output{3,
                                     2,
                                     gpu.allocate<cuDoubleComplex>(6),
                                     gpu.allocate<cuDoubleComplex>(6),
                                     gpu.allocate<double>(4),
                                     norms};
    const auto result = fixture.solver.solve_final_bands(fixture.eigenvalues,
                                                         output, 5e-15, 40);
    ASSERT_TRUE(result.complete);
    EXPECT_LE(result.max_residual_ha, 5e-15);
}

struct DeviceGrids {
    cudaStream_t stream;
    AccReal* rho = nullptr;
    AccReal* veff = nullptr;
    explicit DeviceGrids(cudaStream_t value) : stream(value) {}
    ~DeviceGrids() {
        cudaStreamSynchronize(stream);
        cudaFree(veff);
        cudaFree(rho);
    }
};
} // namespace

// Stream contract (cuda-pw-nondefault-stream): a solver handed a stream
// shares that serial chain; a stand-alone solver (diagnostics) still refuses
// the default stream. Physics-free: only the handle identity.
TEST(DeviceBandSolver, ConstructorBorrowsGivenStreamOrCreatesNonDefaultOne) {
    Resources gpu;
    ASSERT_NE(gpu.stream, static_cast<cudaStream_t>(nullptr));
    dev::DeviceBandSolver solver(kN, kN, kN, 2, gpu.stream);
    EXPECT_EQ(solver.stream(), gpu.stream);

    dev::DeviceBandSolver own(kN, kN, kN, 2);
    ASSERT_NE(own.stream(), static_cast<cudaStream_t>(nullptr));
    EXPECT_NE(own.stream(), gpu.stream);
}

static void compare_fourier_bands(int count, int extent, double amplitude,
                                  int bands = 1, int harmonic = 1) {
    host::PWKMesh mesh;
    mesh.gv_k.resize(1);
    mesh.kb_proj_k.resize(1);
    mesh.atom_wfc_k.resize(1);
    auto& modes = mesh.gv_k.front();
    modes.nx = extent;
    modes.ny = modes.nz = 1;
    for (int mode = 0; mode < count; ++mode) {
        modes.h.push_back(mode);
        modes.k.push_back(0);
        modes.l.push_back(0);
        modes.g.push_back({double(mode), 0, 0});
        modes.ekin.push_back(.5 * mode * mode);
    }
    host::PWWorkspace workspace;
    workspace.n_g = count;
    workspace.nr = workspace.fft_nx = extent;
    workspace.fft_ny = workspace.fft_nz = 1;
    workspace.omega = 2 * M_PI;
    workspace.gvec = &modes;
    workspace.fft = std::make_unique<host::FFTPlan3D>(extent, 1, 1);
    workspace.V_eff_r.resize({static_cast<std::size_t>(extent)});
    for (int point = 0; point < extent; ++point) {
        const double angle = 2 * M_PI * harmonic * point / extent;
        workspace.V_eff_r[point] =
            amplitude * (.3 * std::cos(angle) + .4 * std::sin(angle));
    }
    host::DavidsonSolver reference(bands, 1e-10, 40);
    reference.prepare(workspace);
    reference.step(workspace);
    Resources gpu;
    dev::DeviceBandSolver solver(extent, 1, 1, bands, gpu.stream, 1e-10);
    auto* potential = gpu.allocate<double>(extent);
    ATV_CUDA_CHECK(cudaMemcpyAsync(potential, workspace.V_eff_r.data(),
                                   extent * sizeof(double),
                                   cudaMemcpyHostToDevice, gpu.stream));
    solver.bind_grids(gpu.allocate<double>(extent), potential);
    solver.build_kpoints(mesh, {}, workspace.omega, {});
    solver.bind_kpoint(0);
    std::vector<double> norms(2 * bands);
    dev::FinalBandDestination output{
        count,
        bands,
        gpu.allocate<cuDoubleComplex>(count * bands),
        gpu.allocate<cuDoubleComplex>(count * bands),
        gpu.allocate<double>(2 * bands),
        norms};
    xt::xarray<AccReal> spectrum;
    ASSERT_FALSE(solver.solve_final_bands(spectrum, output, 1e-10, 1).complete);
    const auto result = solver.solve_final_bands(spectrum, output, 1e-10, 40);
    ASSERT_TRUE(result.complete);
    for (int band = 0; band < bands; ++band)
        EXPECT_NEAR(spectrum[band], workspace.eigenvalues[band], 1e-10);
    EXPECT_LT(result.max_residual_ha, 1e-10);
    EXPECT_LT(result.max_normalization_error, 1e-12);
}

TEST(DeviceBandSolver, EnqueueFinalBandsDropsNearlyDependentWarmColumns) {
    constexpr int count = 24, extent = 64, bands = 2;
    Resources gpu;
    host::PWKMesh mesh;
    mesh.gv_k.resize(1);
    mesh.kb_proj_k.resize(1);
    mesh.atom_wfc_k.resize(1);
    auto& g = mesh.gv_k.front();
    g.nx = extent;
    g.ny = g.nz = 1;
    for (int j = 0; j < count; ++j) {
        g.h.push_back(j);
        g.k.push_back(0);
        g.l.push_back(0);
        g.g.push_back({double(j), 0, 0});
        g.ekin.push_back(.5 * j * j);
    }
    dev::DeviceBandSolver solver(extent, 1, 1, bands, gpu.stream);
    auto* potential = gpu.allocate<double>(extent);
    std::vector<double> shift(extent, 3.);
    ATV_CUDA_CHECK(cudaMemcpyAsync(potential, shift.data(),
                                   extent * sizeof(double),
                                   cudaMemcpyHostToDevice, gpu.stream));
    solver.bind_grids(gpu.allocate<double>(extent), potential);
    solver.build_kpoints(mesh, {}, 2 * M_PI, {});
    solver.bind_kpoint(0);
    dev::FinalBandDestination output{
        count,
        bands,
        gpu.allocate<cuDoubleComplex>(count * bands),
        gpu.allocate<cuDoubleComplex>(count * bands),
        gpu.allocate<double>(2 * bands),
        {}};
    auto* spectrum = gpu.allocate<double>(bands);
    auto* status = gpu.allocate<dev::FinalBandStatus>(1);
    auto* trial = gpu.allocate<cuDoubleComplex>(count * bands);
    // After projecting out the kinetic seeds the second trial differs
    // from the first by less than the absolute seed rank threshold.
    cuDoubleComplex guesses[count * bands]{};
    guesses[count - 1].x = guesses[2 * count - 1].x = 1.;
    guesses[2 * count - 2].y = 5e-13;
    ATV_CUDA_CHECK(cudaMemcpyAsync(trial, guesses, sizeof(guesses),
                                   cudaMemcpyHostToDevice, gpu.stream));
    solver.enqueue_final_bands(output, spectrum, status, 1e-10, trial);
    double levels[bands];
    dev::FinalBandStatus result{};
    ATV_CUDA_CHECK(cudaMemcpyAsync(levels, spectrum, sizeof(levels),
                                   cudaMemcpyDeviceToHost, gpu.stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(&result, status, sizeof(result),
                                   cudaMemcpyDeviceToHost, gpu.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(gpu.stream));
    ASSERT_TRUE(result.complete);
    EXPECT_NEAR(levels[0], 3., 1e-12);
    EXPECT_NEAR(levels[1], 3.5, 1e-12);
}

TEST(DeviceBandSolver, SolveFinalBandsMatchesCpuThroughLastFourierDirection) {
    compare_fourier_bands(5, 16, 1);
}

TEST(DeviceBandSolver, SolveFinalBandsMatchesCpuAfterRitzRestart) {
    compare_fourier_bands(24, 64, 6);
}

TEST(DeviceBandSolver, SolveFinalBandsMatchesCpuForBatchedExpansion) {
    compare_fourier_bands(32, 64, 6, 3);
}

TEST(DeviceBandSolver, SolveFinalBandsRotatesOddPanelAcrossBlocks) {
    // Couple each of the seven lowest modes beyond the 28 seed columns.
    compare_fourier_bands(65, 256, 6, 7, 29);
}

TEST(DeviceBandSolver, SolveFinalBandsPreservesDegenerateCpuProjector) {
    constexpr int count = 10, extent = 32, bands = 2;
    host::PWKMesh mesh;
    mesh.gv_k.resize(1);
    mesh.kb_proj_k.resize(1);
    mesh.atom_wfc_k.resize(1);
    auto& modes = mesh.gv_k.front();
    modes.nx = extent;
    modes.ny = modes.nz = 1;
    for (int index = 0; index < count; ++index) {
        const int mode = (index / 2 + 1) * (index % 2 ? -1 : 1);
        modes.h.push_back(mode);
        modes.k.push_back(0);
        modes.l.push_back(0);
        modes.g.push_back({double(mode), 0, 0});
        modes.ekin.push_back(.5 * mode * mode);
    }
    host::PWWorkspace workspace;
    workspace.n_g = count;
    workspace.nr = workspace.fft_nx = extent;
    workspace.fft_ny = workspace.fft_nz = 1;
    workspace.omega = 2 * M_PI;
    workspace.gvec = &modes;
    workspace.fft = std::make_unique<host::FFTPlan3D>(extent, 1, 1);
    workspace.V_eff_r.resize({extent});
    workspace.V_eff_r.fill(0);
    host::DavidsonSolver reference(bands, 1e-10, 10);
    reference.prepare(workspace);
    reference.step(workspace);
    Resources gpu;
    dev::DeviceBandSolver solver(extent, 1, 1, bands, gpu.stream);
    auto* potential = gpu.allocate<double>(extent);
    ATV_CUDA_CHECK(
        cudaMemsetAsync(potential, 0, extent * sizeof(double), gpu.stream));
    solver.bind_grids(gpu.allocate<double>(extent), potential);
    solver.build_kpoints(mesh, {}, workspace.omega, {});
    solver.bind_kpoint(0);
    std::array<double, 2 * bands> norms{};
    dev::FinalBandDestination output{
        count,
        bands,
        gpu.allocate<cuDoubleComplex>(count * bands),
        gpu.allocate<cuDoubleComplex>(count * bands),
        gpu.allocate<double>(2 * bands),
        norms};
    xt::xarray<AccReal> spectrum;
    ASSERT_TRUE(solver.solve_final_bands(spectrum, output, 1e-6, 10).complete);
    std::array<std::complex<double>, count * bands> coefficients{};
    ATV_CUDA_CHECK(cudaMemcpyAsync(coefficients.data(), output.coefficients,
                                   sizeof(coefficients), cudaMemcpyDeviceToHost,
                                   gpu.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(gpu.stream));
    for (int band = 0; band < bands; ++band)
        EXPECT_NEAR(spectrum[band], workspace.eigenvalues[band], 1e-12);
    for (int row = 0; row < count; ++row) {
        for (int col = 0; col < count; ++col) {
            std::complex<double> difference{};
            for (int band = 0; band < bands; ++band) {
                difference += coefficients[band * count + row]
                              * std::conj(coefficients[band * count + col]);
                difference -= workspace.wfc(band, row)
                              * std::conj(workspace.wfc(band, col));
            }
            EXPECT_LT(std::abs(difference), 1e-12);
        }
    }
}

TEST(DeviceBandSolver, CachedRitzKeepsSpinChannelsApart) {
    FinalDensityCase c;
    EXPECT_THROW(c.solver.cached_ritz(0, 0), std::logic_error);
    c.solver.ensure_ritz_cache(1);
    EXPECT_THROW(c.solver.cached_ritz(0, 1), std::logic_error);
    c.solver.ensure_ritz_cache(2);
    // Two bands of the three-mode sphere per channel.
    EXPECT_EQ(c.solver.cached_ritz(0, 1) - c.solver.cached_ritz(0, 0), 6);
    c.solver.stash_ritz(1);
    const auto current = c.capture(true, {1, 1});
    const auto cached = c.capture(true, {1, 1}, c.solver.cached_ritz(0, 1));
    EXPECT_EQ(current, cached);
    EXPECT_THROW(c.solver.load_ritz(0, 2), std::logic_error);
}

TEST(DeviceBandSolver, AccumulateFinalDensityUsesEachSavedSpinBlock) {
    FinalDensityCase fixture;
    const double amplitude = std::sqrt(.5);
    std::array<cufftDoubleComplex, 12> coefficients{};
    coefficients[0].x = coefficients[1].x = coefficients[6].x = amplitude;
    coefficients[7].x = -amplitude;
    auto* saved = fixture.gpu.allocate<cufftDoubleComplex>(coefficients.size());
    ATV_CUDA_CHECK(cudaMemcpyAsync(saved, coefficients.data(),
                                   sizeof(coefficients), cudaMemcpyHostToDevice,
                                   fixture.gpu.stream));
    const auto alpha = fixture.capture(true, {kTiny, 0}, saved);
    const auto beta = fixture.capture(true, {kTiny, 0}, saved + 6);
    EXPECT_NEAR(alpha.front() * kVolume / kTiny, 2., 1e-12);
    EXPECT_NEAR(beta.front() * kVolume / kTiny, 0., 1e-12);
    for (int point = 0; point < kNr; ++point)
        EXPECT_NEAR((alpha[point] + beta[point]) * kVolume / kTiny, 2., 1e-12);
}

// An isolated tiny occupation survives the exact final density (to grid and
// integral precision) while the legacy path drops it entirely.
TEST(DeviceBandSolver, AccumulateFinalDensityRetainsIsolatedTinyTails) {
    FinalDensityCase c;
    for (double tail : {kTiny, -kTiny, 1e-16}) {
        const auto legacy = c.capture(false, {0, tail}),
                   exact = c.capture(true, {0, tail});
        double integral = 0, old_integral = 0, grid_error = 0;
        for (int i = 0; i < kNr; ++i) {
            require(legacy[i] == 0, "legacy tiny cutoff retained");
            grid_error =
                std::max(grid_error, std::abs(exact[i] * kVolume / tail - 1));
            integral += exact[i] * kVolume / kNr;
            old_integral += legacy[i] * kVolume / kNr;
        }
        const double scaled = std::abs(integral / tail - 1),
                     old_scaled = std::abs(old_integral / tail - 1);
        require(grid_error < 1e-12 && scaled < 1e-12 && old_scaled == 1,
                "isolated tail scaled density control");
        std::printf(
            "DENSITY_TAIL f=%.17g integrated=%.17g old_scaled_error=%.17g "
            "exact_scaled_error=%.17g grid_scaled_error=%.17g\n",
            tail, integral, old_scaled, scaled, grid_error);
    }
}

TEST(DeviceBandSolver,
     AccumulateFinalDensityMatchesLegacyDensityForOrdinaryOccupations) {
    FinalDensityCase c;
    const auto old_normal = c.capture(false, {.3, .7}),
               new_normal = c.capture(true, {.3, .7});
    for (int i = 0; i < kNr; ++i) {
        require(old_normal[i] == new_normal[i],
                "normal legacy density unchanged bitwise");
        require(std::abs(new_normal[i] - 1 / kVolume) < 1e-15,
                "two-band normal analytic density");
    }
}

TEST(DeviceBandSolver, AccumulateFinalDensityGivesZeroForEmptyOccupations) {
    FinalDensityCase c;
    const auto empty = c.capture(true, {0, 0});
    for (double r : empty)
        require(r == 0, "exact empty occupation zero");
}

TEST(DeviceBandSolver,
     AccumulateFinalDensityRejectsNonfiniteOccupationBeforeMutation) {
    FinalDensityCase c;
    ATV_CUDA_CHECK(cudaMemcpyAsync(c.rho, c.sentinel.data(),
                                   kNr * sizeof(double), cudaMemcpyHostToDevice,
                                   c.gpu.stream));
    bool rejected = false;
    try {
        c.solver.accumulate_final_density(
            1., kVolume,
            std::array<double, 2>{.3, std::numeric_limits<double>::quiet_NaN()},
            nullptr);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "nonfinite final f rejected");
    ATV_CUDA_CHECK(cudaMemcpyAsync(c.actual.data(), c.rho, kNr * sizeof(double),
                                   cudaMemcpyDeviceToHost, c.gpu.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(c.gpu.stream));
    require(c.actual == c.sentinel, "validation before density mutation");
}

// Real DeviceBandSolver H application: no SCF, private Ritz access or new
// API. Rescaling the NC projectors (with compensating D) must leave H·ψ equal
// to the CPU full Hamiltonian of the unscaled potential.
TEST(DeviceBandSolver, ApplyHHostMatchesCpuHamiltonianUnderProjectorRescaling) {
    using namespace nc_gauge_test;
    for (bool nonzero_k : {false, true}) {
        const auto g = modes(nonzero_k);
        const auto c = wave(g);
        const auto original = potential(1, nonzero_k, 3);
        PWSetup ref;
        PWWorkspace ref_ws;
        prepare(ref, ref_ws, original, g, c);
        const auto expected = full_d_h(original, ref, c);
        AccReal nonlocal_norm = 0;
        for (std::size_t i = 0; i < c.size(); ++i)
            nonlocal_norm +=
                std::norm(expected[i] - g.ekin[i % g.count()] * c[i]);
        ASSERT_GT(nonlocal_norm, 1e-4);
        for (AccReal scale : {AccReal(1), AccReal(1e9), AccReal(1e-35)}) {
            SCOPED_TRACE(::testing::Message()
                         << "k=" << nonzero_k << " scale=" << scale);
            const auto d = potential(scale, nonzero_k, 3);
            PWSetup p;
            PWWorkspace p_ws;
            prepare(p, p_ws, d, g, c);
            dev::DeviceBandSolver solver(g.nx, g.ny, g.nz, 3);
            DeviceGrids grids(solver.stream());
            const auto bytes = std::size_t(p_ws.nr) * sizeof(AccReal);
            ASSERT_EQ(cudaMalloc(&grids.rho, bytes), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&grids.veff, bytes), cudaSuccess);
            ASSERT_EQ(cudaMemsetAsync(grids.rho, 0, bytes, grids.stream),
                      cudaSuccess);
            ASSERT_EQ(cudaMemsetAsync(grids.veff, 0, bytes, grids.stream),
                      cudaSuccess);
            solver.bind_grids(grids.rho, grids.veff);
            solver.build_kpoints(p.mesh, p.ions.positions, p.ions.vol_bohr,
                                 p_ws.wfc);
            solver.bind_kpoint(0);
            std::vector<C> actual(c.size());
            for (int b = 0; b < 3; ++b)
                solver.apply_h_host(c.data() + b * g.count(),
                                    actual.data() + b * g.count());
            for (std::size_t i = 0; i < c.size(); ++i) {
                const AccReal gate = 1e-8 + 1e-7 * std::abs(expected[i]);
                EXPECT_LE(std::abs(actual[i] - expected[i]), gate)
                    << "component " << i;
            }
        }
    }
}

TEST(DeviceBandSolver,
     BindKpointRestoresCoupledProjectorsAcrossUnequalSpheres) {
    using namespace nc_gauge_test;
    // Signed off-diagonal D within each angular channel (coupled KB).
    const auto d = potential(1., true);
    ASSERT_NE(d.d_ij.at(1), 0.);
    PWSetup gamma, shifted;
    PWWorkspace a, b;
    auto g = modes(false);
    const auto x = wave(g);
    prepare(gamma, a, d, g, x);
    const auto hx = full_d_h(d, gamma, x);
    auto k = modes(true);
    k.g.pop_back();
    k.h.pop_back();
    k.k.pop_back();
    k.l.pop_back();
    k.ekin.pop_back();
    const auto y = wave(k);
    prepare(shifted, b, d, k, y);
    const auto hy = full_d_h(d, shifted, y);
    auto& mesh = gamma.mesh;
    mesh.gv_k.push_back(k);
    mesh.kb_proj_k.push_back(shifted.mesh.kb_proj_k.front());
    mesh.atom_wfc_k.resize(2);

    Resources gpu;
    dev::DeviceBandSolver solver(g.nx, g.ny, g.nz, 3, gpu.stream);
    auto* veff = gpu.allocate<double>(a.nr);
    ATV_CUDA_CHECK(cudaMemsetAsync(veff, 0, a.nr * sizeof(double), gpu.stream));
    solver.bind_grids(gpu.allocate<double>(a.nr), veff);
    solver.build_kpoints(mesh, gamma.ions.positions, gamma.ions.vol_bohr, {});
    for (int ik : {1, 0, 1}) {
        SCOPED_TRACE(ik);
        solver.bind_kpoint(ik);
        const auto& expected = ik ? hy : hx;
        std::vector<C> actual(expected.size());
        solver.apply_h_host((ik ? y : x).data(), actual.data(), 3);
        for (std::size_t i = 0; i < actual.size(); ++i)
            EXPECT_NEAR(std::abs(actual[i] - expected[i]), 0., 1e-8) << i;
    }
}

namespace {
double* bind_cosine(dev::DeviceBandSolver& solver, Resources& gpu,
                    const host::GVectorList& g) {
    host::PWKMesh mesh;
    mesh.gv_k = {g};
    mesh.kb_proj_k.resize(1);
    mesh.atom_wfc_k.resize(1);
    const int nr = g.nx * g.ny * g.nz;
    auto* veff = gpu.allocate<double>(nr);
    std::vector<double> potential(nr);
    for (int j = 0; j < nr; ++j)
        potential[j] = 2 * std::cos(2 * M_PI * (j % g.nx) / g.nx);
    ATV_CUDA_CHECK(cudaMemcpyAsync(veff, potential.data(), nr * sizeof(double),
                                   cudaMemcpyHostToDevice, gpu.stream));
    solver.bind_grids(gpu.allocate<double>(nr), veff);
    solver.build_kpoints(mesh, {}, kVolume, {});
    solver.bind_kpoint(0);
    return veff;
}
} // namespace

TEST(DeviceBandSolver, ApplyHHostConvolvesDistinctBandsAcrossBatchBoundaries) {
    const auto g = nc_gauge_test::modes(true);
    Resources gpu;
    constexpr int bands = 7;
    dev::DeviceBandSolver solver(g.nx, g.ny, g.nz, bands, gpu.stream);
    bind_cosine(solver, gpu, g);
    using C = std::complex<AccReal>;
    std::vector<C> psi(bands * g.count()), actual(psi.size());
    for (int b = 0; b < bands; ++b)
        psi[b * g.count() + b] = C(b + 1, .5 - b);
    solver.apply_h_host(psi.data(), actual.data(), bands);
    // 2 cos(x) shifts a single Fourier mode to both adjacent modes.
    for (int b = 0; b < bands; ++b)
        for (int j = 0; j < g.count(); ++j) {
            const double factor = j == b ? g.ekin[j] : std::abs(j - b) == 1;
            const auto expected = factor * psi[b * g.count() + b];
            EXPECT_NEAR(std::abs(actual[b * g.count() + j] - expected), 0,
                        1e-12);
        }
    EXPECT_THROW(solver.apply_h_host(psi.data(), actual.data(), bands + 1),
                 std::invalid_argument);
}

TEST(DeviceBandSolver, SolveAppendsNormalizedCorrectionsBeyondSeedSpace) {
    auto g = nc_gauge_test::modes(false);
    std::fill(g.ekin.begin(), g.ekin.end(), 0.);
    Resources gpu;
    dev::DeviceBandSolver solver(g.nx, g.ny, g.nz, 1, gpu.stream);
    auto* veff = bind_cosine(solver, gpu, g);
    // The nine-mode open chain has eigenvalues 2 cos(jπ/10). Four
    // independent seeds cannot span the ground state.
    xt::xarray<AccReal> eigenvalues;
    solver.solve(eigenvalues, 10, kBandTolerance, false, 0);
    EXPECT_NEAR(eigenvalues[0], -2 * std::cos(M_PI / 10), 1e-10);

    // A uniform shift changes H but preserves the converged eigenvector.
    // A single warm sweep must recover the shifted root without corrections.
    solver.stash_ritz(0);
    std::vector<double> potential(g.nx * g.ny * g.nz);
    auto upload = [&] {
        ATV_CUDA_CHECK(cudaMemcpyAsync(veff, potential.data(),
                                       potential.size() * sizeof(double),
                                       cudaMemcpyHostToDevice, gpu.stream));
    };
    for (std::size_t i = 0; i < potential.size(); ++i)
        potential[i] = 3 + 2 * std::cos(2 * M_PI * (i % g.nx) / g.nx);
    upload();
    solver.solve(eigenvalues, 1, kBandTolerance, true, 0);
    EXPECT_NEAR(eigenvalues[0], 3 - 2 * std::cos(M_PI / 10), 1e-10);

    // A vector already spanned by the seed pool must not introduce a
    // spurious zero below a positive spectrum.
    std::fill(potential.begin(), potential.end(), 3.);
    upload();
    solver.solve(eigenvalues, 1, kBandTolerance, false, 0);
    solver.stash_ritz(0);
    solver.solve(eigenvalues, 1, kBandTolerance, true, 0);
    EXPECT_NEAR(eigenvalues[0], 3., 1e-12);
}
