#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/internal/convergence.h"
#include "atomiverse/cpu/planewave/internal/ewald.h"
#include "atomiverse/cpu/planewave/internal/pw_radial_derivatives.h"
#include "atomiverse/cpu/planewave/internal/radial_table.h"
#include "atomiverse/cpu/planewave/internal/xc_quadrature.h"
#include "atomiverse/cpu/planewave/qe_units.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/planewave/internal/frozen_functional_virial.cuh"
#include "atomiverse/cuda/planewave/internal/grid_map.cuh"
#include "atomiverse/cuda/planewave/internal/pw_forces.cuh"
#include "atomiverse/cuda/planewave/internal/ts_dispersion.cuh"
#include "atomiverse/cuda/planewave/internal/xc_frozen_virial.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
namespace ATV::cuda::pw::internal {
namespace dev = ::ATV::cuda::pw::internal;
namespace host = ::ATV::cpu::pw::internal;
using namespace ATV;
namespace {
constexpr int block = 256;
constexpr int aa[6] = {0, 1, 2, 0, 0, 1}, bb[6] = {0, 1, 2, 1, 2, 2};
void require(bool yes, const char* why) {
    if (!yes)
        throw std::runtime_error(why);
}
void blas_check(cublasStatus_t status) {
    require(status == CUBLAS_STATUS_SUCCESS, "total prototype cuBLAS");
}
__global__ void add_ionic(double* F, const double* ionic, int n) {
    int i = blockIdx.x * block + threadIdx.x;
    if (i < 3 * n) {
        F[i] += ionic[i];
        // A rigid translation of a one-ion cell leaves its energy invariant.
        // Preserve invalid values for the derivative certificate.
        if (n == 1 && isfinite(F[i]))
            F[i] = 0;
    }
}
__global__ void sum_terms(dev::FrozenOperatorVirial* t) {
    int lane = threadIdx.x;
    if (lane >= 10)
        return;
    double value = 0;
    for (int i = 0; i < 6; ++i)
        value += lane ? t[i].virial_ha[lane - 1] : t[i].energy_ha;
    if (lane)
        t[6].virial_ha[lane - 1] = value;
    else
        t[6].energy_ha = value;
}
__global__ void publish_candidate(cuda::Frame target, const double* F,
                                  const dev::FrozenOperatorVirial* terms, int n,
                                  bool force, bool stress, double force_scale,
                                  double physical_energy_ev, double hartree_ev,
                                  const int* approved = nullptr,
                                  const FermiState* scf = nullptr) {
    if (approved && !*approved)
        return;
    const int i = blockIdx.x * block + threadIdx.x;
    if (force && i < n) {
        cuda::add_force(target.atoms.fx, i, F[3 * i] * force_scale,
                        target.force_fault);
        cuda::add_force(target.atoms.fy, i, F[3 * i + 1] * force_scale,
                        target.force_fault);
        cuda::add_force(target.atoms.fz, i, F[3 * i + 2] * force_scale,
                        target.force_fault);
    }
    if (i == 0) {
        target.scalars->energy +=
            scf ? scf->energy / cpu::pw::qe_units::rydberg_to_hartree
                      * cpu::pw::qe_units::rydberg_to_ev
                : physical_energy_ev;
        if (stress) {
            const int a[6] = {0, 1, 2, 0, 0, 1}, b[6] = {0, 1, 2, 1, 2, 2};
            for (int v = 0; v < 6; ++v)
                target.scalars->stress[v] +=
                    .5
                    * (terms[6].virial_ha[3 * a[v] + b[v]]
                       + terms[6].virial_ha[3 * b[v] + a[v]])
                    * hartree_ev;
        }
    }
}
} // namespace
namespace {
__global__ void reset_certificate(FrozenDerivativeCertificate* out) {
    *out = {};
}
__global__ void reset_domain(FrozenSpinDomainStatus* out) {
    *out = {{INFINITY, INFINITY}, 0, 0, 1};
}
__global__ void certificate_kernel(
    const FrozenOperatorVirial* terms, const double* force,
    const cufftDoubleComplex* reference, const cufftDoubleComplex* current,
    const cufftDoubleComplex* orbital, int ng0, int atoms, bool want_force,
    bool want_stress, FrozenDerivativeCertificate* out, double force_scale,
    double hartree_ev, double volume) {
    __shared__ double anti[256], delta[256];
    __shared__ int finite[256], same[256];
    int t = threadIdx.x;
    double maxanti = 0, diff = 0;
    int good = 1, unchanged = 1;
    if (want_force)
        for (int i = blockIdx.x * block + t; i < 3 * atoms;
             i += gridDim.x * block)
            good &= isfinite(force[i]) && isfinite(force[i] * force_scale);
    if (want_stress && !blockIdx.x) {
        for (int i = t; i < 70; i += 256) {
            const auto& term = terms[i / 10];
            double v = i % 10 ? term.virial_ha[i % 10 - 1] : term.energy_ha;
            good &= isfinite(v);
        }
        if (t < 9) {
            int a = t / 3, b = t % 3;
            maxanti =
                fabs(terms[6].virial_ha[t] - terms[6].virial_ha[3 * b + a]);
            const double w =
                .5 * (terms[6].virial_ha[t] + terms[6].virial_ha[3 * b + a]);
            good &=
                isfinite(w * hartree_ev) && isfinite(w * hartree_ev / volume);
        }
    }
    for (int i = blockIdx.x * block + t; i < ng0; i += gridDim.x * block) {
        const auto r = reference[i], c = current[i], o = orbital[i];
        good &= isfinite(r.x) && isfinite(r.y) && isfinite(c.x) && isfinite(c.y)
                && isfinite(o.x) && isfinite(o.y);
        unchanged &= __double_as_longlong(r.x) == __double_as_longlong(c.x)
                     && __double_as_longlong(r.y) == __double_as_longlong(c.y);
        diff += (r.x - o.x) * (r.x - o.x) + (r.y - o.y) * (r.y - o.y);
    }
    anti[t] = maxanti;
    delta[t] = diff;
    finite[t] = good;
    same[t] = unchanged;
    __syncthreads();
    for (int step = 128; step; step /= 2) {
        if (t < step) {
            anti[t] = fmax(anti[t], anti[t + step]);
            delta[t] += delta[t + step];
            finite[t] &= finite[t + step];
            same[t] &= same[t + step];
        }
        __syncthreads();
    }
    if (t == 0) {
        if (!blockIdx.x)
            out->max_antisymmetric_ha = anti[0];
        atomicAdd(&out->density_mismatch_squared, delta[0]);
        atomicAnd(&out->finite, finite[0]);
        atomicAnd(&out->reference_unchanged, same[0]);
    }
}

__global__ void spin_domain_kernel(FrozenSpinDomainInput input,
                                   FrozenSpinDomainStatus* output) {
    __shared__ double minimum[2][256], polarization[256];
    __shared__ unsigned violations[256], finite[256];
    double lo[2] = {INFINITY, INFINITY}, zmax = 0;
    unsigned flags = 0, valid = 1;
    for (std::size_t i = blockIdx.x * block + threadIdx.x;
         i < static_cast<std::size_t>(input.count);
         i += gridDim.x * blockDim.x) {
        const double a = input.rho[0][i], b = input.rho[1][i];
        valid &= isfinite(a) && isfinite(b);
        lo[0] = fmin(lo[0], a);
        lo[1] = fmin(lo[1], b);
        // MP1 can put one spin strictly below zero. The GGA point
        // law differentiates the positive part at fixed sign and retains
        // the raw gradient flux. Keep the kink, vacuum, near-saturation
        // from above and invalid gradient invariants outside that domain.
        const double pa = fmax(a, 0.), pb = fmax(b, 0.), total = pa + pb;
        valid &= isfinite(total);
        const bool projected = input.signed_mp1 && input.gga
                               && (a < -1e-15 || b < -1e-15) && total > 1e-12;
        if (!projected && (a <= 1e-15 || b <= 1e-15))
            flags |= 1u;
        if (total <= 1e-12)
            flags |= 2u;
        if (total > 0 && isfinite(total)) {
            const double zeta = (pa - pb) / total;
            zmax = fmax(zmax, fabs(zeta));
            if (!projected && fabs(zeta) >= 1. - 1e-14)
                flags |= 4u;
        }
        if (input.gga) {
            double g[2][3];
            for (int s = 0; s < 2; ++s)
                for (int d = 0; d < 3; ++d) {
                    g[s][d] = input.gradient[s][d][i];
                    valid &= isfinite(g[s][d]);
                }
            // |a.b| <= (|a|²+|b|²)/2 is automatic for real gradients.
            // Form both squared norms directly: subtracting the rounded
            // invariants spuriously rejects nearly unpolarized densities.
            double sum2 = 0, difference2 = 0;
            for (int d = 0; d < 3; ++d) {
                const double sum = g[0][d] + g[1][d];
                const double difference = g[0][d] - g[1][d];
                sum2 += sum * sum;
                difference2 += difference * difference;
            }
            valid &= isfinite(sum2) && isfinite(difference2);
        }
    }
    minimum[0][threadIdx.x] = lo[0];
    minimum[1][threadIdx.x] = lo[1];
    polarization[threadIdx.x] = zmax;
    // LSDA uses signed_lsda_point for both SCF and virial, including
    // the zero minority limit. Only GGA requires an interior test.
    violations[threadIdx.x] = input.gga ? flags : 0;
    finite[threadIdx.x] = valid;
    __syncthreads();
    for (int step = 128; step; step /= 2) {
        if (threadIdx.x < step) {
            for (int s = 0; s < 2; ++s)
                minimum[s][threadIdx.x] = fmin(minimum[s][threadIdx.x],
                                               minimum[s][threadIdx.x + step]);
            polarization[threadIdx.x] = fmax(polarization[threadIdx.x],
                                             polarization[threadIdx.x + step]);
            violations[threadIdx.x] |= violations[threadIdx.x + step];
            finite[threadIdx.x] &= finite[threadIdx.x + step];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        for (int s = 0; s < 2; ++s)
            atomic_extremum<true>(&output->minimum[s], minimum[s][0]);
        atomic_max_nonneg(&output->max_abs_zeta, polarization[0]);
        atomicOr(&output->violations, violations[0]);
        atomicAnd(&output->finite, finite[0]);
    }
}
struct SpinChargePacket {
    double f_count[2]{}, orbital_charge[2]{}, rho_charge[2]{};
    int finite = 1, prefix_exact = 1;
};
// The per-panel status is scratch. Fold it before the next solve reuses it.
__global__ void merge_status(FinalBandStatus* total,
                             const FinalBandStatus* panel) {
    total->complete &= panel->complete;
    total->max_residual_ha =
        fmax(total->max_residual_ha, panel->max_residual_ha);
    total->max_normalization_error =
        fmax(total->max_normalization_error, panel->max_normalization_error);
}
struct DerivativePacket {
    FermiState scf;
    FermiState filling;
    FinalBandStatus bands[2];
    FrozenDerivativeCertificate certificate;
    FrozenSpinDomainStatus domain;
    SpinChargePacket charge;
    double stress_ev_ang3[6];
    int approved;
};
// Device acceptance of the whole candidate: certificate, final bands,
// filling and SCF status, and for spin the charge packet and XC domain. The
// stress lanes are formed only for an approved candidate.
__global__ void qualify_candidate(DerivativePacket* packet, bool spin,
                                  bool fixed, FixedSpinOccupations expected,
                                  int electrons,
                                  const FrozenOperatorVirial* terms,
                                  double hartree_ev, double volume) {
    const auto& cert = packet->certificate;
    bool valid = cert.finite && cert.reference_unchanged
                 && isfinite(cert.density_mismatch_squared)
                 && cert.max_antisymmetric_ha <= 1e-9;
    valid &= packet->bands[0].complete && (!spin || packet->bands[1].complete)
             && !packet->filling.failure && !packet->scf.failure;
    if (spin) {
        const auto& charge = packet->charge;
        valid &=
            charge.finite && (!fixed || charge.prefix_exact)
            && fabs(charge.f_count[0] + charge.f_count[1] - electrons) < 1e-8;
        for (int channel = 0; channel < 2; ++channel) {
            const double count =
                fixed ? (channel ? expected.beta : expected.alpha)
                      : charge.f_count[channel];
            valid &= fabs(charge.f_count[channel] - count) < 1e-8
                     && fabs(charge.orbital_charge[channel] - count) < 1e-8
                     && fabs(charge.rho_charge[channel] - count) < 1e-8;
        }
        if (terms)
            valid &= packet->domain.finite && !packet->domain.violations;
    }
    if (terms && valid) {
        constexpr int row[] = {0, 1, 2, 0, 0, 1};
        constexpr int col[] = {0, 1, 2, 1, 2, 2};
        for (int lane = 0; lane < 6; ++lane)
            packet->stress_ev_ang3[lane] =
                .5
                * (terms[6].virial_ha[3 * row[lane] + col[lane]]
                   + terms[6].virial_ha[3 * col[lane] + row[lane]])
                * hartree_ev / volume;
    }
    packet->approved = valid;
}
__global__ void sum_spin_density(const cufftDoubleComplex* a,
                                 const cufftDoubleComplex* b,
                                 cufftDoubleComplex* total, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        total[i] = {a[i].x + b[i].x, a[i].y + b[i].y};
}
__global__ void certify_spin_reference(const cufftDoubleComplex* before_a,
                                       const cufftDoubleComplex* before_b,
                                       const cufftDoubleComplex* after_a,
                                       const cufftDoubleComplex* after_b, int n,
                                       FrozenDerivativeCertificate* packet) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        auto a = before_a[i], b = before_b[i], c = after_a[i], d = after_b[i];
        if (__double_as_longlong(a.x) != __double_as_longlong(c.x)
            || __double_as_longlong(a.y) != __double_as_longlong(c.y)
            || __double_as_longlong(b.x) != __double_as_longlong(d.x)
            || __double_as_longlong(b.y) != __double_as_longlong(d.y))
            atomicAnd(&packet->reference_unchanged, 0);
    }
}
__global__ void reset_charge(const cufftDoubleComplex* ra,
                             const cufftDoubleComplex* rb, int zero,
                             double omega, SpinChargePacket* out) {
    SpinChargePacket packet{};
    for (int spin = 0; spin < 2; ++spin) {
        auto rho = (spin ? rb : ra)[zero];
        packet.rho_charge[spin] = omega * rho.x;
        packet.finite &= isfinite(packet.rho_charge[spin]) && isfinite(rho.y);
    }
    *out = packet;
}

// Each row of blocks covers one band of a ragged k-major panel.
__global__ void spin_charge_packet(const cufftDoubleComplex* C, const double* f,
                                   const size_t* offsets, const double* weights,
                                   int nb, bool fixed, bool mp1,
                                   FixedSpinOccupations occupied,
                                   SpinChargePacket* out) {
    const int k = blockIdx.y / (2 * nb), band = blockIdx.y % (2 * nb),
              spin = band / nb;
    const int ng = (offsets[k + 1] - offsets[k]) / (2 * nb);
    const int g = blockIdx.x * block + threadIdx.x;
    const double occ = f[blockIdx.y];
    double norm = 0;
    if (g < ng) {
        auto c = C[offsets[k] + size_t(band) * ng + g];
        norm = c.x * c.x + c.y * c.y;
    }
    using Reduce = cub::BlockReduce<double, block>;
    __shared__ Reduce::TempStorage temp;
    double sum = Reduce(temp).Sum(norm);
    if (!threadIdx.x) {
        atomicAdd(&out->orbital_charge[spin], occ * sum);
        if (!isfinite(occ * sum))
            atomicAnd(&out->finite, 0);
        if (!blockIdx.x) {
            double weight = weights[k];
            double expected =
                band % nb < (spin ? occupied.beta : occupied.alpha) ? weight
                                                                    : 0.;
            if (!isfinite(occ) || (!mp1 && (occ < 0 || occ > weight)))
                atomicAnd(&out->finite, 0);
            if (fixed
                && __double_as_longlong(occ) != __double_as_longlong(expected))
                atomicAnd(&out->prefix_exact, 0);
            atomicAdd(&out->f_count[spin], occ);
        }
    }
}
} // namespace
void classify_frozen_spin_domain(FrozenSpinDomainInput input,
                                 FrozenSpinDomainStatus* output,
                                 cudaStream_t stream) {
    if (input.count <= 0 || !input.rho[0] || !input.rho[1] || !output)
        throw std::invalid_argument("spin XC domain input/status shape");
    if (input.gga)
        for (int s = 0; s < 2; ++s)
            for (int d = 0; d < 3; ++d)
                if (!input.gradient[s][d])
                    throw std::invalid_argument(
                        "spin XC domain gradient shape");
    reset_domain<<<1, 1, 0, stream>>>(output);
    spin_domain_kernel<<<grid_size(input.count), block, 0, stream>>>(input,
                                                                     output);
    ATV_CUDA_CHECK(cudaGetLastError());
}
void certify_frozen_derivatives(
    const FrozenOperatorVirial* terms, const double* force,
    const cufftDoubleComplex* reference, const cufftDoubleComplex* current,
    const cufftDoubleComplex* orbital, int ng0, int atoms, bool want_force,
    bool want_stress, FrozenDerivativeCertificate* out, double force_scale,
    double hartree_ev, double volume, cudaStream_t stream) {
    if (ng0 < 0 || atoms < 0 || !out
        || (ng0 && (!reference || !current || !orbital))
        || (want_force && atoms && !force) || (want_stress && !terms))
        throw std::invalid_argument("certificate shape/input");
    reset_certificate<<<1, 1, 0, stream>>>(out);
    certificate_kernel<<<grid_size(std::max(ng0, want_force ? 3 * atoms : 0)),
                         block, 0, stream>>>(
        terms, force, reference, current, orbital, ng0, atoms, want_force,
        want_stress, out, force_scale, hartree_ev, volume);
    ATV_CUDA_CHECK(cudaGetLastError());
}
struct FrozenFunctionalWorkspace::Impl {
    const cpu::Frame& frame;
    const AccReal volume_bohr;
    const int n_elec;
    cudaStream_t stream;
    int bands, ng, ng0, natoms;
    int packed_bands = 0, zero_index = -1;
    bool polarized;
    std::optional<FixedSpinOccupations> fixed_spin;
    cpu::xc::XCType functional;
    electronic::Smearing filling;
    double width_ha;
    bool need_force, need_stress;
    double band_tolerance; // final-band solve and certification [Ha]
    std::size_t bytes = 0;
    enum class Phase { ready, submitted, retrieved };
    Phase phase = Phase::ready;
    bool resident = false;
    // Cold host sources and all readback destinations outlive release()'s drain.
    std::array<std::vector<double>, 3> G, q;
    std::vector<double> R, slope, couplings, local_value, local_slope,
        positions, ionic_force;
    std::vector<cufftDoubleComplex> structure;
    // NLCC (empty without a core): form factors [species][G] for the force,
    // the phase-weighted radial slope per G for the stress.
    bool core = false;
    std::vector<double> core_value;
    std::vector<cufftDoubleComplex> core_slope;
    double* d_core_value = nullptr;
    cufftDoubleComplex* d_core_slope = nullptr;
    std::vector<dev::FrozenProjectorColumn> columns;
    std::vector<dev::FrozenProjectorSpecies> projector_species;
    std::vector<int> atom_species;
    std::unique_ptr<host::EwaldSummation> ionic;
    FrozenFunctionalOutcome value;
    FrozenOperatorVirial ionic_term{}, host_total{};
    DerivativePacket *device_packet = nullptr, *host_packet = nullptr;
    std::size_t packet_bytes = 0;
    FrozenDerivativeCertificate* device_certificate = nullptr;
    std::vector<double> force_values;
    double* d_spectrum = nullptr;
    double* d_weights = nullptr;
    size_t* d_offsets = nullptr;
    FinalBandStatus* panel_status = nullptr;
    std::vector<std::size_t> offsets;
    FrozenSpinDomainStatus* device_domain = nullptr;
    bool unsupported_domain = false;
    SpinChargePacket* device_spin_charge = nullptr;
    std::vector<void*> memory;
    std::unique_ptr<dev::FFTPlan3D> base, quad;
    cublasHandle_t blas = nullptr;
    dev::FrozenReciprocalView Gview{};
    std::vector<dev::FrozenNonlocalDeviceGeometry> geometries;
    std::vector<AccReal> weights;
    dev::FrozenLocalDeviceView local{};
    dev::FrozenNonlocalDeviceScratch nl_scratch{};
    int *dh = nullptr, *dk = nullptr, *dl = nullptr, *d_atom_species = nullptr;
    cufftDoubleComplex *dC = nullptr, *rho_orb = nullptr, *rho_ref = nullptr,
                       *half = nullptr, *residual_work = nullptr;
    double *rho_acc = nullptr, *df = nullptr, *forces = nullptr,
           *d_ionic_force = nullptr, *device_norms = nullptr;
    dev::FrozenOperatorVirial* terms = nullptr;
    std::array<cufftDoubleComplex*, 2> rho_ref_spin{}, rho_orb_spin{};
    FrozenSpinWorkspaceView spin_xc{};
    FrozenLsdaWorkspaceView xc{};
    FrozenPbeWorkspaceView gga{};
    template <class T>
    T* allocate(std::size_t n) {
        T* p = nullptr;
        if (!n)
            return p;
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&p, n * sizeof(T)));
        try {
            memory.push_back(p);
        } catch (...) {
            cudaFree(p);
            throw;
        }
        bytes += n * sizeof(T);
        return p;
    }
    template <class T>
    T* upload(const std::vector<T>& v) {
        T* p = allocate<T>(v.size());
        if (p)
            ATV_CUDA_CHECK(cudaMemcpyAsync(p, v.data(), v.size() * sizeof(T),
                                           cudaMemcpyHostToDevice, stream));
        return p;
    }
    void release() noexcept {
        if (stream)
            cudaStreamSynchronize(stream);
        quad.reset();
        base.reset();
        if (blas)
            cublasDestroy(blas);
        blas = nullptr;
        for (auto* p : memory)
            cudaFree(p);
        memory.clear();
        if (host_packet)
            cudaFreeHost(host_packet);
        host_packet = nullptr;
    }
    // Ionic positions [Bohr], Ewald energy, virial and forces (host, cold).
    void prepare_ionic(const cpu::Frame& f, const host::PWIons& ions) {
        std::vector<Vec3> pos_ang;
        for (int i = 0; i < natoms; ++i) {
            pos_ang.push_back(
                {f.span(kAtom_x)[i], f.span(kAtom_y)[i], f.span(kAtom_z)[i]});
            for (int a = 0; a < 3; ++a)
                positions.push_back(ions.positions[i][a]);
        }
        ionic = std::make_unique<host::EwaldSummation>(
            pos_ang, ions.ionic_charges, f.box);
        ionic_term.energy_ha = ionic->total_energy();
        for (int v = 0; v < 6; ++v) {
            ionic_term.virial_ha[3 * aa[v] + bb[v]] = ionic->virial_ha()[v];
            ionic_term.virial_ha[3 * bb[v] + aa[v]] = ionic->virial_ha()[v];
        }
        for (const auto& F : ionic->forces_bohr())
            for (int a = 0; a < 3; ++a)
                ionic_force.push_back(F[a]);
        atom_species.assign(ions.atom_species.begin(), ions.atom_species.end());
    }
    // Local pseudopotential radial table and reciprocal vectors of the
    // density sphere; the structure factor only for stress.
    void tabulate_local(const host::PWIons& ions,
                        const host::GVectorList& density_modes) {
        const auto local_extent = ions.species.size() * std::size_t(ng0);
        local_value.resize(local_extent);
        if (need_stress) {
            local_slope.resize(local_extent);
            structure.resize(local_extent);
        }
        for (std::size_t kind = 0; kind < ions.species.size(); ++kind) {
            host::LocalFourierTable local(*ions.species[kind], ions.vol_bohr,
                                          need_stress);
            for (int i = 0; i < ng0; ++i) {
                const auto jet = local(density_modes.g[i].norm());
                const auto j = kind * ng0 + i;
                local_value[j] = jet.value;
                if (need_stress)
                    local_slope[j] = jet.slope;
            }
        }
        core = !ions.core.empty();
        if (core && need_force)
            for (const auto& row : ions.core.form_factors())
                core_value.insert(core_value.end(), row.begin(), row.end());
        if (core && need_stress)
            for (const auto& slope : ions.core.slope_over_g())
                core_slope.push_back({slope.real(), slope.imag()});
        for (int i = 0; i < ng0; ++i) {
            const auto& g = density_modes.g[i];
            for (int a = 0; a < 3; ++a)
                G[a].push_back(g[a]);
            if (need_stress)
                for (int atom = 0; atom < natoms; ++atom) {
                    const auto phase = -g.dot(ions.positions[atom]);
                    auto& S =
                        structure[std::size_t(atom_species[atom]) * ng0 + i];
                    S.x += std::cos(phase);
                    S.y += std::sin(phase);
                }
        }
    }
    // KB projector radial tables per k-point sphere and the projector
    // columns; returns the projector count per G mode.
    std::size_t tabulate_projectors(const host::PWIons& ions,
                                    const host::PWKMesh& mesh) {
        std::size_t radial_count = 0;
        for (const auto& nc : ions.species) {
            projector_species.push_back(
                {radial_count, couplings.size(), nc->n_proj()});
            radial_count += nc->n_proj();
            couplings.insert(couplings.end(), nc->d_ij.begin(), nc->d_ij.end());
        }
        // One table per projector serves every k-point: R_l depends on
        // |G + k| only.
        using ProjectorTable =
            host::RadialTable<std::function<host::ProjectorRadialJet(AccReal)>>;
        std::vector<ProjectorTable> projector_tables;
        for (const auto& nc : ions.species)
            for (int j = 0; j < nc->n_proj(); ++j)
                projector_tables.emplace_back(
                    [nc = nc.get(), j](AccReal radius) {
                        return host::nc_projector_radial_jet(*nc, j, radius);
                    });
        for (const auto& modes : mesh.gv_k) {
            for (const auto& mode : modes.g)
                for (int axis = 0; axis < 3; ++axis)
                    q[axis].push_back((mode + modes.kvec)[axis]);
            std::size_t table = 0;
            for (const auto& nc : ions.species)
                for (int j = 0; j < nc->n_proj(); ++j) {
                    auto& radial = projector_tables[table++];
                    for (const auto& mode : modes.g) {
                        const auto jet = radial((mode + modes.kvec).norm());
                        R.push_back(jet.value);
                        if (need_stress)
                            slope.push_back(jet.slope_over_q);
                    }
                }
        }
        for (int atom = 0; atom < natoms; ++atom) {
            const int kind = atom_species[atom];
            const auto& nc = *ions.species[kind];
            for (int l = 0; l <= nc.l_max; ++l) {
                int size = 0;
                for (const auto& pr : nc.kb)
                    if (pr.l == l)
                        ++size;
                for (int m = 0; m < 2 * l + 1; ++m) {
                    const int first = columns.size();
                    for (int j = 0; j < nc.n_proj(); ++j)
                        if (nc.kb[j].l == l)
                            columns.push_back(
                                {atom, l, m, j, first, size, kind});
                }
            }
        }
        return radial_count;
    }
    // FFT plans, cuBLAS handle, device views and scratch of the requested
    // derivatives; one fence at the end of setup.
    void allocate_device(const host::GVectorList& density_modes,
                         const host::PWKMesh& mesh, std::size_t radial_count,
                         std::size_t species, AccReal vol_bohr) {
        base = std::make_unique<dev::FFTPlan3D>(
            density_modes.nx, density_modes.ny, density_modes.nz, stream);
        if (need_stress) {
            const bool gga = cpu::xc::is_gga(functional);
            const auto extent = [&](int size) {
                return host::xc_quadrature_dimension(size, gga, density_modes);
            };
            quad = std::make_unique<dev::FFTPlan3D>(
                extent(density_modes.nx), extent(density_modes.ny),
                extent(density_modes.nz), stream);
        }
        blas_check(cublasCreate(&blas));
        blas_check(cublasSetStream(blas, stream));
        blas_check(cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_HOST));
        // Projector GEMMs must not capture cuBLAS allocator nodes inside
        // the derivative IF body. Use the same setup budget as Davidson.
        constexpr std::size_t work_bytes = 4 * 1024 * 1024;
        blas_check(cublasSetWorkspace(blas, allocate<unsigned char>(work_bytes),
                                      work_bytes));
        Gview = {upload(G[0]), upload(G[1]), upload(G[2]), ng0};
        const dev::FrozenReciprocalView qview{upload(q[0]), upload(q[1]),
                                              upload(q[2]),
                                              mesh.gv_k.front().count()};
        local = {upload(local_value), upload(local_slope), upload(structure),
                 int(species)};
        d_core_value = upload(core_value);
        d_core_slope = upload(core_slope);
        const dev::FrozenNonlocalDeviceGeometry nonlocal{
            qview,
            upload(R),
            upload(slope),
            upload(couplings),
            upload(positions),
            upload(columns),
            upload(projector_species),
            int(projector_species.size()),
            int(columns.size()),
            4 * M_PI / std::sqrt(vol_bohr)};
        std::size_t offset = 0;
        for (const auto& modes : mesh.gv_k) {
            auto geometry = nonlocal;
            geometry.q = {qview.x + offset, qview.y + offset, qview.z + offset,
                          modes.count()};
            if (geometry.R)
                geometry.R += offset * radial_count;
            if (geometry.slope_over_q)
                geometry.slope_over_q += offset * radial_count;
            geometries.push_back(geometry);
            offset += modes.count();
        }
        const auto bc = std::size_t(columns.size()) * packed_bands;
        nl_scratch = {
            allocate<cufftDoubleComplex>(std::size_t(ng) * columns.size()),
            allocate<cufftDoubleComplex>(bc), allocate<cufftDoubleComplex>(bc),
            allocate<cufftDoubleComplex>(need_force ? 3 * bc : bc)};
        dh = upload(density_modes.h);
        dk = upload(density_modes.k);
        dl = upload(density_modes.l);
        df = allocate<double>(std::size_t(packed_bands) * weights.size());
        if (need_force) {
            d_atom_species = upload(atom_species);
            d_ionic_force = upload(ionic_force);
        }
        {
            dC = allocate<cufftDoubleComplex>(offsets.back());
            d_weights = upload(weights);
            if (polarized)
                d_offsets = upload(offsets);
            panel_status = allocate<FinalBandStatus>(1);
            residual_work =
                allocate<cufftDoubleComplex>(std::size_t(ng) * bands);
            device_norms = allocate<double>(2 * bands);
            rho_acc = allocate<double>(base->nr());
        }
        rho_orb = allocate<cufftDoubleComplex>(ng0);
        rho_ref = allocate<cufftDoubleComplex>(ng0);
        if (polarized) {
            for (int channel = 0; channel < 2; ++channel) {
                rho_ref_spin[channel] = allocate<cufftDoubleComplex>(ng0);
                rho_orb_spin[channel] = allocate<cufftDoubleComplex>(ng0);
            }
        }
        half = allocate<cufftDoubleComplex>(base->nc());
        d_spectrum = allocate<double>(packed_bands * weights.size());
        // Certificate, statuses, charge, domain and forces share one packet
        // so retrieve() reads them back with a single pinned copy.
        packet_bytes =
            sizeof(DerivativePacket)
            + (need_force ? force_values.size() * sizeof(double) : 0);
        device_packet = reinterpret_cast<DerivativePacket*>(
            allocate<unsigned char>(packet_bytes));
        ATV_CUDA_CHECK(cudaMallocHost(&host_packet, packet_bytes));
        ATV_CUDA_CHECK(cudaMemsetAsync(device_packet, 0, packet_bytes, stream));
        device_certificate = &device_packet->certificate;
        device_spin_charge = &device_packet->charge;
        device_domain = &device_packet->domain;
        if (need_force)
            forces = reinterpret_cast<double*>(device_packet + 1);
        if (need_stress) {
            terms = allocate<dev::FrozenOperatorVirial>(7);
            ATV_CUDA_CHECK(cudaMemcpyAsync(terms + 5, &ionic_term,
                                           sizeof(dev::FrozenOperatorVirial),
                                           cudaMemcpyHostToDevice, stream));
            if (polarized) {
                for (int channel = 0; channel < 2; ++channel) {
                    spin_xc.scaled_density[channel] =
                        allocate<cufftDoubleComplex>(ng0);
                    spin_xc.rho[channel] = allocate<double>(quad->nr());
                    spin_xc.v[channel] = allocate<double>(quad->nr());
                }
                spin_xc.half = allocate<cufftDoubleComplex>(quad->nc());
                spin_xc.epsilon = allocate<double>(quad->nr());
                spin_xc.energy = allocate<double>(1);
                spin_xc.energy_partials = allocate<double>(256);
                spin_xc.virial_partials =
                    allocate<double>(6 * virial_blocks(quad->nr()));
                spin_xc.output = terms + 4;
                if (cpu::xc::is_gga(functional)) {
                    spin_xc.derivative = allocate<cufftDoubleComplex>(ng0);
                    for (int channel = 0; channel < 2; ++channel)
                        for (int axis = 0; axis < 3; ++axis) {
                            spin_xc.raw_gradient[channel][axis] =
                                allocate<double>(quad->nr());
                            spin_xc.flux[channel][axis] =
                                allocate<double>(quad->nr());
                        }
                }
            } else {
                xc = {allocate<cufftDoubleComplex>(ng0),
                      allocate<cufftDoubleComplex>(quad->nc()),
                      allocate<double>(quad->nr()),
                      allocate<double>(quad->nr()),
                      allocate<double>(quad->nr()),
                      allocate<double>(1),
                      allocate<double>(256),
                      allocate<double>((cpu::xc::is_gga(functional) ? 6 : 1)
                                       * virial_blocks(quad->nr())),
                      terms + 4};
                if (cpu::xc::is_gga(functional)) {
                    gga = {xc.scaled_density,
                           allocate<cufftDoubleComplex>(ng0),
                           xc.half,
                           xc.rho,
                           xc.v,
                           xc.epsilon,
                           {},
                           {},
                           xc.energy,
                           xc.energy_partials,
                           xc.virial_partials,
                           xc.output};
                    for (int d = 0; d < 3; ++d) {
                        gga.raw_gradient[d] = allocate<double>(quad->nr());
                        gga.flux[d] = allocate<double>(quad->nr());
                    }
                }
            }
        }
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    Impl(const cpu::Frame& f, const host::PWIons& ions,
         const host::GVectorList& density_modes, const host::PWKMesh& mesh,
         int nb, cpu::xc::XCType type, electronic::Smearing kind, double width,
         std::optional<CollinearSpin> spin, cudaStream_t s, bool want_force,
         bool want_stress, double band_target)
        : frame(f), volume_bohr(ions.vol_bohr), n_elec(ions.n_elec), stream(s),
          bands(nb), ng(0), ng0(density_modes.count()), natoms(f.nlocal()),
          polarized(spin.has_value()),
          fixed_spin(spin ? spin->fixed : std::nullopt), functional(type),
          filling(kind), width_ha(width), need_force(want_force),
          need_stress(want_stress), band_tolerance(band_target) {
        try {
            weights = mesh.kg.weights;
            require(!weights.empty() && weights.size() == mesh.gv_k.size(),
                    "frozen k-point shape");
            for (const auto& modes : mesh.gv_k) {
                require(modes.count() >= bands, "undersized frozen sphere");
                ng = std::max(ng, modes.count());
            }
            const bool mp1 = filling == electronic::Smearing::methfessel_paxton;
            const bool monotone = filling == electronic::Smearing::fermi_dirac
                                  || filling == electronic::Smearing::gaussian;
            const bool filling_valid =
                fixed_spin
                    ? (filling == electronic::Smearing::none
                       && fixed_spin->alpha > 0 && fixed_spin->beta >= 0
                       && fixed_spin->alpha <= bands
                       && fixed_spin->beta <= bands
                       && static_cast<long long>(fixed_spin->alpha)
                                  + fixed_spin->beta
                              == ions.n_elec)
                    : (filling == electronic::Smearing::none
                           ? !polarized && ions.n_elec == 2LL * bands
                           : ((monotone || mp1) && ions.n_elec > 0
                              && ions.n_elec <= 2LL * bands
                              && std::isfinite(width_ha) && width_ha > 0));
            require((functional == cpu::xc::XCType::LSDA
                     || functional == cpu::xc::XCType::PZ81
                     || cpu::xc::has_pbe_correlation(functional))
                        && stream && bands > 0
                        && (weights.size() > 1
                            || (weights.size() == 1
                                && mesh.gv_k.front().kvec.norm_squared() == 0))
                        && ng0 > 0 && filling_valid,
                    "frozen functional admission");
            require(!polarized || bands <= std::numeric_limits<int>::max() / 2,
                    "packed spin band-count overflow");
            packed_bands = polarized ? 2 * bands : bands;
            require(weights.size() <= std::size_t(
                        std::numeric_limits<int>::max() / packed_bands),
                    "packed spectrum overflow");
            require(std::size_t(packed_bands) * weights.size()
                        <= std::numeric_limits<std::size_t>::max()
                               / std::size_t(ng) / sizeof(cufftDoubleComplex),
                    "packed coefficient extent overflow");
            offsets.push_back(0);
            for (const auto& modes : mesh.gv_k)
                offsets.push_back(offsets.back()
                                  + std::size_t(modes.count()) * packed_bands);
            value.spin_channels = polarized ? 2 : 1;
            if (polarized) {
                for (int i = 0; i < ng0; ++i)
                    if (density_modes.h[i] == 0 && density_modes.k[i] == 0
                        && density_modes.l[i] == 0) {
                        require(zero_index < 0, "duplicate density zero mode");
                        zero_index = i;
                    }
                require(zero_index >= 0, "missing density zero mode");
            }
            value.forces_requested = need_force;
            value.stress_requested = need_stress;
            if (need_force)
                force_values.resize(3 * natoms);
            prepare_ionic(f, ions);
            tabulate_local(ions, density_modes);
            const auto radial_count = tabulate_projectors(ions, mesh);
            allocate_device(density_modes, mesh, radial_count,
                            ions.species.size(), ions.vol_bohr);
            value.explicit_device_bytes = bytes;
        } catch (...) {
            release();
            throw;
        }
    }
    ~Impl() { release(); }
    // Keep the accepted SCF density and energy intact. Pack the ragged
    // coefficient panels by k, with both spin channels contiguous per k.
    void
    final_orbital_density(DeviceDensity& den, DeviceBandSolver& solver,
                          const std::optional<SpinDensityDeviceView>& view) {
        value.auxiliary_electron_count = n_elec;
        const int points = static_cast<int>(weights.size());
        const cufftDoubleComplex* previous = nullptr;
        int previous_rows = 0;
        if (!resident)
            den.hartree();
        if (polarized) {
            for (int channel = 0; channel < 2; ++channel)
                ATV_CUDA_CHECK(
                    cudaMemcpyAsync(rho_ref_spin[channel], view->rho[channel],
                                    ng0 * sizeof(cufftDoubleComplex),
                                    cudaMemcpyDeviceToDevice, stream));
            if (!resident)
                den.exchange_correlation_spin();
        } else if (!resident) {
            den.exchange_correlation();
            den.assemble_veff();
        }
        for (int channel = 0; channel < value.spin_channels; ++channel) {
            if (polarized)
                den.assemble_veff_spin(channel);
            auto* total = device_packet->bands + channel;
            for (int k = 0; k < points; ++k) {
                solver.bind_kpoint(k);
                const int rows = geometries[k].q.count;
                solver.enqueue_final_bands(
                    {rows,
                     bands,
                     dC + offsets[k] + std::size_t(channel) * rows * bands,
                     residual_work,
                     device_norms,
                     {},
                     k},
                    d_spectrum + (channel * points + k) * bands,
                    k ? panel_status : total, band_tolerance,
                    !polarized && filling != electronic::Smearing::none
                        ? solver.cached_ritz(k, 0)
                        : (previous_rows == rows
                                   && filling
                                          == electronic::Smearing::
                                              methfessel_paxton
                               ? previous
                               : nullptr));
                previous_rows = rows;
                previous =
                    dC + offsets[k] + std::size_t(channel) * rows * bands;
                if (k)
                    merge_status<<<1, 1, 0, stream>>>(total, panel_status);
            }
        }
        DeviceBandSolver::fill_fermi(
            d_spectrum, df, &device_packet->filling, bands, value.spin_channels,
            n_elec, width_ha, stream, filling, points, d_weights,
            fixed_spin ? fixed_spin->alpha : 0);
        solver.bind_grids(rho_acc, den.effective_potential());
        try {
            for (int channel = 0; channel < value.spin_channels; ++channel) {
                ATV_CUDA_CHECK(cudaMemsetAsync(
                    rho_acc, 0, base->nr() * sizeof(double), stream));
                for (int k = 0; k < points; ++k) {
                    solver.bind_kpoint(k);
                    solver.accumulate_device_density(
                        dC + offsets[k]
                            + std::size_t(channel) * geometries[k].q.count
                                  * bands,
                        df + k * packed_bands + channel * bands, volume_bohr);
                }
                base->r2c(rho_acc, half);
                gather_halfcomplex_to_g(
                    half, dh, dk, dl, ng0,
                    polarized ? rho_orb_spin[channel] : rho_orb, base->nx(),
                    base->ny(), base->nz(), 1. / base->nr(), stream);
            }
        } catch (...) {
            solver.bind_grids(den.density_accumulator(),
                              den.effective_potential());
            throw;
        }
        solver.bind_grids(den.density_accumulator(), den.effective_potential());
        if (polarized) {
            sum_spin_density<<<(ng0 + block - 1) / block, block, 0, stream>>>(
                rho_orb_spin[0], rho_orb_spin[1], rho_orb, ng0);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
    }
    // Spin reference and charge certificates plus the orbital XC domain,
    // enqueued into the packet; retrieve() reads them after its one fence.
    void enqueue_spin_certificates(const SpinDensityDeviceView& view) {
        certify_spin_reference<<<(ng0 + block - 1) / block, block, 0, stream>>>(
            rho_ref_spin[0], rho_ref_spin[1], view.rho[0], view.rho[1], ng0,
            device_certificate);
        ATV_CUDA_CHECK(cudaGetLastError());
        reset_charge<<<1, 1, 0, stream>>>(rho_orb_spin[0], rho_orb_spin[1],
                                          zero_index, volume_bohr,
                                          device_spin_charge);
        spin_charge_packet<<<dim3(grid_size(ng), weights.size() * packed_bands),
                             block, 0, stream>>>(
            dC, df, d_offsets, d_weights, bands, fixed_spin.has_value(),
            filling == electronic::Smearing::methfessel_paxton,
            fixed_spin.value_or(FixedSpinOccupations{}), device_spin_charge);
        ATV_CUDA_CHECK(cudaGetLastError());
        if (need_stress) {
            FrozenSpinDomainInput domain{
                {spin_xc.rho[0], spin_xc.rho[1]},
                {},
                quad->nr(),
                cpu::xc::has_pbe_correlation(functional),
                filling == electronic::Smearing::methfessel_paxton};
            for (int channel = 0; channel < 2; ++channel)
                for (int d = 0; d < 3; ++d)
                    domain.gradient[channel][d] =
                        spin_xc.raw_gradient[channel][d];
            classify_frozen_spin_domain(domain, device_domain, stream);
        }
    }
    // Host check of the fenced spin charge packet: occupations, orbital and
    // density integrals agree per channel; fixed filling also matches its
    // exact band-index prefix and counts.
    void check_spin_charge() {
        const auto& host_spin_charge = host_packet->charge;
        require(host_spin_charge.finite
                    && (!fixed_spin || host_spin_charge.prefix_exact)
                    && std::abs(host_spin_charge.f_count[0]
                                + host_spin_charge.f_count[1] - n_elec)
                           < 1e-8,
                "spin occupation/charge certificate failed");
        for (int channel = 0; channel < 2; ++channel) {
            const double expected =
                fixed_spin ? (channel ? fixed_spin->beta : fixed_spin->alpha)
                           : host_spin_charge.f_count[channel];
            require(
                std::abs(host_spin_charge.f_count[channel] - expected) < 1e-8
                    && std::abs(host_spin_charge.orbital_charge[channel]
                                - expected)
                           < 1e-8
                    && std::abs(host_spin_charge.rho_charge[channel] - expected)
                           < 1e-8,
                "spin electron counts do not match physical occupations");
            value.spin_device_f_count[channel] =
                host_spin_charge.f_count[channel];
            value.spin_orbital_electrons[channel] =
                host_spin_charge.orbital_charge[channel];
            value.spin_rho_G0_electrons[channel] =
                host_spin_charge.rho_charge[channel];
        }
        value.fixed_spin_prefix_exact = fixed_spin.has_value();
    }
    // Force and virial terms of the final orbital ensemble, all enqueued on
    // the stream: local, nonlocal per k-point, kinetic, Hartree and XC.
    // NLCC: XC of the orbital density plus the core (QE force_cc,
    // stres_cc) feeds the core force, the XC virial and the core strain term.
    void enqueue_derivatives(DeviceDensity& den) {
        if (need_stress)
            ATV_CUDA_CHECK(cudaMemsetAsync(
                terms, 0, 5 * sizeof(FrozenOperatorVirial), stream));
        DeviceDensity::CoreXc fields{
            {polarized ? rho_orb_spin[0] : rho_orb, rho_orb_spin[1]}, nullptr};
        if (core) {
            require(den.has_core(), "NLCC density object without a core");
            fields = den.core_exchange_correlation(
                fields.density[0], polarized ? fields.density[1] : nullptr);
        }
        if (need_force) {
            ATV_CUDA_CHECK(cudaMemsetAsync(
                forces, 0, force_values.size() * sizeof(double), stream));
            accumulate_local_forces_device(
                rho_orb, Gview.x, Gview.y, Gview.z, local.value,
                geometries.front().positions, d_atom_species, ng0, natoms,
                volume_bohr, forces, stream);
            if (core)
                accumulate_local_forces_device(
                    fields.potential, Gview.x, Gview.y, Gview.z, d_core_value,
                    geometries.front().positions, d_atom_species, ng0, natoms,
                    volume_bohr, forces, stream);
        }
        for (std::size_t point = 0;
             (need_force || need_stress) && point < weights.size(); ++point) {
            const auto& geometry = geometries[point];
            const FrozenBandDeviceView state{dC + offsets[point],
                                             df + point * packed_bands,
                                             packed_bands, 1.};
            project_frozen_nonlocal(geometry, state, nl_scratch, blas, stream);
            add_projected_nonlocal_derivatives(
                geometry, state, nl_scratch, blas,
                need_stress ? terms + 3 : nullptr,
                need_force ? forces : nullptr, stream);
            if (need_stress)
                kinetic_frozen_virial(geometry.q, state, terms, stream);
        }
        if (need_force) {
            add_ionic<<<(3 * natoms + block - 1) / block, block, 0, stream>>>(
                forces, d_ionic_force, natoms);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        if (need_stress) {
            hartree_frozen_virial(Gview, rho_orb, volume_bohr, terms + 1,
                                  stream);
            local_potential_frozen_virial(Gview, rho_orb, volume_bohr, local,
                                          terms + 2, stream);
            if (polarized)
                evaluate_spin_frozen_virial(
                    functional, *quad, dh, dk, dl, Gview.x, Gview.y, Gview.z,
                    ng0, fields.density[0], fields.density[1], 1, volume_bohr,
                    spin_xc, stream,
                    filling == electronic::Smearing::methfessel_paxton);
            else if (cpu::xc::is_gga(functional))
                evaluate_pbe_frozen_virial(
                    functional, *quad, dh, dk, dl, Gview.x, Gview.y, Gview.z,
                    ng0, fields.density[0], 1, volume_bohr, gga, stream);
            else
                evaluate_lsda_frozen_virial(functional, *quad, dh, dk, dl, ng0,
                                            fields.density[0], 1, volume_bohr,
                                            xc, stream);
            if (core)
                core_charge_frozen_virial(Gview, fields.potential, d_core_slope,
                                          volume_bohr, terms + 4, stream);
            sum_terms<<<1, 32, 0, stream>>>(terms);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
    }
    void enqueue(DeviceDensity& den, DeviceBandSolver& solver,
                 const cpu::pw::PWResult& reference, cuda::Frame* target) {
        require(phase == Phase::ready, "derivative workspace already consumed");
        const double physical_energy_ev =
            reference.energy * cpu::pw::qe_units::rydberg_to_ev;
        require(std::isfinite(physical_energy_ev)
                    && std::isfinite(reference.energy_ha),
                "nonfinite physical reference energy");
        constexpr double conversion = units::kHartreePerBohrInEvPerAngstrom;
        const double volume = frame.box.volume();
        require(std::isfinite(conversion) && std::isfinite(volume)
                    && volume > 0,
                "invalid publication units/volume");
        require(solver.stream() == stream && den.stream() == stream,
                "derivative stream mismatch");
        ATV_CUDA_CHECK(cudaMemcpyAsync(rho_ref, den.device_rho_G(),
                                       ng0 * sizeof(cufftDoubleComplex),
                                       cudaMemcpyDeviceToDevice, stream));
        std::optional<SpinDensityDeviceView> spin_view;
        require(den.spin_polarized() == polarized,
                "density spin shape does not match frozen state");
        if (polarized) {
            spin_view = den.spin_density_device_view();
            require(spin_view->count == ng0 && spin_view->stream == stream,
                    "spin density view shape/stream mismatch");
        }
        final_orbital_density(den, solver, spin_view);
        enqueue_derivatives(den);
        if (den.ts)
            den.ts->add_derivatives(need_force ? forces : nullptr,
                                    need_stress ? terms[6].virial_ha : nullptr);
        certify_frozen_derivatives(terms, forces, rho_ref, den.device_rho_G(),
                                   rho_orb, ng0, natoms, need_force,
                                   need_stress, device_certificate, conversion,
                                   units::kHartreeInEv, volume, stream);
        if (polarized)
            enqueue_spin_certificates(*spin_view);
        // Device qualification gates publication; one pinned readback of the
        // whole packet (and the forces when the host asked for them) is the
        // only fence of the analytic branch.
        qualify_candidate<<<1, 1, 0, stream>>>(
            device_packet, polarized, fixed_spin.has_value(),
            fixed_spin.value_or(FixedSpinOccupations{}), n_elec,
            need_stress ? terms : nullptr, units::kHartreeInEv, volume);
        ATV_CUDA_CHECK(cudaGetLastError());
        if (target) {
            publish_candidate<<<(natoms + block - 1) / block, block, 0,
                                stream>>>(
                *target, forces, terms, natoms, need_force, need_stress,
                conversion, physical_energy_ev, units::kHartreeInEv,
                &device_packet->approved,
                resident ? &device_packet->scf : nullptr);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        if (resident)
            solver.launch_fermi();
        phase = Phase::submitted;
    }

    FrozenFinishResult retrieve(std::vector<std::array<double, 3>>* force_out,
                                std::array<double, 6>* stress_out) {
        require(phase == Phase::submitted, "no pending derivative packet");
        require((!force_out || need_force) && (!stress_out || need_stress),
                "requested derivative was not computed");
        constexpr double conversion = units::kHartreePerBohrInEvPerAngstrom;
        ATV_CUDA_CHECK(
            cudaMemcpyAsync(host_packet, device_packet,
                            force_out ? packet_bytes : sizeof(DerivativePacket),
                            cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        phase = Phase::retrieved;
        const auto& host_certificate = host_packet->certificate;
        const auto& host_domain = host_packet->domain;
        require(host_packet->scf.failure != FermiState::unconverged_stress,
                "PW stress: unconverged reference SCF");
        require(!host_packet->scf.failure, "PW SCF failed");
        require(host_certificate.finite && host_certificate.reference_unchanged
                    && std::isfinite(host_certificate.density_mismatch_squared),
                "accepted density/reference certificate failed");
        {
            value.auxiliary = host_packet->bands[0];
            if (polarized) {
                for (int channel = 0; channel < 2; ++channel) {
                    const auto& status = host_packet->bands[channel];
                    value.spin_auxiliary[channel] = status;
                    value.auxiliary.complete &= status.complete;
                    value.auxiliary.max_residual_ha =
                        std::max(value.auxiliary.max_residual_ha,
                                 status.max_residual_ha);
                    value.auxiliary.max_normalization_error =
                        std::max(value.auxiliary.max_normalization_error,
                                 status.max_normalization_error);
                }
            }
            if (!value.auxiliary.complete) {
                char why[160];
                std::snprintf(why, sizeof why,
                              "auxiliary final eigenstate residual incomplete: "
                              "max residual %.3e Ha (certified at %.3e Ha), "
                              "normalization error %.3e",
                              value.auxiliary.max_residual_ha, band_tolerance,
                              value.auxiliary.max_normalization_error);
                throw std::runtime_error(why);
            }
            if (filling != electronic::Smearing::none) {
                require(!host_packet->filling.failure,
                        "invalid final Fermi filling");
                value.auxiliary_mu_ha = host_packet->filling.mu;
                value.auxiliary_entropy =
                    -host_packet->filling.entropy_energy / width_ha;
                value.auxiliary_electron_count = host_packet->filling.charge;
            }
        }
        if (polarized) {
            check_spin_charge();
            if (need_stress) {
                value.spin_domain = host_domain;
                value.spin_domain_evaluated = true;
                require(host_domain.finite, "nonfinite orbital spin XC domain");
                if (host_domain.violations) {
                    unsupported_domain = true;
                    return FrozenFinishResult::unsupported_domain;
                }
            }
        }
        require(host_packet->approved,
                "derivative finite/antisymmetry/reference certificate failed");
        value.certificate = host_certificate;
        if (force_out) {
            std::vector<std::array<double, 3>> forces_ev(natoms);
            const auto* packed =
                reinterpret_cast<const double*>(host_packet + 1);
            for (int atom = 0; atom < natoms; ++atom)
                for (int axis = 0; axis < 3; ++axis)
                    forces_ev[atom][axis] =
                        packed[3 * atom + axis] * conversion;
            *force_out = std::move(forces_ev);
        }
        if (stress_out)
            std::copy_n(host_packet->stress_ev_ang3, 6, stress_out->begin());
        value.computed = true;
        value.published = true;
        return FrozenFinishResult::complete;
    }
    void commit_fallback(DeviceDensity& den, const cpu::pw::PWResult& reference,
                         const std::vector<std::array<double, 3>>& force_ev,
                         const std::array<double, 6>& sigma,
                         cuda::Frame* target) {
        require(phase == Phase::retrieved && unsupported_domain
                    && !value.computed && !value.published,
                "fallback requires finite unsupported uncommitted candidate");
        require(den.stream() == stream, "fallback borrowed stream mismatch");
        const double energy_ev =
            reference.energy * cpu::pw::qe_units::rydberg_to_ev;
        const double conversion = units::kHartreePerBohrInEvPerAngstrom;
        const double volume = frame.box.volume();
        require(std::isfinite(energy_ev) && std::isfinite(reference.energy_ha)
                    && std::isfinite(volume) && volume > 0
                    && std::isfinite(conversion),
                "nonfinite fallback physical reference/units");
        require(!need_force
                    || force_ev.size() == static_cast<std::size_t>(natoms),
                "fallback force candidate shape");
        if (need_force)
            for (int i = 0; i < natoms; ++i)
                for (int a = 0; a < 3; ++a) {
                    require(std::isfinite(force_ev[i][a]),
                            "nonfinite fallback force");
                    force_values[3 * i + a] = force_ev[i][a] / conversion;
                    require(std::isfinite(force_values[3 * i + a]),
                            "nonfinite fallback converted force");
                }
        host_total = {};
        if (need_stress)
            for (int lane = 0; lane < 6; ++lane) {
                const double extensive = sigma[lane] * volume;
                const double w = extensive / units::kHartreeInEv;
                require(std::isfinite(sigma[lane]) && std::isfinite(extensive)
                            && std::isfinite(w),
                        "nonfinite fallback stress/virial conversion");
                host_total.virial_ha[3 * aa[lane] + bb[lane]] = w;
                host_total.virial_ha[3 * bb[lane] + aa[lane]] = w;
            }
        // Upload sources and certificate destination are owner members, alive
        // through the normal fence and release()'s exceptional drain.
        if (need_force)
            ATV_CUDA_CHECK(cudaMemcpyAsync(forces, force_values.data(),
                                           3 * natoms * sizeof(double),
                                           cudaMemcpyHostToDevice, stream));
        if (need_stress)
            ATV_CUDA_CHECK(cudaMemcpyAsync(terms + 6, &host_total,
                                           sizeof(host_total),
                                           cudaMemcpyHostToDevice, stream));
        certify_frozen_derivatives(terms, forces, rho_ref, den.device_rho_G(),
                                   rho_orb, ng0, natoms, need_force,
                                   need_stress, device_certificate, conversion,
                                   units::kHartreeInEv, volume, stream);
        const auto current = den.spin_density_device_view();
        require(current.count == ng0 && current.stream == stream,
                "fallback accepted spin view shape/stream mismatch");
        certify_spin_reference<<<(ng0 + block - 1) / block, block, 0, stream>>>(
            rho_ref_spin[0], rho_ref_spin[1], current.rho[0], current.rho[1],
            ng0, device_certificate);
        ATV_CUDA_CHECK(cudaGetLastError());
        auto& host_certificate = host_packet->certificate;
        ATV_CUDA_CHECK(cudaMemcpyAsync(&host_certificate, device_certificate,
                                       sizeof(host_certificate),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        // The symmetric nine lanes above are reconstructed from legacy six
        // sigma, not qualification of a native nine-component derivative.
        require(host_certificate.finite && host_certificate.reference_unchanged
                    && std::isfinite(host_certificate.density_mismatch_squared),
                "fallback finite/reference certificate failed");
        if (target) {
            publish_candidate<<<(natoms + block - 1) / block, block, 0,
                                stream>>>(*target, forces, terms, natoms,
                                          need_force, need_stress, conversion,
                                          energy_ev, units::kHartreeInEv);
            ATV_CUDA_CHECK(cudaGetLastError());
            ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        value.certificate = host_certificate;
        value.computed = true;
        value.published = true;
        value.legacy_fallback = true;
    }
};
FrozenFunctionalWorkspace::FrozenFunctionalWorkspace(
    const cpu::Frame& f, const host::PWIons& ions,
    const host::GVectorList& density_modes, const host::PWKMesh& mesh, int b,
    cpu::xc::XCType type, electronic::Smearing kind, double width,
    std::optional<CollinearSpin> spin, cudaStream_t stream, bool force,
    bool stress, double band_tolerance)
    : impl_(std::make_unique<Impl>(f, ions, density_modes, mesh, b, type, kind,
                                   width, spin, stream, force, stress,
                                   band_tolerance)) {}
FrozenFunctionalWorkspace::~FrozenFunctionalWorkspace() = default;
FermiState* FrozenFunctionalWorkspace::scf_destination() {
    impl_->resident = true;
    return &impl_->device_packet->scf;
}
FermiState FrozenFunctionalWorkspace::scf_result() const {
    require(impl_->resident && impl_->phase == Impl::Phase::retrieved,
            "resident SCF result has not been retrieved");
    return impl_->host_packet->scf;
}
void FrozenFunctionalWorkspace::enqueue(DeviceDensity& den,
                                        DeviceBandSolver& solver,
                                        const cpu::pw::PWResult& r,
                                        cuda::Frame* target) {
    impl_->enqueue(den, solver, r, target);
}
FrozenFinishResult
FrozenFunctionalWorkspace::retrieve(std::vector<std::array<double, 3>>* f,
                                    std::array<double, 6>* w) {
    return impl_->retrieve(f, w);
}
void FrozenFunctionalWorkspace::commit_fallback(
    DeviceDensity& den, const cpu::pw::PWResult& result,
    const std::vector<std::array<double, 3>>& force,
    const std::array<double, 6>& sigma, cuda::Frame* target) {
    impl_->commit_fallback(den, result, force, sigma, target);
}
FrozenCandidateView FrozenFunctionalWorkspace::candidate() const {
    require(impl_->weights.size() == 1 && impl_->value.computed
                && !impl_->value.legacy_fallback,
            "native candidate is not certified");
    FrozenCandidateView view{{impl_->dC, impl_->df, impl_->packed_bands, 1},
                             impl_->rho_ref,
                             impl_->rho_orb,
                             impl_->terms,
                             impl_->forces,
                             impl_->value};
    view.reference_spin_density = {impl_->rho_ref_spin[0],
                                   impl_->rho_ref_spin[1]};
    view.orbital_spin_density = {impl_->rho_orb_spin[0],
                                 impl_->rho_orb_spin[1]};
    view.fixed_spin = impl_->fixed_spin;
    view.live_bands = impl_->bands;
    return view;
}
} // namespace ATV::cuda::pw::internal
