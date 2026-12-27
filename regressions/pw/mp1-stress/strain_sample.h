#pragma once
#include "atomiverse/cpu/planewave/internal/pw_final_state.h"
#include "atomiverse/cpu/planewave/internal/qe_spin_gga.h"
#include "atomiverse/cpu/planewave/internal/xc_quadrature.h"
#include "atomiverse/electronic/vwn5_endpoint.h"
#include <fftw3.h>
#include <numbers>

// Independent post-processing of a single backend's final SCF sweep.
// No diagonalization, second SCF or use of force/stress output here.
namespace ATV::cpu::pw::internal {
struct StrainSample {
    std::vector<FinalBandBlock> blocks;

    template <class Method>
    PWResult solve(Method& method, const Frame& frame) {
        method.strain_bands_ = &blocks;
        try {
            auto result = method.run(frame);
            method.strain_bands_ = nullptr;
            return result;
        } catch (...) {
            method.strain_bands_ = nullptr;
            throw;
        }
    }

    template <class Method>
    long double energy_ry(const Method& method, const Frame& frame,
                          const PWResult& result) const {
        using Complex = std::complex<long double>;
        constexpr auto pi = std::numbers::pi_v<long double>;
        PWSetup prob;
        PWWorkspace ws;
        setup_pw_problem(frame, method.potentials, method.ecut_ry,
                         method.k_mesh, prob, ws, method.fft_grid);
        const int spins = method.spin_polarized ? 2 : 1;
        if (blocks.size() != spins * prob.mesh.gv_k.size()
            || !prob.ions.core.empty()
            || method.smearing != electronic::Smearing::methfessel_paxton
            || method.mp_order != 1 || !xc::is_pbe_family(method.xc))
            throw std::runtime_error("strain control requires complete MP1 "
                                     "PBE-family bands without NLCC");
        const auto& gv = prob.gv0;
        const int nx = xc_quadrature_dimension(gv.nx, true, gv),
                  ny = xc_quadrature_dimension(gv.ny, true, gv),
                  nz = xc_quadrature_dimension(gv.nz, true, gv);
        const auto size = std::size_t(nx) * ny * nz;
        const long double volume = prob.ions.vol_bohr;
        const long double mu = result.e_fermi / 2, width = method.degauss / 2;
        auto index = [&](const GVectorList& modes, int g) {
            return ((modes.l[g] + nz) % nz * ny + (modes.k[g] + ny) % ny) * nx
                   + (modes.h[g] + nx) % nx;
        };
        std::vector<Complex> grid(size);
        auto* buffer = reinterpret_cast<fftwl_complex*>(grid.data());
        auto plan = [&](int sign) {
            std::unique_ptr<fftwl_plan_s, decltype(&fftwl_destroy_plan)> p(
                fftwl_plan_dft_3d(nz, ny, nx, buffer, buffer, sign,
                                  FFTW_ESTIMATE),
                fftwl_destroy_plan);
            if (!p)
                throw std::runtime_error("extended precision FFT plan failed");
            return p;
        };
        auto forward = plan(FFTW_FORWARD), backward = plan(FFTW_BACKWARD);
        std::vector<std::vector<long double>> rho(
            spins, std::vector<long double>(size));
        long double energy = 0, charge = 0;
        for (const auto& block : blocks) {
            const auto& modes = prob.mesh.gv_k.at(block.ik);
            const int ng = modes.count();
            if (block.coefficients.size() != block.epsilon_ha.size() * ng)
                throw std::runtime_error("incomplete strain orbitals");
            for (std::size_t b = 0; b < block.epsilon_ha.size(); ++b) {
                const auto x = (block.epsilon_ha[b] - mu) / width;
                const auto gaussian = std::exp(-x * x) / std::sqrt(pi);
                const long double weight =
                    block.k_weight * (spins == 1 ? 2 : 1);
                const auto occ = weight * (std::erfc(x) - x * gaussian) / 2;
                charge += occ;
                energy -= width * weight * gaussian * (.5L - x * x) / 2;
                long double norm = 0, one = 0;
                std::fill(grid.begin(), grid.end(), Complex{});
                for (int g = 0; g < ng; ++g) {
                    const Complex c = block.coefficients(b, g);
                    grid[index(modes, g)] = c;
                    norm += std::norm(c);
                    one += modes.ekin[g] * std::norm(c);
                }
                if (std::abs(norm - 1) > 1e-8L)
                    throw std::runtime_error("invalid strain orbital norm");
                for (const auto& atom : prob.mesh.kb_proj_k.at(block.ik))
                    for (const auto& projector : atom)
                        for (int m = 0; m <= 2 * projector.l; ++m) {
                            Complex overlap{};
                            for (int g = 0; g < ng; ++g)
                                overlap +=
                                    std::conj(Complex(projector.beta_G(m, g)))
                                    * Complex(block.coefficients(b, g));
                            one += projector.d * std::norm(overlap);
                        }
                energy += occ * one / norm;
                fftwl_execute(backward.get());
                for (std::size_t r = 0; r < size; ++r)
                    rho[block.spin][r] +=
                        occ * std::norm(grid[r]) / (volume * norm);
            }
        }
        // Project onto fixed electron number to first order (dF/dN=mu).
        if (!(std::abs(charge - prob.ions.n_elec) < 1e-8L))
            throw std::runtime_error("invalid strain occupation sum");
        energy -= mu * (charge - prob.ions.n_elec);
        std::vector<Complex> total(gv.count()), channel(gv.count());
        std::vector<std::array<double, 4>> fields(size * spins);
        for (int s = 0; s < spins; ++s) {
            for (std::size_t r = 0; r < size; ++r)
                grid[r] = rho[s][r];
            fftwl_execute(forward.get());
            for (int g = 0; g < gv.count(); ++g) {
                channel[g] =
                    grid[index(gv, g)] / static_cast<long double>(size);
                total[g] += channel[g];
            }
            for (int f = 0; f < 4; ++f) {
                std::fill(grid.begin(), grid.end(), Complex{});
                for (int g = 0; g < gv.count(); ++g)
                    grid[index(gv, g)] =
                        channel[g]
                        * (f ? Complex(0, gv.g[g][f - 1]) : Complex(1));
                fftwl_execute(backward.get());
                for (std::size_t r = 0; r < size; ++r)
                    fields[r + s * size][f] =
                        double(grid[r].real() / (spins == 1 ? 2 : 1));
            }
        }
        for (int g = 0; g < gv.count(); ++g) {
            const auto g2 = gv.g[g].norm_squared();
            energy +=
                volume
                * std::real(std::conj(total[g]) * Complex(prob.V_loc_G[g]));
            if (g2 >= 1e-16)
                energy += volume * 2 * pi * std::norm(total[g]) / g2;
        }
        // As in XCBuilder's compensated_xc_energy, retain roundoff across
        // the quadrature. Here the accumulator must exceed FP64 precision.
        long double exc = 0, compensation = 0;
        for (std::size_t r = 0; r < size; ++r) {
            const auto& a = fields[r];
            const auto& b = fields[r + (spins - 1) * size];
            if (spins == 2) {
                XcPointInput input{{a[0], b[0]},
                                   {{a[1], a[2], a[3]}, {b[1], b[2], b[3]}}};
                const auto term =
                    qe_spin_gga(input, xc::pbe_parameters(method.xc)).energy
                    - compensation;
                const auto next = exc + term;
                compensation = (next - exc) - term;
                exc = next;
                continue;
            }
            const electronic::internal::ProjectedSpinDensity density(a[0],
                                                                     b[0]);
            if (density.vacuum())
                continue;
            const auto [up, down] = density;
            double aa = 0, ab = 0, bb = 0;
            for (int d = 1; d < 4; ++d) {
                aa += a[d] * a[d];
                ab += a[d] * b[d];
                bb += b[d] * b[d];
            }
            const auto term =
                xc::evaluate_xc(method.xc, up, down, aa, ab, bb).energy_density
                - compensation;
            const auto next = exc + term;
            compensation = (next - exc) - term;
            exc = next;
        }
        return 2 * (energy + volume * exc / size + prob.ions.ew_total);
    }
};
} // namespace ATV::cpu::pw::internal
