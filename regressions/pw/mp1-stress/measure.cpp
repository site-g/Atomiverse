#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#ifdef COMPARE_CUDA
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/planewave/pw_solver.cuh"
#else
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/planewave/internal/scf_loop.h"
#include "atomiverse/cpu/planewave/pw_solver.h"
#endif
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/internal/pw_stress.h"
#include "atomiverse/cpu/planewave/qe_units.h"
#include "strain_sample.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

using namespace ATV;

namespace {
#ifdef COMPARE_CUDA
using Method = ATV::cuda::pw::PW;
using Evaluation = ATV::cuda::Evaluate;
#else
using Method = cpu::pw::PW;
using Evaluation = cpu::Evaluate;

class StressReader : public cpu::Component {
  public:
    std::string name() const override { return "mp1_stress"; }
    bool requires_system_stress() const override { return true; }
    void launch(const cpu::LaunchContext&) override {}
};

#endif

void check_shells(const cpu::Frame& frame, const Method& method,
                  double strain) {
    using namespace cpu::pw::internal;
    PWSetup setup;
    PWWorkspace workspace;
    setup_pw_problem(frame, method.potentials, method.ecut_ry, method.k_mesh,
                     setup, workspace);
    const auto labels = [](const GVectorList& modes) {
        std::set<std::array<int, 3>> result;
        for (int mode = 0; mode < modes.count(); ++mode)
            result.insert({modes.h[mode], modes.k[mode], modes.l[mode]});
        return result;
    };
    for (int row = 0; row < 3; ++row)
        for (int col = row; col < 3; ++col)
            for (double step : {-strain, strain}) {
                const auto cell = frame.box.cell();
                auto strained = cell;
                for (int axis = 0; axis < 3; ++axis) {
                    strained(row, axis) += step * cell(col, axis);
                    if (row != col)
                        strained(col, axis) += step * cell(row, axis);
                    for (int dim = 0; dim < 3; ++dim)
                        strained(dim, axis) *=
                            cpu::pw::qe_units::angstrom_to_bohr;
                }
                cpu::Box box;
                box.set_cell(strained);
                const auto density =
                    enumerate_g_vectors(box, 2 * method.ecut_ry, Vec3::zeros());
                if (density.nx != setup.gv0.nx || density.ny != setup.gv0.ny
                    || density.nz != setup.gv0.nz)
                    throw std::runtime_error("density FFT changed");
                if (labels(density) != labels(setup.gv0))
                    throw std::runtime_error("density shell changed");
                const auto reciprocal = box.recip_cell();
                for (std::size_t point = 0; point < setup.mesh.gv_k.size();
                     ++point) {
                    Vec3 shift = Vec3::zeros();
                    for (int axis = 0; axis < 3; ++axis)
                        for (int dim = 0; dim < 3; ++dim)
                            shift[axis] += reciprocal(axis, dim)
                                           * setup.mesh.kg.kpoints[point][dim];
                    const auto modes =
                        enumerate_g_vectors(box, .5 * method.ecut_ry, shift);
                    if (labels(modes) != labels(setup.mesh.gv_k[point]))
                        throw std::runtime_error("wavefunction shell changed");
                }
            }
}

void measure(const std::string& id, const std::string& mode, int rank) {
    using Model = cpu::xc::XCType;
    const std::map<std::string, Model> models = {{"lsda", Model::LSDA},
                                                 {"pbe", Model::PBE},
                                                 {"pbesol", Model::PBEsol},
                                                 {"revpbe", Model::RevPBE},
                                                 {"rpbe", Model::RPBE}};
    const bool spin = id.starts_with("h3-uks-");
    const int mesh = id.ends_with("-full") ? 2 : 1;
    const auto start = id.find('-', id.find('-') + 1) + 1;
    const bool fixed = id.find("-fixed-") != std::string::npos;
    const bool gaussian = id.find("-gaussian-") != std::string::npos;
    const bool fd = id.find("-fd-") != std::string::npos;
    const auto model = fixed || fd || gaussian
                           ? Model::PBE
                           : models.at(id.substr(start, id.rfind('-') - start));
    cpu::Frame frame(spin ? 3 : 2);
    Mat3 cell{};
    cell(0, 0) = spin ? 4.2 : 6;
    cell(1, 1) = spin ? 4 : 6;
    cell(2, 2) = spin ? 3.8 : 6;
    if (spin) {
        cell(0, 1) = .3;
        cell(0, 2) = .2;
        cell(1, 2) = .1;
    }
    if (fixed && !spin)
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                cell(i, j) = i == j ? 0. : 2.715;
    const int shift = mode == "rotate" ? 1 : 0;
    Mat3 rotated{};
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col)
            rotated(row, col) = cell((row + shift) % 3, col);
    frame.box.set_cell(rotated);
    constexpr double hydrogen[][3] = {
        {1.2, 1.1, 1}, {2.1, 1.6, 1.3}, {1.6, 2.25, 1.8}};
    constexpr double silicon[][3] = {{2, 2, 2}, {3.8, 3.2, 3}};
    constexpr double fixed_h[] = {1.6, 2.65, 2.1},
                     fixed_si[] = {3.38, 3.32, 3.36};
    for (int atom = 0; atom < frame.nlocal(); ++atom) {
        const auto* position = spin ? hydrogen[atom] : silicon[atom];
        if (fixed && atom == frame.nlocal() - 1)
            position = spin ? fixed_h : fixed_si;
        frame.span(kAtom_atomic_number)[atom] = spin ? 1 : 14;
        frame.span(kAtom_tag)[atom] = atom + 1;
        frame.span(kAtom_mass)[atom] = spin ? 1.008 : 28.0855;
        frame.span(kAtom_x)[atom] = position[shift];
        frame.span(kAtom_y)[atom] = position[shift + 1];
        frame.span(kAtom_z)[atom] = position[(shift + 2) % 3];
    }
    auto potential = std::make_shared<cpu::pw::GthPseudopotential>(
        spin ? molrs::Element::H : molrs::Element::Si,
        spin ? "GTH-PBE-q1" : "GTH-PBE-q4");
    Method method{{potential}, spin ? 6. : 12., mesh, model};
    method.spin_polarized = spin;
    method.multiplicity = spin ? 2 : 1;
    if (fixed || fd || gaussian) {
        const int n = spin ? 72 : 40;
        method.fft_grid = {n, n, n};
    }
    method.smearing = fixed      ? electronic::Smearing::none
                      : gaussian ? electronic::Smearing::gaussian
                      : fd       ? electronic::Smearing::fermi_dirac
                                 : electronic::Smearing::methfessel_paxton;
    method.degauss = spin ? (id == "h3-uks-pbesol-gamma" ? .03 : .04) : .02;
    method.extra_bands = spin ? 3 : 2;
    method.max_iter = spin ? 250 : 200;
    // A stationary energy is quadratic in the density error. The tiny
    // nonzero force and shear components need a tighter linear residual.
    method.tol = fixed ? 1e-11 : 1e-13;
    method.mix_beta = spin ? .35 : .2;
    std::array<double, 6> stress{};
    const double strain = spin ? 1e-7 : 1e-5;
    if (mode == "shells" || mode == "fd")
        check_shells(frame, method, strain);
    if (mode == "shells")
        return;
    if (mode == "fd") {
#ifndef COMPARE_CUDA
        const auto public_stress = cpu::pw::pw_stress_fd(frame, method, strain);
        std::cout << std::setprecision(17) << "PUBLIC_FD";
        for (double value : public_stress)
            std::cout << ' ' << value;
        std::cout << '\n';
#endif
        std::array<double, 12> energies{};
        stress = cpu::pw::internal::pw_stress_fd_impl(
            frame, strain,
            [&](const cpu::Frame& sample, int lane, double step) {
                cpu::pw::internal::StrainSample orbitals;
#ifdef COMPARE_CUDA
                auto& solver = method;
#else
                auto solver = cpu::pw::internal::copy_pw_params(method);
                solver.build(sample);
#endif
                const auto result = orbitals.solve(solver, sample);
                if (!result.converged || !std::isfinite(result.energy)
                    || result.n_kpts != mesh * mesh * mesh
                    || !(std::abs(result.n_elec_occ - (spin ? 3 : 8)) < 1e-8))
                    throw std::runtime_error("invalid strained SCF");
                energies[2 * lane + (step < 0)] = result.energy;
                const auto contracted =
                    orbitals.energy_ry(solver, sample, result);
                std::cout << std::setprecision(21) << "CONTRACTED_RY "
                          << contracted << '\n';
                if (!(std::abs(contracted - result.energy)
                      <= 1e-9 * std::abs(result.energy)))
                    throw std::runtime_error("strain free energy mismatch");
                return contracted;
            });
        std::cout << std::setprecision(17) << "STRAIN_RY";
        for (double energy : energies)
            std::cout << ' ' << energy;
        std::cout << '\n';
    } else {
        if (mode == "repeat") {
            const auto initial = method.run(frame);
            auto& x = frame.span(kAtom_x)[1];
            const double original = x;
            x += .1;
            const auto displaced = method.run(frame);
            x = original;
            const auto restored = method.forces(frame);
            stress = method.stress(frame);
            if (!initial.converged || !displaced.converged
                || !restored.converged
                || !(std::abs(initial.energy_ha - displaced.energy_ha) > 1e-6)
                || !(std::abs(initial.energy_ha - restored.energy_ha) <= 1e-9)
                || stress != method.stress(frame))
                throw std::runtime_error("stale or inconsistent PW result");
        } else if (mode == "stress" || mode == "mpi") {
            if (mode == "mpi" && !method.forces(frame).converged)
                throw std::runtime_error("force SCF failed");
            stress = method.stress(frame);
        } else {
            Evaluation evaluation;
            evaluation.set_units("metal");
            evaluation.on(evaluate::Phase::evaluate).add_ref(method);
#ifndef COMPARE_CUDA
            evaluation.on(evaluate::Phase::finalize).add(StressReader{});
#endif
            evaluation.build();
            evaluation.run(frame);
            for (int lane = 0; lane < 6; ++lane)
                stress[lane] =
                    frame.meta.get(kStress)[lane] / frame.box.volume();
        }
        const auto& result = method.last_result();
        if (!result.converged || result.n_kpts != mesh * mesh * mesh
            || !(std::abs(result.n_elec_occ - (spin ? 3 : 8)) < 1e-8))
            throw std::runtime_error("SCF, mesh or charge failed");
    }
    if (rank)
        return;
    const auto& result = method.last_result();
    std::cout << std::setprecision(17) << "MP1 " << result.energy_ha << ' '
              << result.e_entropy << ' ' << result.magnetization;
    for (auto value : stress)
        std::cout << ' ' << value;
    if (mode != "fd" && mode != "stress")
        for (int atom = 0; atom < frame.nlocal(); ++atom)
            for (auto value :
                 {frame.span(kAtom_fx)[atom], frame.span(kAtom_fy)[atom],
                  frame.span(kAtom_fz)[atom]})
                std::cout << ' '
                          << value / units::kHartreePerBohrInEvPerAngstrom;
    std::cout << std::endl;
}
} // namespace

int main(int argc, char** argv) {
#ifdef COMPARE_CUDA
    log_init({});
#endif
    if (argc != 3)
        return 2;
    const std::string mode = argv[2];
    if (mode != "repeat" && mode != "combined" && mode != "rotate"
        && mode != "stress" && mode != "fd" && mode != "shells"
#ifndef COMPARE_CUDA
#ifdef ATV_HAS_MPI
        && mode != "mpi"
#endif
#endif
    )
        return 2;
    int rank = 0;
#ifdef ATV_HAS_MPI
    if (mode == "mpi") {
        MPI_Init(&argc, &argv);
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    }
#endif
    measure(argv[1], mode, rank);
#ifdef ATV_HAS_MPI
    if (mode == "mpi")
        MPI_Finalize();
#endif
}
