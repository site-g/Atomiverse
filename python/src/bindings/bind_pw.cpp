/// @file python/bind_pw.cpp
/// @brief Plane-wave DFT bindings backed directly by cpu::pw::PW.
///
/// **Plane-wave DFT** solves the Kohn-Sham equations of density-functional
/// theory — the one-electron eigenvalue problem whose orbitals reproduce the
/// interacting system's electron density — in a basis of plane waves
/// \(e^{i(k+G)r}\), the natural basis for a *periodic* system, since every
/// plane wave already has the periodicity of the cell. That is also the
/// binding's hardest boundary: without a cell there is no basis, so every
/// entry point here refuses a frame with no box instead of converging on
/// nothing and reporting NaN.
///
/// The surface is the C++ one, member for member: construct `PW` from its
/// identity (pseudopotentials, `ecut_ry`, `k_mesh`, `xc`), set the knob
/// members (there is no `PWConfig` bag and no factory), `build(frame)` once,
/// then ask for what you need at a geometry —
///
/// | Call | Returns | Writes back to the frame |
/// | ---- | ------- | ------------------------ |
/// | `run(frame)` | `PWResult` (energies [Ry]/[Ha], smearing channels) | energy [eV] |
/// | `forces(frame)` | `(n_atoms, 3)` [eV/Å] | fx/fy/fz [eV/Å] + energy [eV] |
/// | `stress(frame)` | Voigt 6-vector [eV/Å³] | stress [eV], energy [eV] |
///
/// Units are the solver's on `PWResult` (Rydberg, the plane-wave convention:
/// 1 Ry = ½ Hartree, and 1 Ry = 13.605693 eV exactly as this engine spells it
/// — `cpu::pw::qe_units::rydberg_to_ev`, the Quantum ESPRESSO-rounded value)
/// and the engine's everywhere else (eV, Å) — forces in eV/Å, stress in
/// eV/Å³, `frame.meta['energy']` in eV.
///
/// Every entry point reads the frame's per-atom `atomic_number` column [Z]
/// (that is what selects the pseudopotential and the valence-electron count)
/// plus positions [Å] and the box; a frame missing that column is refused by
/// the molpy → Frame conversion before any solve starts.
///
/// Hand a `PW` to `MD.set_evaluator` and the run becomes plane-wave
/// Born-Oppenheimer dynamics: the driver borrows the same method as a
/// nested node, which re-converges the electrons at every geometry and
/// accumulates energy and analytic forces from that one SCF.

#include "pw_method.h"

/// @brief Register the plane-wave classes on the `_atomiverse` module.
///        Everything below is compiled only with `ATV_BUILD_PW=ON`, so on any
///        other build the module carries no `PW` attribute — which is what
///        `atomiverse.pw` probes for before populating its `__all__`.
/// @param m The nanobind module under construction.
void bind_pw(nb::module_& m) {

#ifdef ATV_HAS_PW
    nb::class_<PWResult>(m, "PWResult",
                         "Result of a plane-wave DFT calculation.")
        .def_prop_ro(
            "energy", [](const PWResult& r) { return r.energy; },
            "Total energy [Ry]. With metallic smearing this is the Mermin "
            "free energy E - TS, the quantity the forces and stress are the "
            "derivatives of.")
        .def_prop_ro(
            "energy_ha", [](const PWResult& r) { return r.energy_ha; },
            "The same total energy in Hartree (1 Ha = 2 Ry).")
        .def_prop_ro(
            "converged", [](const PWResult& r) { return r.converged; },
            "Whether SCF converged within max_iter.")
        .def_prop_ro(
            "iterations", [](const PWResult& r) { return r.iterations; },
            "Number of SCF iterations taken.")
        .def_prop_ro(
            "magnetization", [](const PWResult& r) { return r.magnetization; },
            "Collinear magnetization N_up - N_down [electrons]. Exactly 0 on "
            "a restricted (spin_polarized = False) run. With fixed "
            "occupations it is exactly multiplicity - 1; with metallic "
            "smearing it is self-consistent and need not be an integer.")
        .def_prop_ro(
            "e_fermi", [](const PWResult& r) { return r.e_fermi; },
            "Fermi level [Ry] — the chemical potential the smearing search "
            "converged to. 0 with fixed occupations, which have no such "
            "search.")
        .def_prop_ro(
            "n_elec_occ", [](const PWResult& r) { return r.n_elec_occ; },
            "Electron count sum(w f) recovered from the occupations of the "
            "last iteration — the sanity check on the Fermi-level search. 0 "
            "on the fixed-occupation path, which never runs one.")
        .def_prop_ro(
            "e_entropy", [](const PWResult& r) { return r.e_entropy; },
            "The -TS term [Ry] already included in `energy`. Nonzero only "
            "with metallic smearing: fractional occupations carry an "
            "electronic entropy, fixed ones do not.")
        .def_prop_ro(
            "n_kpts", [](const PWResult& r) { return r.n_kpts; },
            "Total Monkhorst-Pack k-points of this run (the k_mesh**3 set "
            "after symmetry-free generation); k_mesh = 1 is the Gamma point "
            "alone.")
        .def("__repr__", [](const PWResult& r) {
            std::string conv = r.converged ? "converged" : "NOT converged";
            return "PWResult(" + conv + ", E=" + std::to_string(r.energy)
                   + " Ry, iters=" + std::to_string(r.iterations) + ")";
        });

    using ATV::cpu::pw::GthPseudopotential;
    using ATV::cpu::pw::UpfPseudopotential;
    using ATV::electronic::NormConservingPotential;
    nb::class_<NormConservingPotential>(m, "NormConservingPotential")
        .def_prop_ro("atomic_number", &NormConservingPotential::atomic_number)
        .def_prop_ro("valence", &NormConservingPotential::valence);
    nb::class_<GthPseudopotential, NormConservingPotential>(
        m, "GthPseudopotential")
        .def(
            "__init__",
            [](GthPseudopotential* self, int z, const std::string& name) {
                new (self)
                    GthPseudopotential(static_cast<molrs::Element>(z), name);
            },
            nb::arg("atomic_number"), nb::arg("name"));
    nb::class_<UpfPseudopotential, NormConservingPotential>(
        m, "UpfPseudopotential")
        .def(nb::init<const std::string&>(), nb::arg("path"));

    bind_pw_method<ATV::cpu::pw::PW>(m, "PW");

#else
    (void)m;
#endif
}
