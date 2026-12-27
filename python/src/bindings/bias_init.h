#pragma once
#include <memory>
#include <new>

#include <nanobind/nanobind.h>

#include "atomiverse/cpu/bias/angle_cv.h"
#include "atomiverse/cpu/bias/dihedral_cv.h"
#include "atomiverse/cpu/bias/distance_cv.h"
template <class Bias, class CV, class... Params>
static void init_bias(Bias* self, const CV& cv, Params... params) {
    new (self) Bias(std::make_unique<CV>(cv), params...);
}

template <class HarmonicBias, class Component>
void bind_harmonic_bias(nanobind::module_& m, const char* name,
                        const char* device) {
    namespace nb = nanobind;
    using namespace nb::literals;
    using namespace ATV::cpu::bias;
    nb::class_<HarmonicBias, Component>(
        m, name,
        "Own a copy of cv and add k*(cv-center)**2/2. Use positive k in run "
        "energy per squared CV unit. Torsion differences are unwrapped.")
        .def("__init__", &init_bias<HarmonicBias, DistanceCV, double, double>,
             "cv"_a, "k"_a, "center"_a)
        .def("__init__", &init_bias<HarmonicBias, AngleCV, double, double>,
             "cv"_a, "k"_a, "center"_a)
        .def("__init__", &init_bias<HarmonicBias, DihedralCV, double, double>,
             "cv"_a, "k"_a, "center"_a)
        .def("last_cv", &HarmonicBias::last_cv,
             "Return the last coordinate in length units or radians.")
        .def("last_bias_energy", &HarmonicBias::last_bias_energy,
             "Return this window's last energy in run units.")
        .def_prop_ro("device",
                     [device](const HarmonicBias&) { return device; });
}
