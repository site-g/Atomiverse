#include "atomiverse/cpu/bias/harmonic_bias.h"
#include "atomiverse/cpu/bias/metadynamics_1d.h"
#include "bias_init.h"

namespace nb = nanobind;
using namespace ATV::cpu::bias;

void bind_bias(nb::module_& m) {
    using ATV::TagInt;
    using namespace nb::literals;
    nb::class_<DistanceCV>(
        m, "DistanceCV",
        "Minimum-image distance between two atom tags in run length units.")
        .def(nb::init<TagInt, TagInt>(), "tag_i"_a, "tag_j"_a);
    nb::class_<AngleCV>(m, "AngleCV",
                        "Angle in radians at the middle atom tag.")
        .def(nb::init<TagInt, TagInt, TagInt>(), "tag_i"_a, "tag_j"_a,
             "tag_k"_a);
    nb::class_<DihedralCV>(
        m, "DihedralCV",
        "Signed torsion in radians for four ordered atom tags. Exactly planar "
        "trans gives +pi after minimum imaging.")
        .def(nb::init<TagInt, TagInt, TagInt, TagInt>(), "tag_i"_a, "tag_j"_a,
             "tag_k"_a, "tag_l"_a);
    bind_harmonic_bias<HarmonicBias, ATV::cpu::Component>(m, "HarmonicBias",
                                                          "cpu");
    auto meta = nb::class_<Metadynamics1D, ATV::cpu::Component>(
        m, "Metadynamics1D",
        "Top-level MD only. Own a copy of cv. Deposit a Gaussian every pace "
        "production calls "
        "starting at pace + 1. Use run energy for height, CV units for sigma "
        "and kelvin for temperature. Set bias_factor=1 for constant heights.");
    auto bind_cv = [&]<class CV>() {
        meta.def(
            "__init__",
            &init_bias<Metadynamics1D, CV, double, double, double, double, int>,
            "cv"_a, "height"_a, "sigma"_a, "temperature"_a,
            "bias_factor"_a = 10.0, "pace"_a = 10);
    };
    bind_cv.operator()<DistanceCV>();
    bind_cv.operator()<AngleCV>();
    bind_cv.operator()<DihedralCV>();
    meta.def("n_hills", &Metadynamics1D::n_hills,
             "Return the number of hills since the last build.")
        .def("last_cv", &Metadynamics1D::last_cv,
             "Return the last coordinate in length units or radians.")
        .def("last_bias_energy", &Metadynamics1D::last_bias_energy,
             "Return the bias including any new hill in run energy units.")
        .def_prop_ro("device", [](const Metadynamics1D&) { return "cpu"; });
}
