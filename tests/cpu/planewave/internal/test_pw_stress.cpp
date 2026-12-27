#include <gtest/gtest.h>

#include "atomiverse/cpu/planewave/internal/pw_stress.h"
#include "atomiverse/cpu/planewave/qe_units.h"
#include <limits>

using ATV::cpu::pw::internal::qualifies_mp_tensor;
using ATV::cpu::xc::XCType;

TEST(PwStress, QualifiesMpTensorForFirstOrderLsdaAndPbeFamily) {
    for (auto functional : {XCType::LSDA, XCType::PBE, XCType::PBEsol,
                            XCType::RevPBE, XCType::RPBE})
        EXPECT_TRUE(qualifies_mp_tensor(functional, 1, false));
    EXPECT_TRUE(qualifies_mp_tensor(XCType::LSDA, 1, true));
}

TEST(PwStress, QualifiesMpTensorRejectsUnpinnedSettings) {
    EXPECT_FALSE(qualifies_mp_tensor(XCType::LSDA, 2, true));
    EXPECT_FALSE(qualifies_mp_tensor(XCType::LSDA, 2, false));
    EXPECT_FALSE(qualifies_mp_tensor(XCType::PBE, 0, false));
    EXPECT_FALSE(qualifies_mp_tensor(XCType::PW86PBE, 1, false));
    for (auto functional :
         {XCType::PBE, XCType::PBEsol, XCType::RevPBE, XCType::RPBE})
        EXPECT_FALSE(qualifies_mp_tensor(functional, 1, true));
}

TEST(PwStress, PwStressFdImplPreservesSubUlpStrainEnergy) {
    ATV::cpu::Frame frame(1);
    ATV::Mat3 cell{};
    for (int i = 0; i < 3; ++i)
        cell(i, i) = 2;
    frame.box.set_cell(cell);
    constexpr auto delta = 4 * std::numeric_limits<long double>::epsilon();
    const auto stress = ATV::cpu::pw::internal::pw_stress_fd_impl(
        frame, 1e-7, [delta](const auto&, int, double step) {
            return 1.L + std::copysign(delta, step);
        });
    for (int i = 0; i < 6; ++i)
        EXPECT_DOUBLE_EQ(stress[i], -double(delta)
                                        * ATV::cpu::pw::qe_units::rydberg_to_ev
                                        / (8e-7 * (i < 3 ? 1 : 2)));
}
