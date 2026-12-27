#pragma once
#include "../geometry.h"
#include <cmath>
#include <limits>
#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_FILTER_HD __host__ __device__
#else
#define ATV_FILTER_HD
#endif
namespace ATV::bias::internal {

// Two 8 by 8 products, each split into two parts.
inline constexpr int angle_words = 256;
// Each nonzero component occupies at least one distinct binary64 bit
// position, from the smallest subnormal through the largest power.
inline constexpr int torsion_words = 2098;

// Nonoverlapping components, least significant first. Zero capacity
// selects the caller-owned expansion workspace on the device.
template <int Capacity>
struct Expansion {
    std::conditional_t<Capacity == 0, double*, double[Capacity ? Capacity : 1]>
        parts;
    int size = 0;

    ATV_FILTER_HD void add(double x) {
        int kept = 0;
        for (int i = 0; i < size; ++i) {
            // Knuth TwoSum, growing from the least significant part.
            const double y = parts[i], sum = x + y;
            const double v = sum - x;
            const double error = (x - (sum - v)) + (y - v);
            if (error != 0)
                parts[kept++] = error;
            x = sum;
        }
        if (x != 0)
            parts[kept++] = x;
        size = kept;
    }

    ATV_FILTER_HD void add_product(double x, double y) {
        const double high = x * y;
        add(std::fma(x, y, -high));
        add(high);
    }

    ATV_FILTER_HD double leading() const {
        return size ? parts[size - 1] : 0.0;
    }
};

// Two endpoints and three split products per component.
using ExactBond = Expansion<8>[3];

template <class Lattice, bool Defer = false>
struct GeometryFilter {
    Lattice expand;
    double* scratch = nullptr;
    bool* uncertain = nullptr;

    // Translation can cancel most of a bond, so include the pre-image scale.
    ATV_FILTER_HD static double scale(const double* from, const double* to,
                                      const double* bond) {
        double length = 0;
        for (int d = 0; d < 3; ++d)
            length += std::abs(to[d] - from[d]) + std::abs(bond[d]);
        return length;
    }

    static constexpr double roundoff =
        16 * std::numeric_limits<double>::epsilon();

    ATV_FILTER_HD double angle_normal(const double r[][3], const double* a,
                                      const double* b, double* n) const {
        for (int d = 0; d < 3; ++d) {
            const int j = (d + 1) % 3, k = (d + 2) % 3;
            const double product = a[k] * b[j];
            n[d] =
                std::fma(a[j], b[k], -product) + std::fma(-a[k], b[j], product);
        }
        const double area = std::sqrt(ATV::bias::internal::dot(n, n));
        if (area > roundoff * scale(r[1], r[0], a) * scale(r[1], r[2], b))
            return area;

        if constexpr (Defer) {
            *uncertain = true;
            return 0;
        }

        // Reconstruct both legs before normalizing. Even the sign of a
        // determinant can be lost in the endpoint subtractions.
        ExactBond u, v;
        expand(r[1], r[0], a, u);
        expand(r[1], r[2], b, v);
        for (int d = 0; d < 3; ++d) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            Expansion<0> sum{scratch};
#else
            Expansion<angle_words> sum;
#endif
            for (int sign = 1; sign >= -1; sign -= 2) {
                const auto& x = u[(d + 3 + sign) % 3];
                const auto& y = v[(d + 3 - sign) % 3];
                for (int i = 0; i < x.size; ++i)
                    for (int j = 0; j < y.size; ++j)
                        sum.add_product(sign * x.parts[i], y.parts[j]);
            }
            n[d] = sum.leading();
        }
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return hypot(hypot(n[0], n[1]), n[2]);
#else
        return std::hypot(n[0], n[1], n[2]);
#endif
    }

    ATV_FILTER_HD double expanded_triple(const double r[][3],
                                         const double bonds[3][3]) const {
        ExactBond exact[3];
        for (int i = 0; i < 3; ++i)
            expand(r[i], r[i + 1], bonds[i], exact[i]);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        Expansion<0> sum{scratch};
#else
        Expansion<torsion_words> sum;
#endif
        auto product = [&](double x, double y, double z) {
            const double xy = x * y;
            sum.add_product(std::fma(x, y, -xy), z);
            sum.add_product(xy, z);
        };
        for (int i = 0; i < 3; ++i) {
            for (int sign = 1; sign >= -1; sign -= 2) {
                const auto& a = exact[0][i];
                const auto& b = exact[1][(i + 3 + sign) % 3];
                const auto& c = exact[2][(i + 3 - sign) % 3];
                for (int x = 0; x < a.size; ++x)
                    for (int y = 0; y < b.size; ++y)
                        for (int z = 0; z < c.size; ++z)
                            product(sign * a.parts[x], b.parts[y], c.parts[z]);
            }
        }
        return sum.leading();
    }

    ATV_FILTER_HD double torsion_sine(const dihedral_geom::Geometry& t,
                                      const double r[][3]) const {
        const double bonds[3][3] = {{t.b1x, t.b1y, t.b1z},
                                    {t.b2x, t.b2y, t.b2z},
                                    {t.b3x, t.b3y, t.b3z}};
        double triple = t.b1x * t.n2x + t.b1y * t.n2y + t.b1z * t.n2z;
        double bound = roundoff;
        for (int i = 0; i < 3; ++i)
            bound *= scale(r[i], r[i + 1], bonds[i]);
        if (std::abs(triple) <= bound) {
            if constexpr (Defer)
                *uncertain = true;
            else
                triple = expanded_triple(r, bonds);
        }
        return triple * t.b2_len * t.n1_inv * t.n2_inv;
    }
};

} // namespace ATV::bias::internal
#undef ATV_FILTER_HD
