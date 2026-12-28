#include "atomiverse/cpu/bias/internal/harmonic_batch.h"

#include "../compact.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

namespace ATV::cpu::bias::internal {

void HarmonicBatch::append(HarmonicBias& window) {
    if (!BuiltinCV::visit(*window.cv_, [&](const auto& tags, auto) {
            constexpr int n =
                std::extent_v<std::remove_reference_t<decltype(tags)>>;
            Window<n> record{&window, window.k_, window.center_, {}, {}};
            std::copy_n(tags, n, record.tags);
            for (auto tag : tags)
                selected_.try_emplace(tag, -1);
            if constexpr (n == 2)
                distances_.push_back(record);
            else if constexpr (n == 3)
                angles_.push_back(record);
            else
                torsions_.push_back(record);
        }))
        throw std::invalid_argument("HarmonicBatch requires a tagged tuple CV");
    revision_ = 0;
}

void HarmonicBatch::build(const BuildContext& ctx) {
    revision_ = 0;
    resolve(ctx.frame);
}

void HarmonicBatch::resolve(const Frame& frame) {
    // A halo refresh can leave the entire owned tag sequence unchanged.
    if (!owned_tags.unchanged(frame, revision_)) {
        revision_ = 0;
        for (auto& entry : selected_)
            entry.second = -1;
        const auto tags = frame.span(kAtom_tag);
        for (int i = 0; i < frame.nlocal(); ++i) {
            auto it = selected_.find(tags[i]);
            if (it == selected_.end())
                continue;
            if (it->second >= 0)
                throw std::runtime_error("CV: ambiguous local atom tag");
            it->second = i;
        }
        auto bind = [&]<int N>(std::vector<Window<N>>& windows) {
            for (auto& w : windows)
                for (int i = 0; i < N; ++i) {
                    w.rows[i] = selected_.at(w.tags[i]);
                    if (w.rows[i] < 0)
                        throw std::runtime_error("CV: missing tag, provide all "
                                                 "selected atoms locally");
                }
        };
        bind(distances_);
        bind(angles_);
        bind(torsions_);
    }
    revision_ = frame.row_revision();
}

void HarmonicBatch::launch(const LaunchContext& ctx) {
    auto& frame = ctx.frame;
    if (revision_ != frame.row_revision())
        resolve(frame);
    const auto* x = frame.span(kAtom_x).data();
    const auto* y = frame.span(kAtom_y).data();
    const auto* z = frame.span(kAtom_z).data();
    md::ForceRows forces{};
    if (ctx.forces_requested)
        forces = {frame.span(kAtom_fx).data(), frame.span(kAtom_fy).data(),
                  frame.span(kAtom_fz).data()};
    double energy = 0;
    md::Voigt6 stress;
    auto accumulate = [&]<int N>(const std::vector<Window<N>>& windows) {
        for (const auto& w : windows) {
            double r[N][3];
            for (int i = 0; i < N; ++i) {
                const int row = w.rows[i];
                r[i][0] = x[row];
                r[i][1] = y[row];
                r[i][2] = z[row];
            }
            ATV::bias::internal::Geometry geometry;
            evaluate_tuple(frame, r,
                           ctx.forces_requested || ctx.stress_requested,
                           geometry);
            const double d = geometry.value - w.center;
            w.owner->last_cv_ = geometry.value;
            w.owner->last_u_ = 0.5 * w.k * d * d;
            energy += w.owner->last_u_;
            const double scale = -w.k * d;
            if (ctx.stress_requested) {
                md::Voigt6 local;
                geometry.virial(N, scale, local.v);
                stress += local;
            }
            if (ctx.forces_requested)
                for (int i = 0; i < N; ++i) {
                    const auto* g = geometry.gradient[i];
                    const int row = w.rows[i];
                    forces.fx[row] += scale * g[0];
                    forces.fy[row] += scale * g[1];
                    forces.fz[row] += scale * g[2];
                }
        }
    };
    accumulate(distances_);
    accumulate(angles_);
    accumulate(torsions_);
    frame.meta.get(kEnergy) += energy;
    if (ctx.stress_requested)
        stress.flush_to(frame.meta.get(kStress));
}
} // namespace ATV::cpu::bias::internal
