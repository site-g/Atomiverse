#pragma once

#include "atomiverse/cpu/bias/harmonic_bias.h"
#include <unordered_map>

namespace ATV::cpu::bias::internal {

// A Python driver borrows the windows but owns its row cache, so a second
// driver using the same windows cannot invalidate the first one's bindings.
class HarmonicBatch final : public Bias {
  public:
    std::string name() const override { return "harmonic_bias"; }
    bool empty() const { return selected_.empty(); }
    void append(HarmonicBias& window);
    void build(const BuildContext&) override;
    void launch(const LaunchContext&) override;

  private:
    template <int N>
    struct Window {
        HarmonicBias* owner;
        double k, center;
        TagInt tags[N];
        int rows[N];
    };
    std::vector<Window<2>> distances_;
    std::vector<Window<3>> angles_;
    std::vector<Window<4>> torsions_;
    std::unordered_map<TagInt, int> selected_;
    std::uint64_t revision_ = 0;
    void resolve(const Frame&);
};
} // namespace ATV::cpu::bias::internal
