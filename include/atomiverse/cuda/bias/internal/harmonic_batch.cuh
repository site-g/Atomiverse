#pragma once

#include "atomiverse/cuda/component/potential.cuh"
#include <vector>

namespace ATV::cuda::bias {
class HarmonicBias;
namespace internal {

// Each driver owns its bindings and device storage. Only retrieved diagnostics
// are written back to the borrowed windows.
class HarmonicBatch final : public Potential {
  public:
    bool empty() const { return windows_.empty(); }
    void append(HarmonicBias& window);
    std::string name() const override { return "harmonic_bias"; }
    ProfileCategory profile_category() const override {
        return ProfileCategory::modify;
    }
    // Python exposes the Frame virial after zero-step and completed MD runs.
    EvaluationDemand demand() const override { return {false, true, 0}; }
    bool graph_capturable() const override { return true; }
    void build(const BuildContext&) override;
    void invalidate_inputs(InputChange, const BuildContext&) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext&) override;
    void on_retrieve(const BuildContext&) override;
    void destroy(const DestroyContext&) override;

  private:
    std::vector<HarmonicBias*> windows_;
    int counts_[5]{};
    int selected_ = 0;
    std::int64_t* tags_ = nullptr;
    int* rows_ = nullptr;
    int* indices_ = nullptr;
    double* parameters_ = nullptr;
    double* results_ = nullptr;
    int* errors_ = nullptr;
    int* pending_ = nullptr;
    double* scratch_ = nullptr;
};
} // namespace internal
} // namespace ATV::cuda::bias
