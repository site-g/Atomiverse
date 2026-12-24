/// @file cuda/driver/termination.cuh
/// @brief Engine-private state of a device-judged loop.
#pragma once
#include "atomiverse/core/verdict.h"
#include <string>
#include <vector>

namespace ATV::cuda {
struct ForceFault;
class Criterion;
/// @brief Device record of a device-judged loop: the criteria write their
///        verdicts into per-criterion slots, `compose()` folds them on the
///        stream and latches the first terminal iteration, and the host reads
///        the record once at the end of the run.
class Termination {
  public:
    /// @brief Latched loop state.
    enum State { running, converged, stopped, failed };
    /// @brief Reserved failure codes (positive codes index `message`).
    enum { force_fault = -1, guard_converged = -2 };
    /// @brief Device-resident loop record.
    struct Record {
        State state;          ///< Latched state.
        int code;             ///< Reason of the latched state.
        long long iterations; ///< Completed iterations [count].
        int stop_code;        ///< Pending component stop request (0: none).
        int error_code;       ///< Pending component error (0: none).
    };

    /// @brief Allocate the record and one verdict slot per criterion.
    /// @param criteria The loop's criteria, in slot order.
    explicit Termination(const std::vector<Criterion*>& criteria);
    ~Termination();
    Termination(const Termination&) = delete;
    Termination& operator=(const Termination&) = delete;
    /// @brief Register a stop reason.
    /// @param name Reason reported by the driver.
    /// @return Its code, for `request_stop`.
    int reason(std::string name);
    /// @brief Register a failure message.
    /// @param message Text of the exception the driver throws.
    /// @return Its code, for `raise`.
    int error(std::string message) { return reason(std::move(message)); }
    /// @brief Text of a registered code.
    /// @param code A code returned by `reason` or `error`.
    /// @return The registered text.
    const std::string& message(int code) const { return messages_.at(code); }
    /// @brief Reset the record on the stream (setup only).
    /// @param stream The loop stream.
    void arm(void* stream);
    /// @brief Whether the device has latched a terminal state (no wait).
    /// @return True once a terminal state was published.
    bool observed() const noexcept;
    /// @brief Enqueue the fold of this iteration's verdicts.
    /// @param fault The frame's force fault, or null.
    /// @param stream The loop stream.
    void compose(const ForceFault* fault, void* stream);
    /// @brief Read the record and metrics (after the end-of-run sync).
    /// @param metrics Receives the last published metrics.
    /// @return The record.
    Record read(ConvergenceMetrics& metrics) const;
    /// @brief Device record.
    /// @return Device pointer.
    Record* record() const { return record_; }
    /// @brief Device metrics the optimizer publishes.
    /// @return Device pointer.
    ConvergenceMetrics* metrics() const { return metrics_; }
    /// @brief Device verdict slot of a criterion.
    /// @param index Criterion index.
    /// @return Device pointer.
    int* slot(int index) const { return slots_ + index; }

  private:
    void release() noexcept;
    Record* record_ = nullptr;
    ConvergenceMetrics* metrics_ = nullptr;
    int* slots_ = nullptr;
    int* requirements_ = nullptr;
    int* host_state_ = nullptr;
    int* device_state_ = nullptr;
    int count_ = 0;
    std::vector<std::string> messages_{""};
};

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ inline bool live(const Termination::Record* record) {
    return record->state == Termination::running;
}
__device__ inline void request_stop(Termination::Record* record, int code) {
    atomicCAS(&record->stop_code, 0, code);
}
__device__ inline void raise(Termination::Record* record, int code) {
    atomicCAS(&record->error_code, 0, code);
}
#endif
} // namespace ATV::cuda
