# FIRE early termination

[CPU and CUDA state](../../../../docs/roadmap/optimization.md) · `optimization/fire`.
[Replay and oracle](../../../../regressions/minimizer/fire-quadratic/REFERENCE.md)

Both clients set FIRE and BondHarmonic on Minimize, register ForceConverged
and call run(frame, budget). Run the [Drive commands](../SKILL.md#drive)
for verify_fire on CPU or CUDA.

Check each prefix against the analytic kick and drift. Stretch 2q gives
4Kq² eV and right force −4Kq eV/Å. Require 1e-9 relative for coordinates,
energy, forces, extensive virial and metrics, exact zeros and unchanged
velocities. The default four-move run exhausts its budget. The custom
thresholds must stop at move two with q = 5/16 and E = 0.390625 eV.
The same stop must hold with a budget of 2^40 moves. Budget zero is an
initial evaluation. Only the CPU client reads a FIRE trace. The same
executable also checks fixed-step CG traces on both backends.
