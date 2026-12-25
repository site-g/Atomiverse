# Fletcher–Reeves restart

[CPU and CUDA state](../../../../docs/roadmap/optimization.md) · Fletcher–Reeves CG row.
[Oracle](../../../../regressions/minimizer/fr-cg/REFERENCE.md)

Use Minimize.run with CGFormula::FletcherReeves and fixed steps.
On CPU run

```bash
"${slot[@]}" env LD_LIBRARY_PATH="$deps/rust/lib" OMP_NUM_THREADS=2 "$build/verify_fr" | tee "$out/fr.log"
cat regressions/minimizer/fr-cg/openmm.jsonl
```

In the CUDA job run

```bash
"$gpu/verify_fr" | tee fr-cuda.log
```

Compare all ten printed rows in order with the OpenMM JSON lines. Match
case, step, Å coordinates and zeros exactly. Require 1e-9 relative for
nonzero energy and each force component. The executable only prints values.
OpenMM evaluates prescribed positions. The analytic restart should end at
x = 9 Å after the uphill direction is discarded.
