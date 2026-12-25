# Fixed atoms in a line search

[CPU and CUDA state](../../../../docs/roadmap/optimization.md) · Fixed Cartesian atoms row.
[Oracle](../../../../regressions/minimizer/fixed-atom/REFERENCE.md)

Minimize.run consumes the Frame fixed mask. Compare CG and L-BFGS across
backends by optimizer name. The third optimizer differs by backend.
On CPU run

```bash
"${slot[@]}" env LD_LIBRARY_PATH="$deps/rust/lib" OMP_NUM_THREADS=2 "$build/verify_fixed" | tee "$out/fixed.log"
```

In the CUDA job run

```bash
"$gpu/verify_fixed" | tee fixed-cuda.log
```

Require successful exit and PASS for every case. Analytic spring minima
are 2.25 and 2 eV, with OpenMM records alongside the client. Require
force_converged, exact anchor positions and images, 1e-9 Å absolute for
mobile positions and 1e-9 eV/Å absolute for vanishing forces. Check
nonzero forces, energies and virials at 1e-9 relative. The anchors retain
physical reactions even when projected search forces vanish.
