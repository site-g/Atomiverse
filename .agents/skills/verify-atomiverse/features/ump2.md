# Open-shell MP2

[State](README.md) · [PySCF pins](../../../../regressions/scf/mp2/REFERENCE.md#open-shell-ump2-spin-channels)

Link `regressions/scf/mp2/ump2-open-shell.cpp` as `ump2_open_shell`
against atomiverse with HF enabled, using C++20 on CPU and CUDA C++20
with architecture 80 on GPU. From each build directory run

```bash
ldd ./ump2_open_shell
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ./ump2_open_shell
```

The client calls `MP2<UHF>{uhf}.run(frame, guess)` and, in the CUDA build,
`cuda::scf::MP2{cuda_uhf}.run(frame, guess)`. Check O₂, OH and H₂O⁺
against PySCF 2.15.1. Require convergence, the original 1e-8 Ha UHF
and 1e-6 Ha MP2 gates, then 1e-9 relative for each of UHF, same-spin,
opposite-spin, correlation and total against tight pins and between FP64
backends. Use 1e-12 Ha absolute for OH's zero and additivity. Preserve the
OH π guess and convert the Frame total from eV before comparison.
