# Gaussian occupations in a skew hydrogen cell

The H₃ calculation uses the [MP1 geometry and potential](../mp1-stress/REFERENCE.md)
with Gaussian smearing of width 0.04 Ry and an explicit 72³ grid.
Both native solves use a 1e-13 density residual. The five bands in each spin channel share one chemical potential.
Reproduce the Quantum ESPRESSO 7.6 record from the repository root with
a fresh output directory and `pw.x` on PATH.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 tools/qe_oracle/inputs/pw-spin-smear-stress/capture.py \
  "$(command -v pw.x)" --deck regressions/pw/gaussian-stress/h3-uks-gaussian-gamma.in \
  --potential regressions/pw/mp1-stress/H_GTH_PBE_q1.gth --out "$PWD/gaussian-capture"
```

Run the same `measure.cpp` client as for MP1 with arguments
`h3-uks-gaussian-gamma combined`. Its output retains the MP1 row label.
Compare the free energy in Ha, each force in Ha/Bohr and each stress
in eV/Å³ with `qe_pins.jsonl` using `qe_reference` and `compare` in
`benchmarks/periodic/mp1_stress.py`. Limits are 1e-5 Ha, 1e-4 Ha/Bohr
and 2e-3 eV/Å³ respectively. Require 1e-9 relative agreement per
component between FP64 backends, including exact zeros.

For $x=(ε-μ)/σ$, QE's `Modules/wgauss.f90` and `Modules/w1gauss.f90`
give the Gaussian occupation $\mathrm{erfc}(x)/2$ and the free-energy
contribution $-σ\exp(-x^2)/(2\sqrt{π})$ per spin orbital. Multiply both
by the k weight and spin degeneracy once. The device graph bisects the
monotone weighted count, reducing all levels in parallel once per trial.
It uses these same weights for the final derivative panels. No MP1
Newton correction applies to the Gaussian root.
