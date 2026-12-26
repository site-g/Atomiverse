# Molecular KS Hessians

[State](README.md) · [RKS](../../../../regressions/scf/rks/REFERENCE.md) · [UKS](../../../../regressions/scf/uks/REFERENCE.md)

With HF and PYTHON built, use the CPU comparison in the item job with
PySCF 2.15.1 and the staged package.

```bash
python -m benchmarks.compare.ks_hessian --system water --threads 4
python -m benchmarks.compare.ks_hessian --system o2_triplet --threads 4
```

For `scf.Hessian(method).run(frame)` require energy within 1e-6 Ha and
every element within 0.02 eV/Å² of the moving-grid gradient difference.
Require antisymmetry residual at most 1e-8 eV/Å². Preserve level-3 grid
response. Check nonzero level shift on displaced SCFs separately because
a converged reference alone cannot reveal a dropped setting.
