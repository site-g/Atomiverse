# Dispersion mesh

[State](README.md) · [LAMMPS records](../../../../regressions/longrange/lj-pme/REFERENCE.md)

Build PYTHON, KSPACE, NEIGHBOR, EVALUATE and MD. Run
`python regressions/longrange/lj-pme/lj-pme-proof.py` for CPU
`PairLJPME` in Evaluate and MD with LJ units. Check all 15 records,
including the deformed boxes. Against LAMMPS 2025-07-22 require 1e-8
relative per energy, force and virial component, 1e-12 absolute for exact
zeros and 1e-12 absolute for split additivity. Python types start at zero.
Check that MD lists PairLJPME when rejecting an invalid evaluator.
