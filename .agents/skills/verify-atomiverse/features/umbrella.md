# Umbrella torsions

[State](README.md) · [OpenMM windows](../../../../regressions/sampling/umbrella/REFERENCE.md)

Build PYTHON, PATH, EVALUATE and MD. Run
`python regressions/sampling/umbrella/umbrella_python.py` on CPU.
It applies `HarmonicBias(DihedralCV(*tags), k, center)` through Evaluate
and zero-step MD. Retain both row orders and the OpenMM version in each
record. Check energy, forces and six virials at 1e-9 relative, analytic
zeros at 1e-12 absolute. Do not wrap the displacement. At planar trans
check the signed angle convention with a nonzero center, since squaring
a zero-centered displacement hides a sign flip.
