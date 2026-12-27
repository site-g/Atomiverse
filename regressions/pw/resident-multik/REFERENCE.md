# Resident plane-wave occupations at Γ and on explicit 2×2×2 meshes

The eight input decks use Quantum ESPRESSO 7.6, PBE and the two GTH files in
`../mp1-stress`. Generate the pins from the repository root with
`python -m tools.qe_oracle.pin_resident_multik --pw "$(command -v pw.x)" --decks regressions/pw/resident-multik --out "$PIN_DIR"`.
The JSON lines retain the input hashes and numbered QE output lines.
The fixed Si₂ primitive cell and skew H₃ geometry give positive printed gaps.
The FD geometries retain the partially occupied levels of the MP1 cases.
The native SCF residual threshold on both backends is 1e-11 for fixed
filling and 1e-13 for FD, giving a 1e-12 or
1e-14 Ha band certificate for the small shear and force components.
Both codes use 40³ for Si and 72³ for H. QE includes empty bands for gap
diagnosis. The native fixed solve needs only four restricted bands or two
bands per spin with populations (2, 1).

QE 7.6 `PW/src/weights.f90` selects `iweights` or `gweights` before
`sum_band.f90` constructs the density. For fixed occupancy the native
sweep writes w(k) times spin degeneracy below each occupied prefix, zero
elsewhere. FD uses one chemical potential for the complete spin-major
spectrum. The output layout is k-major, then spin, then band. Both the
band energy and orbital density use these weights exactly once.
Fixed filling takes linear work in the number of levels. The final sweep
rebuilds Hartree and XC after mixing and certifies the orbitals independently
without replacing the accepted energy. See the adjacent MP1 record for
Davidson and derivative contractions.

Build the same public client as `../mp1-stress/measure.cpp`. Save stdout
from each `NAME combined` as `NAME.combined` in a backend directory.
`NAME repeat` exercises run, displacement, forces and repeated stress.
Run `PYTHONPATH=. python regressions/pw/resident-multik/check.py CPU --cuda CUDA`.
Absolute limits are 1e-5 Ha, 1e-4 Ha/Bohr and 2e-3 eV/Å³ per component,
2e-5 Ry for FD entropy, exact zero for fixed entropy, and half the printed
0.01 electron digit for magnetization. FP64 CUDA energy, forces and stress
must also match CPU within 1e-9 relative, with exact zeros.

## CUDA kinetic seeds

For an unpaired cold start with too few atomic orbitals, each Davidson
seed is a unit column in the plane-wave basis. The CPU selects rows in
the same kinetic-energy order as the dense solve, including ties. For
column j of a sphere with G modes, the device sets entry jG + row[j]
to one after clearing the panel. One scatter covers all such spheres.
The transfer takes one offset per column instead of G complex values.
Warm starts and atomic seeds retain their dense orthogonalized columns.
