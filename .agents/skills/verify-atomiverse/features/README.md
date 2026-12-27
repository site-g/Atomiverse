# CPU and CUDA feature map

Resuming a capability check? Check [public API prerequisites](public-api-prerequisites.md)
before running any commands that launch work.

See [paired MD timing](paired-md-timing.md) for harmonic and PME replays.
Under the [evidence root](cpu-python.md#landed-on-dev), see
`fix-paired-md-timing-client/paired/{harmonic,pme}.jsonl` for the archived
CPU trials and `fix-unresolved-public-api-prerequisite/receipt-1bff018.jsonl`
for the decision replay. Neither tooling item qualifies a product backend.

See [round 38 replays](cpu-python.md#round-38-replays) for public CPU and CUDA
clients, including the CUDA string class and LJ-PME arguments.

See [round 36 replays](cpu-python.md#round-36-replays) for paired CUDA
checks including RATTLE startup, CSVR, PPPM and Cartesian modes, plus
CPU checks from tabulated bonds through CVS-EOM.

See [round 35 replays](cpu-python.md#round-35-replays) for force projections,
PairTable, Tersoff, Ewald2D, CHARMM angles and electronic structure.

See [round 34 replays](cpu-python.md#round-34-replays) for PME, polarized PW,
GFN1, Morse bond counts, dilute PBE and charging work.

See [round 33 replays](cpu-python.md#round-33-replays) for GPW meshes and stress,
DFTB2 shear, Langevin ramps, Gaussian electrode charge, anisotropic cell
relaxation and harmonic PIMD.

See [round 32 HF replays](cpu-python.md#round-32-hf-replays) for MINAO
initial densities and higher angular momentum RHF energies and gradients.

See [round 31 replays](cpu-python.md#round-31-replays) for harmonic bonds,
SETTLE, GPW sodium spectra, NPA, spin PBE endpoints, the RHF Hessian
and explicit PW FFT grids.

See [round 29 replays](cpu-python.md#round-29-replays) for metadynamics,
periodic PW, virtual-site force ordering, TDA derivative couplings,
triclinic minimum images and neutral ADC.

See [round 28 replays](cpu-python.md#round-28-replays) for umbrella windows,
ESP fits, soft-core perturbations, potential profiles, Mulliken populations,
FIRE trajectories and periodic TS dispersion.

See [round 27 replays](cpu-python.md#round-27-replays) for GPW spectra and
weighted DOS, wall reflection, electrostatic QM/MM, Widom and electrode charge.

See [round 26 replays](cpu-python.md#round-26-replays) for electrode observers,
ONIOM, CASSCF, shell spin, UHF TDA, finite-difference Hessians and RHF cleanup checks.

See [round 25 replays](cpu-python.md#round-25-replays) for Mie, MK and CHELPG,
AM1 dynamics, bidirectional work, classical polarization, RHF polarizability
and level shifting.

See [round 24 replays](cpu-python.md#round-24-replays) for mechanical QM/MM,
SETTLE, CC2, the IPEA Hessian and RHF DIIS. See [full CI](#closed-shell-full-ci-fci-python)
for paired Python verification.

See [round 22 replays](cpu-python.md#round-22-replays) for NEVPT2, frozen-core MP2,
PBE0, ROKS, EA-ADC(2), KS Hessians, steepest descent, CUDA CG and D-field.

See [round 21 replays](cpu-python.md#round-21-replays) for LJ-PME, GFN2 forces,
B2PLYP, RHF multipoles, RT-TDHF, OBC, Langevin ramps and DFTB3 DampXH.

See [round 20 replays](cpu-python.md#round-20-replays) for harmonic bond validation,
CASCI, fixed-spin PW, direct RPA, spin-scaled MP2, D4, normal modes, HF derivatives,
constant-potential electrodes and molecular optB88.

See [round 19 replays](cpu-python.md#round-19-replays) for viscous drag, harmonic angles,
DSF and Wolf, RHF TDHF, excited UHF populations, UMP2, D3(0) and unrestricted AM1.

See [round 18 replays](cpu-python.md#round-18-replays) for DFTB0, RHF damping,
local PILE, expanded LJ, plane-wave spectra and multi-harmonic torsions.

See [round 16 replays](cpu-python.md#round-16-replays) for NVT rollback,
IPEA-xTB dynamics, Löwdin populations, periodic D2 and Stillinger–Weber.

See [round 15 replays](cpu-python.md#round-15-replays) for periodic DFTB2,
GPW, external NC, CSVR, PPPM, anisotropic relaxation, CIS forces, H-REMD,
PBE0 and ROHF. [Prerequisite controls](public-api-prerequisites.md#read-only-replay)
reproduce the historical decision snapshot only.

See [round 14 replays](cpu-python.md#round-14-replays) for C-PCM, Fourier angles,
pivot moves, joint relaxation, RATTLE, X2C, RKS TDA and the KS campaign.
Use the [backend lookup](cpu-python.md#backend-lookup) for the catalogue split.

See [round 12 replays](cpu-python.md#round-12-replays) for optimization, electrodes,
electronic structure, MD, implicit solvent and paired Langevin evidence.

See [round 11 CPU replays](cpu-python.md#round-11-replays) for Voronoi volumes,
electrode charge, molecular HF, NPT, GCMC and DFTB2 dynamics.

See [Morse bonds](cpu-python.md#round-10-morse-bonds) for the bonded Python replay.
The [Morse pair](morse.md) uses a different evaluator and different pins.

See [CPU Python replays](cpu-python.md#round-9-replays) for earlier features,
the [branch handoffs](cpu-python.md#branch-handoffs) and the [catalogue lookup](cpu-python.md#backend-lookup).

Start with [WCA](wca.md), [Yukawa](yukawa.md) or [Morse](morse.md) using
the [local CPU procedure](../SKILL.md#launch). For current states use the
[nonbonded table](../../../../docs/roadmap/force-fields.md#2-nonbonded) rows
`WCA / Yukawa` and `Buckingham / Morse`. These lack dedicated TOML IDs.
Older Tack commands below describe archived runs only.

See [freeze, deformation, restraints, minimization and D3(0)](public-replays.md)
for public drivers and paired evidence.

See [Python Evaluate mirrors and LJ cutoff shifts](evaluate.md) for both backends.

See [torsions and impropers](torsions.md) for four-atom Evaluate and MD checks.

See [SLLOD, FixAddForce and PPPM](drivers.md) for public driver commands,
backend evidence and saved comparisons.

See [screened LJ and SHAKE](paired.md) for the CPU and CUDA entry points,
archived comparisons and build requirements.

See [GPW net Mulliken DFT+U and SHAKE drift](gpw-u-and-shake.md) for the
CP2K and LAMMPS comparisons on the landed revisions.

## NVELimit and umbrella windows in Python

Check product coverage with the [backend lookup](cpu-python.md#backend-lookup).
At `dev` merge `28e7a8174` neither feature has a dedicated ID. Consult the
`NVELimit` row in [molecular dynamics](../../../../docs/roadmap/molecular-dynamics.md)
and the distance, angle and dihedral rows in [sampling](../../../../docs/roadmap/sampling.md).
Check the Python surface separately from native coverage.

Run each replay from its product checkout in a testbox job with the matching
staged Python package on PYTHONPATH. Evidence paths below are relative to
`.tack-autodev-evidence/atomiverse-capability/` in the verification workspace.

### NVELimit (nve-limit-python)

The landed CPU replay at `ccbb467d2` uses `import atomiverse as av`,
`sim = av.MD(device="cpu", units="lj")` and
`sim.set_integrator(av.NVELimit(dt=0.01, xmax=0.002))`. Use a single rank.
The cap applies to the velocity norm after each half-kick. The CUDA native
integrator has no corresponding Python replay in this merge.

Run `tools/lammps_oracle/pin_nve_limit.py` with LAMMPS 20250722 Python
and its library directory first on LD_LIBRARY_PATH. Compare its output
with the JSON lines in `regressions/md/nve-limit/REFERENCE.md`. Then run
`/opt/atv-venv/bin/python -B regressions/md/nve-limit/replay.py`.
It reads the archived pins directly. Check positions and velocities by
tag at steps 0–20, after 7 + 13 steps and after one 20-step run. Ordinary
Verlet must miss the first drift. See `nve-limit-python/final/confirm.jsonl`.

### Umbrella windows

Enable PATH, EVALUATE and MD. Check `sampling.umbrella.python` through the
[backend lookup](cpu-python.md#backend-lookup).
The [native CUDA replay](public-replays.md#restraints) uses C++ registration.
For CPU Python, pass atom tags to `av.DistanceCV`, `av.AngleCV` or
`av.DihedralCV`, then call `driver.set_evaluator(av.HarmonicBias(cv, k, center))`.
Use metal units and keep the signed dihedral displacement unwrapped.

Run `/opt/atv-venv/bin/python -B regressions/sampling/umbrella/umbrella_python.py`.
The 84 OpenMM comparisons cover `Evaluate.run(frame)` and `MD.run(frame, 0)`
with both row orders. MD needs a VelocityVerlet integrator even at zero steps.
Keep the planar trans cases and both adjacent orientations. Wrapping the
signed displacement changes the energy. See [round 28](cpu-python.md#round-28-replays)
for the landed CPU Python evidence.

## Closed-shell full CI (fci-python)

Read both backends in `post-hf.fci.energy` via the
[backend lookup](cpu-python.md#backend-lookup). Use the product checkout
for `regressions/scf/multireference/REFERENCE.md` under “Replay the Python row”.
The older “Replay the CPU Python row” heading no longer exists.

- CPU uses `scf.FCI(scf.RHF("STO-3G", tol=1e-12)).run(frame)`.
- CUDA accepts both `scf.CudaFCI(cuda_rhf)` and `scf.FCI(cuda_rhf)` with
  `cuda_rhf = scf.CudaRHF("STO-3G", tol=1e-12)`. Call `.run(frame)` on each.
  Run `python -B -m pytest -k fci` on the staged `tests/test_hf_bindings.py`
  with HF and CUDA enabled to exercise both constructors.
- Read `e_fci` and `e_corr` in Ha. Frame energy remains RHF in eV.
  CudaRHF uses a native orbital residual threshold of 1e-6. CPU and PySCF
  use 1e-8. Keep this difference visible when reporting timings.

Split the archived example across machines. Use the single row from
`benchmarks.scf.bench_fci.SPEC` and the adapters in `benchmarks/scf/hf.py`.
On testbox run `pyscf_adapter` for `pyscf.cpu` and `atv_adapter` for `atv.cpu`.
On the GPU run `atv_adapter` for `atv.cpu` and `atv.cuda`. Join observables by
system ID for He, H₂, water and its dication. Apply the archived checks for
all three energies, including exact zero correlation for He. See
`cuda-fci-python/verify-6c1ec26d.jsonl` under the [evidence root](cpu-python.md#landed-on-dev)
for both backends and PySCF 2.15.1.

## Python lint (lint-python)

Commit `2c2832e86` added the Ruff hook and `c967c263f` merged it into dev.
CPU and CUDA states are both inapplicable. This repository check has no
catalogue ID.

Run these commands in a product checkout containing the merge. The
verification worktree may have an older hook configuration.

```bash
git merge-base --is-ancestor c967c263f HEAD
uvx pre-commit run ruff-check --hook-stage pre-commit --files python/src/atomiverse/units.py
uvx pre-commit run ruff-check --hook-stage pre-merge-commit --files python/src/atomiverse/units.py
```

Both runs should report `Passed`. The hook uses isolated Ruff rules
`E9,F` and excludes raw oracle inputs, outputs and regression archives.
A run with only excluded files reports `Skipped`.

## Paired field, solvent and electronic structure runs

Use the [backend lookup](cpu-python.md#backend-lookup) to read the CPU and CUDA fields by ID.
At `95ae80ae3` the rows marked “no ID” have no dedicated entry.
`forcefield.gaff.parameterization` covers the wider workflow, so it
cannot establish the backend state of charge assignment alone.

These directories under `/mdata/lijichen/tack-runs/autodev-capability`
hold the paired runs. Read `job.json` for `ref.run_id`, then open
`.molq/jobs/<run_id>/` for the files below. The scripts describe historical
builds. For fresh runs use the [testbox build and GPU execution split](../SKILL.md#fresh-fp64-comparison)
with the relevant clients and flags.

| Catalogue ID | Public path and reference | Run directory | CPU / CUDA evidence |
| --- | --- | --- | --- |
| No ID | For the C++ split and continuous runs, use the archived `replay.cpp`. For live edits see [CPU Python continuation](cpu-python.md#landed-on-dev). Remount the field on CUDA after edits. | `cuda-oscillating-efield-cuda-final516eb77f5` | `efield.jsonl` / `gpu.jsonl` |
| `multiscale.gb-obc2` | Run `GbObc2` through Evaluate using `regressions/multiscale/gb_obc2/compare.py` with each client built from `evaluate.cpp`. Define `GB_CUDA` for CUDA. Compare with OpenMM Reference. | `gb-obc2-cuda-final89f6c8551` | `host.eval` / `gpu.eval` |
| `hf.periodic.kuhf` | Compile `regressions/scf/periodic-hf/kuhf.cpp` as CUDA to exercise both `KUHF::run` methods against PySCF. | `hf-kuhf-cuda-final` | `public.log` contains both energies and mask checks |
| No ID | Call `AM1BCCCharges(method, family, device=d).assign(mol)` with `cpu` and `cuda` for both `bcc` and `abcg2`. Check raw and corrected charges against AmberTools as in `replay.py`. | `cuda-am1-bcc-cuda-final618c6d3` | `results.json` contains the paired phenol and acetate records |
| `hf.delta_scf` | Compile `regressions/scf/uhf/delta-scf.cpp` as CUDA for both `UHF::delta_scf` paths. Keep the PySCF checker's joint spin rotation for N₂. | `cuda-delta-scf-cuda-final79235ff-b` | `out` records CUDA results after the client checks CPU energy parity |
| No ID | Use Evaluate with `PairGaussianCoul` in `regressions/md/constant-potential/gaussian-coul-tiles.cpp`. Define `GAUSSIAN_CUDA` for CUDA. Check the analytic diagonal separately. | `cuda-gaussian-coul-cuda-final-1b6b900f` | `cpu_pairs.jsonl` / `gpu_pairs.jsonl` |
| No ID | Use `PairDpd` in `regressions/forcefield/dpd/dimer.cpp` with `DPD_CUDA` for CUDA. Convert LAMMPS virial pressure to extensive virial with volume divided by nktv2p. | `cuda-dpd-cuda-final-c81a09f1-v1` | `verify_dimer.jsonl` / `gpu_dimer.jsonl` |
| `post-hf.rmp2.energy` | Compare `scf.MP2(rhf).run(frame)` and `scf.CudaMP2(cuda_rhf).run(frame)` with PySCF. The common `MP2` constructor also accepts `CudaRHF`. | `cuda-mp2-python-cuda-final-47f18a87` | `results.json` and `common.json` identify each backend |
| `longrange.ewald-2d` | Feed `regressions/longrange/ewald-2d/input.txt` to the `ewald-2d.cpp` Evaluate client with no argument for CPU and `cuda` for CUDA. Use neutral xy-periodic slabs for the Parry pins. | `ewald-2d-cuda-final686a8fbf9` | `cpu.txt` / `cuda.txt` |

### Recheck saved field, Ewald and delta-SCF outputs

Run from the integration root. These comparisons read archived outputs
and current pins without launching a new simulation.

```bash
tack autodev slot --cluster testbox --cpus 8 --memory-gib 32 -- bash -s <<'REPLAY'
set -euo pipefail
R=/mdata/lijichen/tack-runs/autodev-capability
F=$R/cuda-oscillating-efield-cuda-final516eb77f5
D=$R/cuda-delta-scf-cuda-final79235ff-b
W=$R/ewald-2d-cuda-final686a8fbf9
f=$F/.molq/jobs/a11a6ab5b59847e7af418112b145ca96
d=$D/.molq/jobs/8fb48b64e21a40efa205eb6345704ea8
w=$W/.molq/jobs/6c396358d9cb47c08f5d967685e39efd
python3 -B "$F/check.py" "$f/efield.jsonl" & cpu=$!
python3 -B "$F/check.py" "$f/gpu.jsonl" & gpu=$!
python3 -B "$F/check.py" "$f/gpu.jsonl" "$f/efield.jsonl" & parity=$!
python3 -B "$W/check.py" regressions/longrange/ewald-2d/pins.jsonl "$w" & slab=$!
/mdata/lijichen/tack-runs/oracles/electronic/bin/python -B regressions/scf/uhf/delta-scf/compare.py < "$d/out" & delta=$!
wait "$cpu"
wait "$gpu"
wait "$parity"
wait "$slab"
wait "$delta"
REPLAY
```

## Group A short-range pairs

Use the [backend lookup](cpu-python.md#backend-lookup) for product coverage. At integration commit `93937b13b` it has no radial IDs. The GAFF
parameterization entry does not describe pair evaluation. Read the
[nonbonded rows](../../../../docs/roadmap/force-fields.md#2-nonbonded) and
`regressions/forcefield/radial/REFERENCE.md` in the product checkout for the
tested scope and printed LAMMPS 20250722 values.

## Public entry points

Use the [radial matrix](../SKILL.md#radial-matrix) for every row.
The linked spot checks exercise one CPU dimer each.

| Record | C++ evaluator in either backend | Python evaluator |
| --- | --- | --- |
| [wca](wca.md) | `PairWCA` | `WCA` |
| [yukawa](yukawa.md) | `PairYukawa` | `Yukawa` |
| buck | `PairBuck` | `Buck` |
| [morse](morse.md) | `PairMorse` | `Morse` |
| fene-wca | `PairWCA` and `BondFene` | `WCA` and `Fene` |
| lj-soft | `PairLJSoft` | `LJSoft` |
| coul-soft | `PairCoulSoft` | `CoulSoft` |

The product client `regressions/forcefield/radial/pairs.cpp` attaches the
pair by `set_evaluator_ref`, adds the bond where needed, builds once and
calls `Evaluate::run(Frame&)` with fresh Frames. Include bonded WCA exactly
once. Use metal units and explicit charges for soft Coulomb and LJ units
elsewhere. Python takes `lambda_` at construction. C++ exposes
`dU_dlambda()` on the pair.

## Evidence

The [replay directory](../SKILL.md#radial-matrix) records product revision
`0cb095462` and its identical integrated tree. Both clients ran in one job.

- CPU `ATV::cpu::Evaluate` passed all 110 records against LAMMPS.
  See `gpu/cpu.jsonl` and `gpu/cpu-errors.jsonl`.
- CUDA `ATV::cuda::Evaluate` passed the same 110 records against LAMMPS
  and CPU on an RTX 5090. See `gpu/gpu.jsonl`, `gpu/gpu-errors.jsonl`
  and `gpu/parity.jsonl`. The altered WCA shift failed in `gpu/control.log`.
- Python `Evaluate.run(frame)` and `MD.run(frame, 0)` passed for all seven
  rows on each device. See `python_accuracy.py` and `gpu/results.json`.
  MD timing tables share this file. Parse lines starting with `{` and keep
  objects with a `driver` field.

Compare energy, tag-ordered xyz forces, six extensive virials and applicable
soft derivatives. Use 1e-8 relative against LAMMPS and 1e-9 for FP64 CUDA
against CPU. Require exact zeros for gated interactions and at most 1e-12
absolute error for other zero references. The 17-copy cases repeat the
force block and scale extensive quantities by 17.
