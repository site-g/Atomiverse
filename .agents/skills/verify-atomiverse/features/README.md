# Feature map

## Minimizer control

These three checks exercise the public surface involved in
`cuda-minimizer-resident-control`. Read CPU and CUDA state from the linked
rows in [Optimization](../../../../docs/roadmap/optimization.md).
Use `molci roadmap find FIRE`, `molci roadmap find Fletcher` or
`molci roadmap find "Fixed Cartesian atoms"` for machine-readable status.
[benchmarks/roadmap.toml](../../../../benchmarks/roadmap.toml) tracks
benchmark coverage separately from these three method rows.
Keep algorithm availability separate from device residency.

| Feature | Roadmap row | Standalone target |
| --- | --- | --- |
| [FIRE](fire.md) | `optimization/fire` | verify_fire |
| [Fletcher–Reeves](fr.md) | `optimization/fletcher-reeves-cg` | verify_fr |
| [Frozen atoms](fixed.md) | `optimization/fixed-cartesian-atoms` | verify_fixed |

Use the [Launch and Doctor instructions](../SKILL.md) first. CUDA commands
assume the unpacked job environment. All cases use metal units and FP64.

## Dimer saddle search

Read both backend states from [Optimization](https://github.com/MolCrafts/Atomiverse/blob/dev/docs/roadmap/optimization.md#L42)
on local `dev` with `molci roadmap find Dimer`. The verification checkout
predates the CUDA entry. See [benchmark coverage](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/roadmap.toml#L964-L971)
under `optimization.dimer`. The landed confirmation at `2f380288a` is in
`dimer/final/confirm2f380288a.jsonl` under the run evidence root.

| Backend | Public entry point | Confirmation records |
| --- | --- | --- |
| CPU | `ATV::cpu::path::Dimer::run` | `cpu`, `pin`, `signed_cpu` |
| CUDA | `ATV::cuda::path::Dimer::run` | `double`, `mixed`, `single` builds and `gpu` execution |

Replace the Launch setting `-DATV_BUILD_PATH=OFF` with `-DATV_BUILD_PATH=ON`.
Link standalone C++20 and CUDA C++20 clients from
[the saddle checks](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/path/saddle-search/REFERENCE.md)
to `atomiverse` through a scratch project include. The confirmation named
`dimer_saddle.cpp` and `dimer_saddle_cuda.cu` targets `verify_dimer` and
`verify_gpu` respectively. Run `./verify_dimer` in the CPU build and
`./verify_gpu` in the unpacked double build. Require exit zero and a final
`PASS`. Check the planar stop at step 16 and the CUDA probe counts for
positive curvature and invalid endpoints. A zero force at a minimum
must exhaust the budget without declaring convergence.

On testbox run `python tools/openmm_oracle/pin_fr_cg.py tools/openmm_oracle/inputs/dimer_saddle.json`
with the electronic environment. Compare all eight samples to the archived
`openmm.jsonl`. The public search starts from a seeded Gaussian mode.
Only the fixed fixture uses the pinned initial direction. CPU callbacks
use `set_force_fn`. CUDA evaluators mounted with `set_evaluator` must
support graph capture and preserve atom order at every probe.

## ESP fitting, weighted CHARMM and open-shell UMP2

Read benchmark coverage at the product revision under review.
The verification records cover CPU and RTX 5090 at the indicated feature heads.

| Feature | Coverage in [benchmarks/roadmap.toml](../../../../benchmarks/roadmap.toml) | Verification evidence |
| --- | --- | --- |
| esp-fit | [mk](../../../../benchmarks/roadmap.toml#L745-L752) and [chelpg](../../../../benchmarks/roadmap.toml#L755-L762) | [PySCF water replay](../../../../regressions/scf/properties/REFERENCE.md#water-esp-replay-with-pyscf-2151) · `esp-fit/verify-a328774b98.jsonl` |
| charmm-weighted-14 | [forcefield.charmm-weighted-14](../../../../benchmarks/roadmap.toml) | [LAMMPS replay](../../../../regressions/forcefield/charmm-weighted-14/REFERENCE.md#weighted-replay) · `charmm-weighted-14/verify-fe234d060/evidence.jsonl` |
| cuda-ump2 | No UMP2 entry. The [RMP2 row](../../../../benchmarks/roadmap.toml#L95-L105) covers restricted references only. See the [UMP2 method row for CPU and CUDA](../../../../docs/roadmap/post-hf.md#L17). | [PySCF spin channels](../../../../regressions/scf/mp2/REFERENCE.md#open-shell-ump2-spin-channels) · `cuda-ump2/final/merge-7707f6f3d.jsonl` (CPU `cpu2`, CUDA `gpu`) |

Resolve run records under `.tack-autodev-evidence/atomiverse-approved-decisions/`
beside the verification worktree. Use the case-specific build instructions below.
The skill's `clients.cmake` and Launch flags are for minimizers only.

### Water ESP charges

Build `regressions/scf/properties/h2o_esp.cpp` with HF enabled and link
`atomiverse`. Follow the replay instructions for `ATV_ESP_REPLAY` on both
observe translation units. Compile the CUDA client as CUDA C++20 for
architecture 80. Run `esp_replay` from the properties directory so it can
read the records. Require exit zero. The FP64 CUDA client also runs CPU.
Mixed and single verification covered unit tests only.

For `MKCharges` and `ChelpgCharges`, call `fit_potential` on both PySCF
2.15.1 records. Only the tight record drives molecular `fit`. CPU takes
RHF outputs and CUDA takes the RHF method. Match the exported probe
coordinates before comparing potentials. The 1e-12 Hartree/e floor on
1e-9 relative error applies only to molecular residuals and molecular
CPU/CUDA potential and residual comparisons. Keep the supplied checks
unchanged. See the verification record's `matched` and `cpu` commands
for the probe comparison and charge perturbation control.

### Weighted CHARMM 1–4

The [CHARMM torsion row](../../../../docs/roadmap/force-fields.md) covers
CPU and single-GPU CUDA. Both passed all 54 LAMMPS pins in FP64 using
complete local Frames. Register weighted torsions directly. The compiler
rejects explicit weights. Under `.tack-autodev-evidence/atomiverse-finish/`,
see `speed-charmm-weighted-14/verify-7cf8e2d85.jsonl` for the public replays
and `speed-charmm-weighted-14/recheck-cd29eff30.jsonl` for the landed repair.

Use the linked case's CMake block for `replay` and `control`. Run both
Evaluate and MD at step zero with `DihedralCharmm(K, n, delta, w, rows)`
and zero ordinary special-bond scales. Check duplicate rejection and the
zero-weight overload. For Python see `test_weighted_charmm` in
`python/tests/test_cuda_md_bonded.py`.

Filter replay output to JSON case lines before running `compare.py` with
CPU first and CUDA second. The `mutate` control must fail on unit energy.
Retain the full-deck comparison in every mode. In mixed and single the
ordinary dimer differs even at zero weight. Run `--isolated` on both
replays and the comparator separately to check the weighted endpoints.

Run the LAMMPS comparison on testbox. Set `oracle` to the main checkout's
`.tack/oracles/lammps` directory and check the library before timing.

```bash
export LD_LIBRARY_PATH="$oracle/lib:${LD_LIBRARY_PATH:-}"
"$oracle/bin/python" -c 'import lammps; sim = lammps.lammps(); assert sim.version() == 20250722; sim.close()'
```

Use `benchmarks/compare/charmm-weighted-14-lammps/compare.py` for timing.
Keep the CPU run paired with CUDA on the GPU host for calibration.

### Open-shell UMP2 energies

Build [ump2-open-shell.cpp](../../../../regressions/scf/mp2/ump2-open-shell.cpp)
as a standalone C++20 executable linked to `atomiverse` with
`-DATV_BUILD_HF=ON`. For CUDA use CUDA C++20, `--expt-relaxed-constexpr`
and `-DCMAKE_CUDA_ARCHITECTURES=80`. Include the [CUDA tutorial](../../../../docs/tutorial/methods/scf-mp2.md#cuda-open-shell-mp2) target
only when CUDA is enabled. A CPU build can also report double precision
and will fail to link the tutorial. Check dependencies with
`ldd ./ump2_open_shell` and run `./ump2_open_shell` from each build directory.
Require exit zero on CPU and in all three CUDA modes.

The client calls `MP2<UHF>{uhf}.run(frame, initial)` and
`ATV::cuda::scf::MP2{device}.run(device_input, initial)`. Preserve the
ROHF seed for O₂, common UHF spin densities for OH and default guess for
H₂O⁺. Each backend solves UHF independently. In single precision the client
rounds both input geometries once. Follow both sets of PySCF commands and
the five energy checks in the linked case, including the OH symmetry zero,
additivity and Frame conversion. The exchange-sign control must fail on
same-spin energy. The GPU trace separates inherited UHF convergence polling
from the MP2 transform.

For a paired CPU and CUDA diagnostic on dev, run
`bin/atv_perf run --case scf.ump2 --variant warm --size 13 --threads 2 --warmup 1 --repeats 5 --json perf.json`
from the CUDA build with benchmarks enabled.

### UMP2 timing on the handover branch

The seeded replay below applies to `speed-cuda-ump2` at `0e026f132`.
See `speed-cuda-ump2/verify-0e026f132.jsonl` and its sibling SQLite profile.
The speed change remains unmerged. Keep the molecular pin commands unchanged.

Build `atv_perf` with HF and `-DATV_BUILD_BENCHMARKS=ON`. From the product
root on testbox, use the electronic environment and the CPU build path.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python benchmarks/perf/scf/time_ump2.py "$build/bin/atv_perf" --size 13 --threads 2
```

The script alternates PySCF and `scf.ump2-cpu` for a warmup and five pairs.
It converges a one-electron guess **before** timing and feeds both solvers
the same spin densities. For CUDA, save the script's `stdin` string from
that run in shared scratch as `$seed` using a scratch copy of the script.
Keep its sibling imports available via `PYTHONPATH=benchmarks/perf/scf`.
The file contains two flattened 91 × 91 matrices, alpha then beta, without
a header. Run the paired case from the unpacked double build.

```bash
timeout 110 bin/atv_perf run --case scf.ump2 --variant seeded --size 13 --threads 2 --warmup 1 --repeats 5 --json - < "$seed"
```

The `warm` variant generates its own CPU guess. A shared seed alone cannot
establish equivalent convergence. CPU and PySCF set their gradient thresholds
to 1e-10. CUDA uses different UHF convergence criteria. Report that
limitation alongside the iteration counts and keep the speed verdict open.

## Wilson CUDA negative control

The [original build and GPU commands](cuda-mutation.md) document
`fix-cuda-mutation-build`. For current builds follow the
[landed Wilson replay](#internal-coordinate-minimization). The
[helper](../cuda_mutation.py) build command selects a scratch directory
named `cuda`, which the current builder rejects.
The helper enables MD for `MrecRecorder`. The FIRE launch flags disable MD
and would break the test link. Use the CUDA stub only for listing on testbox.

Read `fix-cuda-mutation-build/final/replay-2ffc23f6d.jsonl` under the evidence
root above. For Wilson revision `614d130bc`, the CPU host record at stage
`built` shows both CUDA objects rebuilt exactly once. The RTX 5090 record at
stage `verified` shows six FP64 baseline passes and six mutant failures at
the pinned assertions. The host step only builds and lists the CUDA tests.
This verification tool has no product row in
[benchmarks/roadmap.toml](../../../../benchmarks/roadmap.toml).

## Through-g RHF integrals and gradients

For `cuda-higher-l-integrals`, resolve the following links in the product
checkout at the reviewed revision. For the landed CPU and CUDA states use
`git show b3bba8e56:benchmarks/roadmap.toml` from either worktree.
Read each row's `cpu` and `cuda` fields separately. The CPU Rys comparison
is a reference for device ERIs. Molecular timings do not cover standalone
transform or integral benchmarks.

| Backend state by capability | Evidence at `b3bba8e56` |
| --- | --- |
| [hf.spherical](../../../../benchmarks/roadmap.toml#L423-L431) and [hf.device_eri](../../../../benchmarks/roadmap.toml#L473-L481) | PySCF coefficients and contracted blocks in `regressions/scf/rhf/rhf_high_l.jsonl`, plus CUDA `HermiteIntegrals` comparisons and the signed-index negative control |
| [hf.rhf.energy](../../../../benchmarks/roadmap.toml#L139-L149) and [hf.rhf.gradient](../../../../benchmarks/roadmap.toml#L151-L161) | CPU and RTX 5090 replay of the first 14 molecular records against PySCF 2.15.1, including both ZnH₂ conventions |

Under the evidence root above, open
`cuda-higher-l-integrals/final/merge-b3bba8e56.jsonl`. The first line holds
build commands and job references. Use the GPU retry for timings and read
JSON by field name. The earlier filter assumed a fixed key order.

From the product root, follow `regressions/scf/rhf/REFERENCE.md` under
“Orbital g shells and RHF first derivatives” for pin regeneration, unit
conversion and component limits. Build `regressions/scf/rhf/rhf_high_l.cpp`
twice with HF enabled and link both clients to `atomiverse`. Use C++20 for
CPU and CUDA C++20 for GPU (`-DCMAKE_CUDA_ARCHITECTURES=80`). The client
selects CUDA via `__CUDACC__`. Linking the C++ build to a CUDA library
alone still exercises CPU. Count Cartesian AOs for the 215-AO dense limit.

With the CUDA extension loaded, run
`python -m pytest -q python/tests/test_scf.py::TestRHF::test_basis_round_trip`.
Check `RHF` and `CudaRHF` with `def2-TZVPPD` (nine spherical g functions)
and `def2-TZVPPD-Cartesian` (15 Cartesian). ZnH₂ has 101 and 119 AOs
respectively. The C++ Cartesian identifier is `BasisSet::Def2TZVPPDCartesian`.

## Internal-coordinate minimization

In the product checkout see “Internal / redundant internals” in
[Optimization](../../../../docs/roadmap/optimization.md) and
`optimization.internal-coordinates` in the [benchmark catalog](../../../../benchmarks/roadmap.toml).
Use `Minimize::set_optimizer_ref` with `InternalCoordinates` on one rank
with a fixed cell.

Open `.tack-autodev-evidence/atomiverse-finish/speed-internal-coordinates/final/confirm-02a63d3f6.jsonl`
beside the verification worktree. At landed revision `02a63d3f6`, CPU
passed the nine OpenMM cases (`verifycpu`, `cpu`). CUDA passed the three
precision suites and FP64 replay (`gpu`, `evaluate`, `minimize`, `host`).
For negative controls follow `vnc` on a scratch archive of the tested HEAD.
Reuse `cuda_mutation.py` for the six Wilson mutations, then restore the
source files before the separate retry mutation. For both builds use
`nc-double` and scope `GIT_DIR=$(git rev-parse --absolute-git-dir)` and
`GIT_WORK_TREE=$PWD` from the clean product checkout to the packaging
command so it can resolve the affected tests. Check `fail` and `failgate`
for the intended assertion failures.

Use the [case instructions](../../../../regressions/minimizer/internal-coordinates/REFERENCE.md)
for pin regeneration, input order and component tolerances. The FIRE
launch hook omits these clients. In the product checkout, link the case's
`cpu.cpp` as `verify_internal` and `cuda.cu` as `verify_cuda` against
`atomiverse` in their respective FP64 builds. The archived commands reference disposable
project include hooks. Enable MD for
the CUDA unit test link. Enable `ATV_BUILD_BENCHMARKS` for `atv_perf`.
For each unpacked precision build set `gpu` to its directory and `tar` to
its archive. Run `ctest --test-dir "$gpu" -j 1 -R "$(cat "$tar.tests")" --no-tests=error`.

Feed the nine initial records on stdin to each minimization. Use both
geometries per case for CUDA evaluation. Keep stderr for stop reasons and
metrics. Leave logging enabled. Parse stdout
by the stage names below so a timestamp cannot be read as a number.

| Command | Input rows | Expected stages per row |
| --- | ---: | --- |
| `verify_internal` | 9 | `initial`, `minimum`, `replay` |
| `verify_cuda` | 18 | `evaluate` |
| `verify_cuda minimize` | 9 | `evaluate`, `minimum`, `replay` |
| `verify_cuda host` | 9 | `evaluate`, `minimum`, `replay` |

Require successful exits and complete records. Compare energies, forces
including anchor reactions, and all six virial components to the pins.
Compare device and host criteria at the first stop and resolve position
differences modulo the 20 Å cell.

## Periodic KRHF Fermi filling

See “k-point periodic RHF” in [Hartree–Fock](../../../../docs/roadmap/hartree-fock.md).
The broader `hf.periodic.krhf` entry in the [benchmark catalog](../../../../benchmarks/roadmap.toml)
tracks separate coverage. For landed revision `eb5c927d8` open
`.tack-autodev-evidence/atomiverse-finish/krhf-fermi/final/confirm.jsonl`
beside this worktree. CPU (`rCPU`) and FP64 CUDA (`rgpu`) passed both
Frame overloads on 15 H₂ cases and displaced H₄. See `rdouble`, `rmixed`
and `rsingle` for CUDA unit builds.

Regenerate the PySCF 2.15.1 pins using the [periodic HF instructions](../../../../regressions/scf/periodic-hf/REFERENCE.md)
and compare all 16 records (`rpin`, `analysis`). The [client](../../../../regressions/scf/periodic-hf/krhf-fermi.cpp)
embeds the expected values. Link it against `atomiverse` as `check_krhf`
with `-DATV_BUILD_HF=ON`. In the CUDA build set the source language to
CUDA and use `-DCMAKE_CUDA_ARCHITECTURES=80`. Compiling the .cpp as C++
silently omits the device checks guarded by `__CUDACC__`. Run
`"$build/check_krhf"` without arguments in each FP64 build and check its exit
status. The `rnc` control substitutes internal energy for free energy and
must fail the positive-width A check.

Pass `sigma_ha` last to standalone `KRHF`. Zero selects integer filling.
Positive widths require the default stages and criterion. Nested CUDA
accepts only integer filling.

## Standalone plane-wave PZ81

The [PZ81 row](../../../../docs/roadmap/dft.md) is partial on CPU and CUDA.
Both passed Γ energy, forces and six analytic stress components for skew
Al₂ RKS and magnetic H₃ UKS with Fermi–Dirac occupations, plus fixed
fully polarized H₂ with an empty beta channel. Keep the paired VWN5
controls for Al₂ and H₃. See [QE 7.6 decks and limits](../../../../regressions/pw/pz81/REFERENCE.md)
and `dft.pw.pz81` in [benchmark coverage](../../../../benchmarks/roadmap.toml).

Use the merged product checkout with PW enabled. For the Python selector
use `python/tests/test_pw.py`. Replay the five rows through
`atv_adapter` in `benchmarks/periodic/adapters.py`. Set `ATV_BENCH_PERIODIC`
to the CPU `atv_periodic_dft` executable and `ATV_BENCH_PERIODIC_CUDA` to
`atv_periodic_dft_cuda` on the GPU host. For fresh pins on testbox, copy the
entire `qe-inputs` tree into item scratch first. The pin command in the
reference writes `qe.out` beside each input. Point both `--inputs` and
`--output` into scratch and put the plane-wave oracle bin directory
first on PATH for that command.

Under `.tack-autodev-evidence/atomiverse-finish/pw-standalone-pz81/`,
see `verify-0ad3a719a-recheck.jsonl` for CPU and RTX 5090 verification
and `recheck-4b1564f4a.jsonl` for the landed repair. The skew Al₈ timing
cell is separate from the five accuracy decks.

## Plane-wave stress with an initially empty minority

For `speed-pw-empty-spin-stress`, read the [DFT roadmap](../../../../docs/roadmap/dft.md)
under `pw-analytic-stress-cpu-empty-spin`. The broader checklist remains open.
The [periodic PW benchmark](../../../../benchmarks/roadmap.toml) entry
`dft.pw.periodic` covers different decks.

| Backend | Scope and evidence |
| --- | --- |
| CPU | Verified analytic LSDA stress at Γ and 2×2×2 for fixed, Fermi–Dirac, Gaussian and MP1 filling. Nine archived and nine regenerated QE 7.6 comparisons passed with compact orbital FFTs at `69f5dd8f0`. |
| CUDA | Analytic empty-seed stress remains open. CUDA MP stress uses numerical strain. This CPU replay provides no device evidence. |

Use the product checkout at the merged revision for
`regressions/pw/empty-spin/REFERENCE.md`. On testbox build `atv_tests empty_probe`
with PW enabled, CUDA off and `affected`. For a focused rerun use
`PwFinalState|PwStress|DensityBuilder`.
The minimizer targets above omit this client. Link `probe.cpp` as C++20
against `atomiverse`. It calls `ATV::cpu::pw::PW::stress` and `forces`
on separate inputs and checks the analytic final state.

Follow the case's `decks.py --stable`, QE capture and `check.py` instructions
with one OpenMP and BLAS thread. Use separate output directories for
archived and fresh pins. Keep the explicit crystal Γ point for fixed H₂.
An empty seed can produce signed MP1 tails. Check negative minority
populations for MP1, positive for Fermi–Dirac and exact zeros for fixed
and Gaussian, alongside both strain steps. The .04 Ry MP1 mesh is excluded.

For the negative control, disable empty-seed MP1 in `qualifies_mp_tensor`.
Keep the object containing `main` from `probe.cpp` when relinking with the
mutated stress object before the static library. Require the .025 Ry Γ
MP1 check to exit 1 with `no analytic final state`. A link failure proves nothing.

See `speed-pw-empty-spin-stress/final/confirm-69f5dd8f0.jsonl` under
`.tack-autodev-evidence/atomiverse-finish/` beside the verification worktree.
Use `verify-0af7a11a7.jsonl` in the same item for the independent replay.
Keep H8 and H16 timing cells separate from the nine accuracy decks. Both
showed energy discrepancies against QE that also occurred on dev.

## Spin-conserving UHF TDA

Read the [excited-states roadmap](../../../../docs/roadmap/excited-states.md)
row **Spin-conserving CIS / TDA (UHF)** in the product checkout at merge
`b25bac1ba`. The verification checkout predates that row. The
[benchmark catalog](../../../../benchmarks/roadmap.toml) entry
`excited-states.uhf-tda` tracks adapter coverage separately.

Both backends support up to 512 singles. See
`.tack-autodev-evidence/atomiverse-finish/uhf-tda/final/confirm.jsonl`
beside the verification worktree for the confirmation of `fe96a07d9`.

| Backend | Verified behavior | Evidence steps |
| --- | --- | --- |
| CPU | All 30 triplet O₂ and 22 doublet H₂O⁺ roots matched PySCF 2.15.1. The wrong-exchange control failed as intended. | `pins`, `cpucheck` |
| CUDA | RTX 5090 double, mixed and single replays passed on both molecules. The duplicate-vector control detected unit overlap. | `gpu`, `compare` |

In the product checkout, follow the pin commands and checks in
`regressions/scf/tddft/REFERENCE.md` under “Spin-conserving UHF TDA”.
With `-DATV_BUILD_HF=ON`, link `regressions/scf/tddft/uhf-tda.cpp` as
`replay` against `atomiverse` using C++20. For CUDA compile that source
as CUDA C++20 with `--expt-relaxed-constexpr` and architecture 80.
Run `./replay o2` and `./replay water` from the executable directory.
The client calls `UHF::run(frame)`, then `TDA<UHF>::run(n_states)` and
`amplitudes()`. CUDA prints six device lines before the CPU record.

Use the client's coordinate precision for both solves and the diagnostic
overlap matrix. Single mode rounds coordinates to float. Keep the PySCF
pins unchanged. Compare degenerate groups by summed strengths and aligned
spin subspaces. The separate orbital diagnostic supplies the projector
and principal-angle checks. Use the absolute strength bound only for
the groups marked forbidden by negative sizes.

The registered case in `benchmarks/perf/scf/uhf_tda.h` uses one water
cation. The 32-hydrogen, 511-single profile in `uhf-tda/head.jsonl` used
a separate client. These runs cannot substitute for one another.

## Constrained constant-potential electrodes

`cuda-const-pot-bo` was verified at `4999a6cc1` and handed over for integration.
Read the [electrode roadmap](../../../../docs/roadmap/electrodes.md) at the
revision under review for backend availability. The five rows cover BO
Cholesky, per-electrode Ψ and η, constant charge, electroneutrality, and
electrode forces and charging work. Check [benchmark coverage](../../../../benchmarks/roadmap.toml)
separately under `electrodes.*`.

At that head, CPU and RTX 5090 FP64 each passed all 24 public MD records
against the closed form and passed direct parity. The CPU MPI halo check
also passed. See `cuda-const-pot-bo/verify-4999a6cc.jsonl` under
`.tack-autodev-evidence/atomiverse-finish/` beside the verification worktree.

In the feature checkout, follow “Constrained Gaussian BO minimum through MD”
in `regressions/md/constant-potential/REFERENCE.md`. Use its standalone
`verify_bo` project include with `-DATV_BUILD_MD=ON`. The minimizer
include in this skill does not define that target. Define `BO_CUDA` only
for the FP64 CUDA client. Both clients register the solve on
`md::Phase::pre_force` at order −50 before calling `MD::run`. Keep the
pressure request on CUDA so the virial is available at initialization.

Save each client's stdout separately. From the feature checkout root,
pass CPU first and CUDA second. A single file checks the pins alone.
Expect 24 distinct records per backend across six controls, two step
counts and two force modes.

```bash
python3 -B regressions/md/constant-potential/check_const_pot_bo.py cpu.out cuda.out
```

The reversed potential, omitted neutrality and late solve controls must
each fail the checker independently. If affected tests include the application
suites, build `test_app_cli_args`, `test_app_input_script` and
`test_app_interpreter_locator` alongside `atv_tests`.

Profile `md.const-pot-bo-cuda` with `nsys profile --cuda-graph-trace=node`
to expose individual kernels. Save the SQLite trace for offline analysis.
Use `md.const-pot-bo-cpu` for the matching CPU run.

## Variable-cell relaxation (cuda-cell)

At merge `75eac573f`, run `molci roadmap find "Variable-cell"` in the
product checkout. Read CPU and CUDA state from the
[iso, aniso and joint row](../../../../docs/roadmap/optimization.md#L23)
(`optimization/variable-cell-iso-aniso-joint-atom-cell`). Triclinic relaxation
has a separate row. See [benchmark coverage](../../../../benchmarks/roadmap.toml#L673-L700)
for `cell-iso`, `cell-aniso` and `cell-joint`.

The [public replay](../../../../regressions/minimizer/cell-relax/REFERENCE.md#public-fp64-replay)
uses C++ `Minimize::set_optimizer_ref` and `Minimize::run(frame, budget)` with
`IsotropicCellRelax`, `AnisotropicCellRelax` and `JointIsotropicRelax`.
Use C++ for CUDA. Python exposes the cell optimizers on CPU.
For head `c56dfecd8`, see `.tack-autodev-evidence/atomiverse-finish/cuda-cell/final/confirm.jsonl`
beside the verification worktree. The `cpu` record covers the CPU replay,
`autodev-cuda-cell-cuda-confirm-c56df` covers CUDA and `parity` checks both.

Build `regressions/minimizer/cell-relax/replay.cpp` as a standalone
`cell_replay` linked to `atomiverse` with MINIMIZER, POTENTIALS and NEIGHBOR
enabled. Use C++20 on CPU and CUDA C++20 with `CELL_CUDA` on GPU. Include
the client in all three CUDA target lists. The FIRE launch targets omit it.
On testbox a CUDA driver stub suffices for test discovery only. Use the
CPU build for the device-free replay and benchmark.

In each FP64 job set `build` to its configuration directory and `rows` to
a distinct shared scratch file. Keep logging enabled and capture data rows
from the product root.

```bash
set -o pipefail
OMP_NUM_THREADS=1 "$build/cell_replay" | grep -E '^[a-z_]+ [0-9]+ ' > "$rows"
```

After the jobs, run `python3 -B regressions/minimizer/cell-relax/check.py < "$rows"`
on each file. Require all 13 cases against OpenMM and analytic endpoints.
Compare CPU and CUDA by case at 1e-9 relative per nonzero component.
Require exact zeros, unchanged axes, stop counts and verdicts.
For mixed and single run `"$build/cell_replay" --combined-only` on the GPU.
The stop and NaN guard checks must end at step one even with a 2⁴⁰ budget.

## Damped Coulomb, Hirshfeld charges and canonical Monte Carlo

Resolve the links in the product checkout on dev (checked at `651f909cc`).
Read the CPU and CUDA columns of each method row for availability.
The benchmark links track coverage separately. Confirmation paths below
are relative to `.tack-autodev-evidence/atomiverse-finish/` beside this worktree.
Each file records the commands for both backends at the indicated head.

| Feature and CPU/CUDA rows | Benchmark coverage | CPU and CUDA confirmation |
| --- | --- | --- |
| [DSF and Wolf](https://github.com/MolCrafts/Atomiverse/blob/dev/docs/roadmap/force-fields.md#L110-L111) | [Coulomb](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/roadmap.toml#L54-L72) | `0b8f711bc` · `damped-coulomb/final/confirm-0b8f711bc.jsonl` |
| [Gaussian Hirshfeld](https://github.com/MolCrafts/Atomiverse/blob/dev/docs/roadmap/multiscale.md#L17) | [Stockholder charges](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/roadmap.toml#L804-L811) | `9e4818814` · `hirshfeld/final/confirm.jsonl` |
| [NVT translations and rollback](https://github.com/MolCrafts/Atomiverse/blob/dev/docs/roadmap/sampling.md#L14-L15) | [NVT and transactions](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/roadmap.toml#L813-L831) | `4f748500a` · `cuda-mc/final/confirmation.jsonl` |

Use each case's client targets in place of the minimizer targets.
On testbox the driver stub in `/tmp/atv-nogpu` is for CUDA test discovery
with `ctest -N` only. Run CPU clients from the CPU build. Run CUDA clients
on the device and assess the retained output offline.

### Damped Coulomb

Use the [replay.cmake instructions](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/damped-coulomb/REFERENCE.md#public-replay)
for `PairCoulDSF` and `PairCoulWolf` through `Evaluate::run(frame)`.
Run `"$build/damped_replay"` on CPU and `"$build/damped_replay_cuda"` in
FP64 on CUDA. Keep logging enabled. Preserve raw output and separate
startup warnings from JSON objects before parsing. Require 68 distinct
(style, alpha, case) keys matching the LAMMPS 20250722 pins on each backend.
Compare energy, every force and virial component against the pins and
between backends. Removing self energy must break the comparison.

### Gaussian Hirshfeld charges

Link [check.cpp](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/multiscale/hirshfeld/REFERENCE.md#public-replay)
as `check_hirshfeld` against `atomiverse` with HF enabled and CUDA architecture
80 for the GPU build. Run `OMP_NUM_THREADS=8 "$build/check_hirshfeld"`.
The C++20 client calls `ATV::cpu::hirshfeld_charge(frame, grid, beta)`
and adds `ATV::cuda::hirshfeld_charge` under `ATV_HAS_CUDA`. Both use FP64
for this calculation in all storage modes. Check all seven fixtures
including PySCF 2.15.1. The denominator controls must fail both charge
and conservation checks. Record cold CUDA startup separately from warm
rechecks if discovery or first execution times out.

### Canonical translations and rollback

Link [nvt.cpp](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/mc/metropolis/nvt_transaction/REFERENCE.md)
as `verify_nvt` against `atomiverse` with MC, EVALUATE, NEIGHBOR and POTENTIALS.
For CUDA compile it as CUDA C++20 with `NVT_CUDA` and include `replay_trace.cu`.
Run `"$build/verify_nvt"` on CPU and FP64 CUDA. Check both `cpu::mc::MC::run`
and `cuda::mc::MC::run` against the decision stream from the LAMMPS pins.
Check every trial in the 200,000-trial chain and the 32-trial 17-dimer case.
Rejecting every move must fail at the first required commit. Use Evaluate
on a copy for boundary forces and virial and compare by tag.
Run `"$build/verify_nvt" --rebuild` in each CUDA precision to check rollback
after a neighbor rebuild and the final reader sample on continuation.

## LINCS, molecular dispersion and induced dipoles

Read current backend states from the linked roadmap rows. Both CPU and
single-GPU CUDA passed the FP64 replays below at the listed revisions.
The DFT table separates molecular, GPW and CUDA coverage. These molecular
checks establish only the observables below. Evidence paths start at
`.tack-autodev-evidence/atomiverse-finish/` beside this worktree.

| Backend states | Benchmark coverage | Landed head and confirmation |
| --- | --- | --- |
| [LINCS](https://github.com/MolCrafts/Atomiverse/blob/dev/docs/roadmap/molecular-dynamics.md#L100) | [Constraints](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/roadmap.toml#L715) | `fd6de7e34` · `cuda-lincs/final/confirm-fd6de7e34.jsonl` |
| [XDM](https://github.com/MolCrafts/Atomiverse/blob/dev/docs/roadmap/dft.md#L933) | [Molecular XDM](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/roadmap.toml#L602) | `4167148ab` · `mol-xdm/final/confirmation-4167148ab.jsonl` |
| [D3-BJ](https://github.com/MolCrafts/Atomiverse/blob/dev/docs/roadmap/dft.md#L927) | [D3(BJ) forces](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/roadmap.toml#L624) | `e447b0fce` · `cuda-d3bj/final/confirm.jsonl` |
| [PIM SCF](https://github.com/MolCrafts/Atomiverse/blob/dev/docs/roadmap/force-fields.md#L119) | [Induced dipoles](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/roadmap.toml#L905) | `357f0150b` · `cuda-pim-scf/final/confirmation.jsonl` |

### LINCS

Build [client.cpp](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/dynamics/lincs/REFERENCE.md)
with MD enabled against `atomiverse` as C++20 for CPU and CUDA C++20 for GPU.
Generate the OpenMM Reference pins with `tools/openmm_oracle/pin_lincs.py`.
Feed the linked stdin format to both clients for `MD::run` with `FixLincs`.
Include the periodic image, ring, 1–3 constraint and rotating square.
Check positions, velocities and virial at orders 1, 4 and 8. Verify that
exhausting the iteration budget throws and reversing the projection sign
breaks the replay.

### Molecular XDM

With HF enabled and CUDA architecture 80, use the
[postg export and replay](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/scf/dispersion/molecular-xdm/REFERENCE.md).
Set `r=regressions/scf/dispersion/molecular-xdm` and pass
`-DCMAKE_PROJECT_Atomiverse_INCLUDE="$PWD/$r/client.cmake"` to the build.
Both targets use C++20. The include selects `XDM_CUDA` for the device client.
With PySCF available and `atoms` pointing to the exported splines, run
`OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python "$r/check.py" "$gpu/molecular_xdm" "$atoms" "$gpu/molecular_xdm_cuda"`.
Check `XDM::run(frame, determinant)` on the three neutral H/O STO-3G
fixtures and their translations and rotations. Forces hold parameters
fixed and exclude density response. Record cold JIT time separately.
Cold startup took 17–34 seconds in verification, exceeding the 10-second
unit budget. Preserve any timeout alongside the warm result.

### Molecular D3(BJ)

Use the [BJ records](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/scf/dispersion/molecular-d3-bj/REFERENCE.md#public-replay)
with the shared `regressions/scf/dispersion/molecular-d3-zero/evaluate.cpp`.
Link against `atomiverse` as C++20 and CUDA C++20. Pass
`bj s6 s8 a1 a2 cn_cutoff pair_cutoff` to select `scf::D3BJ` through
`Evaluate::run`. Supply coordinates in Å and cutoffs in Bohr. Keep logging
enabled and separate startup messages from records. Replay both PBE and
ωB97M. Only oxygen Fy in mirrored `pyscf_water.xyz` and its +1.25 Å y
translation uses the documented symmetry bound on each backend.
Reflection exchanges the hydrogens and reverses Fy at the fixed oxygen.

### PIM induced dipoles

Build [pim-scf.cpp](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/md/polarizable/REFERENCE.md)
as `verify_pim` against `atomiverse` with MD and Evaluate enabled.
Use C++20 for CPU and CUDA C++20 with `PIM_CUDA` for the device.
Run the following from the product root with `build` set to each
unpacked or local FP64 configuration.

```bash
python3 -B tools/metalwalls_oracle/inputs/metalwalls/pim-induced-dipole-bulk/closed_form_check.py | "$build/verify_pim"
```

Check metal-unit `Evaluate::run` and four-step `MD::run`, including
the induced moments and fixed-point residual. Keep the archived
MetalWalls and closed-form checks separate from disordered bulk timing.

## Restricted CCSD energy

Read the CCSD row in [Post-HF](../../../../docs/roadmap/post-hf.md) and
`regressions/scf/coupled-cluster/REFERENCE.md` at `614520ce1`.
[Benchmark coverage](../../../../benchmarks/roadmap.toml) uses `post-hf.rccsd.energy`.

| Backend | Verified scope |
| --- | --- |
| CPU | `cpu::scf::CCSD<Rhf>::run` passed Jacobi and DIIS for H₂ and water against PySCF 2.15.1, plus helium with zero virtual orbitals. |
| CUDA | Partial. Standalone `cuda::scf::CCSD{mf}.run(frame)` passed the same energy cases with unshifted all-electron RHF. Frozen orbitals are rejected. |

Enable HF and link `regressions/scf/coupled-cluster/ccsd-cuda.cpp` against
`atomiverse` as C++20. For CUDA use CUDA C++20, architecture 80 and CUDA
12.4 or later for conditional graphs. The confirmation called the scratch
target `verify_ccsd` without arguments. The minimizer include does not
define it. Check the exit status after both backend comparisons, amplitude
stopping and iteration-limit checks. The result uses Hartree and the mutable
Frame stores total energy in eV.

Regenerate each pin with `geom=h2` and then `geom=water` in the PySCF environment.

```bash
python tools/pyscf_oracle/pin_scf.py ccsd --geom "$geom" --basis sto-3g --cart --charge 0 --spin 0 --conv-tol 1e-12
```

See `cuda-ccsd/final/confirm.jsonl` under `.tack-autodev-evidence/atomiverse-finish/` for the
CPU and CUDA commands and `cuda-ccsd/verification.jsonl` for the earlier exchange control at `8a18a27b6`.

## Langevin and electric field under rRESPA

Read the rRESPA row in [Molecular dynamics](../../../../docs/roadmap/molecular-dynamics.md)
and `regressions/md/respa-fixes/REFERENCE.md` at `af1cc8c62`.

| Backend | Verified scope |
| --- | --- |
| CPU | Partial, single rank. `MD.set_respa(loop, levels)` supports outer-level translational Langevin and constant field. |
| CUDA | Partial, single GPU. The same placement rules and continued trajectories passed all 40 LAMMPS 20250722 pins and FP64 parity. |

Use MD and `-DCMAKE_PROJECT_Atomiverse_INCLUDE=$PWD/benchmarks/compare/respa-fixes/clients.cmake`.
Run `respa_cpu` and `respa_cuda` separately. Keep raw logs and extract JSON
lines starting with `{` for replay. Generate the ramps with
`python tools/lammps_oracle/pin_respa_fixes.py --ramps "$scratch/ramps.npy"`
in the LAMMPS environment. From the product root run the comparison offline.

```bash
python benchmarks/compare/respa-fixes/replay.py "$scratch/ramps.npy" "$scratch/cpu.jsonl" "$scratch/cuda.jsonl"
```

Check all 13 kicks within each backend and compare stochastic moments across
engines. For placement run `bin/compare_lammps_units --gtest_filter=LammpsUnitsRespaRules.*`
from the benchmark build. Langevin requires outer `post_force`. Explicit
wrong placement and standalone NoseHoover must still fail.
See `respa-fixes/final/confirm-af1cc8c62.jsonl` and `respa-fixes/final/trajectories.jsonl`
under `.tack-autodev-evidence/atomiverse-finish/`.

## Gasteiger–Marsili charges

See the Gasteiger row in [Multiscale](https://github.com/MolCrafts/Atomiverse/blob/dev/docs/roadmap/multiscale.md#L17)
and `forcefield.gasteiger` in [benchmark coverage](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/roadmap.toml#L106-L115).
Run from the landed product checkout with the matching staged Python package.
Build `_atomiverse` with PYTHON, SEMIEMPIRICAL and EVALUATE enabled.
Use the CPU extension on testbox and the corresponding CUDA extension on the card.

| Backend | Landed evidence at `79e6959aa` | Replay |
| --- | --- | --- |
| CPU | Done. Both public paths passed all eight AmberTools 26.0 cases. | `python -m regressions.multiscale.gasteiger.check` |
| CUDA | Done. Both paths passed the same pins and CPU parity in double, mixed and single builds. | `python -m regressions.multiscale.gasteiger.check --cuda` |

The default replay selects CPU even with a CUDA build. The flag selects
`device="cuda"` for both `GasteigerCharges.assign(mol)` and
`Evaluate.run(frame)`. Use one connected explicit-hydrogen graph with
distinct bonds and a GPU supporting cooperative launch. Check GAS labels
in graph order and the molecular total as well as individual charges.
See [the AmberTools pins and tolerances](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/multiscale/gasteiger/REFERENCE.md)
and `gasteiger/final/confirm79.jsonl` under the run evidence root.

## Thermal GFN1 handover

Replay instructions for `gfn1-fermi` at `bb03043d8` apply only to that
checkout. Keep the [landed GFN1 row](https://github.com/MolCrafts/Atomiverse/blob/dev/docs/roadmap/semiempirical.md#L71)
separate. See `gfn1-fermi/verify-bb03043d8.jsonl` under the run evidence root.

Enable SEMIEMPIRICAL and EVALUATE. The verification build attached
`thermal.cpp` as `thermal_cpu` and `thermal.cu` as `thermal_cuda` from
`regressions/semiempirical/gfn1-xtb`, each linked to `atomiverse` through
a scratch CMake project include. These targets are absent from the default
build. Both clients pass kelvin as the third GFN1 constructor argument.
Use the xtb 6.8.0 thermal pins in that directory's REFERENCE.md.
On testbox, run the CPU client against all 16 pins.
On the card, record the double build's `thermal_cuda` output in pin order
using the same atom counts, temperatures and Z/xyz rows as the checker.
Keep extra parity probes separate. Back on testbox, pass the 16 raw
`GFN1 ` lines on stdin and the CPU executable second.

```bash
check=regressions/semiempirical/gfn1-xtb/check_thermal.py
python3 "$check" "$build/thermal_cpu"
python3 "$check" - "$build/thermal_cpu" < "$scratch/thermal_cuda.txt"
```

For the archived numeric JSON arrays in `thermal_cuda.jsonl`, restore
the `GFN1 ` prefix and space-separated fields for the first 16 rows.
The CPU executable supplies the denominator for energy and every force
component. Omitting it checks only the pins. If testbox discovery needs
`libcuda.so.1`, use the toolkit stub there only. Keep it out of the GPU job.

## Direct RPA, RRHO and single-grid Γ GPW

Use the product checkout at the tested revision. The linked roadmap rows own
backend status. The [benchmark catalog](../../../../benchmarks/roadmap.toml)
tracks coverage separately under `excited-states.direct-rpa`, `rrho` and
`dft.gpw.periodic`. Evidence paths below start at
`.tack-autodev-evidence/atomiverse-finish/`.

| Landed feature and roadmap | CPU evidence | CUDA evidence | Confirmation |
| --- | --- | --- | --- |
| [Direct RPA](../../../../docs/roadmap/excited-states.md) | Verified H₂ and water against PySCF 2.15.1 | Verified FP64 energies, trace and all singlet roots against CPU and PySCF | `cuda-rpa/final/d0e8ba0d3.jsonl` |
| [RRHO thermochemistry](../../../../docs/roadmap/molecular-dynamics.md) | Verified five PySCF 2.15.1 geometries | Verified the same five, including an isolated atom and an unstable stretch, against CPU and PySCF | `cuda-rrho/final/9020ca831.jsonl` |
| [Γ RKS PBEsol](../../../../docs/roadmap/dft.md) | Partial. H₂ and water dimer passed CP2K 2026.2 energy, forces and diagonal stress | Partial. The same single-grid cases passed CP2K and FP64 CPU parity | `gpw-gamma-pbesol-force-parity/final/confirm.jsonl` at `b2b06c2c7` |
| [Γ UKS screening](../../../../docs/roadmap/dft.md) | Partial. Four H₃ functionals passed CP2K 2026.2 signed levels and derivatives | Partial. H₃ passed the same checks and CPU parity. Empty-β H₂ passed eight CPU level comparisons | `gpw-uks-screening-parity/final/confirm.jsonl` at `a5e5d8af1` |

Link standalone clients to `atomiverse` as C++20 for CPU and CUDA C++20
for GPU. The minimizer targets do not build these clients. Use CUDA
architecture 80 for HF and GPW.

### Direct RPA

Enable `ATV_BUILD_HF`. Run `regressions/scf/green-function/direct-rpa.cpp`
without arguments. Define `RPA_CUDA` in the CUDA build or the client only
checks CPU. Run closed-shell `RHF::run(frame)` before `DirectRPA<RHF>::run()`.
The directory's REFERENCE.md gives both Cartesian STO-3G pin commands.
Check the exit status, including the invalid-reference checks.

### RRHO thermochemistry

Enable `ATV_BUILD_VIB`. Compile `regressions/response/vibrations/fd_hessian.cpp`
twice. The compiler selects the backend through `__CUDACC__`. Give the
checker executable paths in CPU then CUDA order. It supplies `--rrho`
and the thermal inputs to each client and checks `Hessian::run(frame)`
results against `rrho_pyscf.jsonl`.

```bash
python regressions/response/vibrations/check_rrho.py "$cpu_client" "$cuda_client"
```

### Γ GPW

Enable `ATV_BUILD_GPW`, HF and PW. Use the two replay sections in
`regressions/gpw/pbe-family/REFERENCE.md`.

* For RKS compile `pbesol.cpp` separately for each backend. Feed each
  executable one deck on stdin, first the atom count and then one
  `Z x y z` row per atom in Bohr from `tools/cp2k_oracle/inputs/gpw-d2/`
  (`off.inp` and `water_off.inp`). The client checks Frame publication.
  Compare the printed `GPW_PBESOL` energy, signed forces and diagonal
  pressures to `pbesol.jsonl` and between backends using the reference limits.
* For UKS enable `ATV_BUILD_BENCHMARKS` and build `atv_periodic_dft`.
  From the repository root with `gpu` set to the unpacked double build,
  use the dual-backend executable for both participants.

```bash
export OMP_NUM_THREADS=8
export ATV_BENCH_PERIODIC="$gpu/bin/atv_periodic_dft"
export ATV_BENCH_PERIODIC_CUDA="$ATV_BENCH_PERIODIC"
python -m benchmarks.periodic.gpw_uks_levels --cuda
```

For CPU alone point `ATV_BENCH_PERIODIC` at the CPU executable and omit
`--cuda`. The module checks signed α HOMO, β HOMO and β LUMO after
both `run(frame)` and `forces(frame)` for H₃. Replay H₂ separately using
“Empty β at default screening” in REFERENCE.md. CP2K pins its energy.
The eight spin levels use CPU as the reference.

## Molecular TS and fixed-cell distance minimization

Read the linked roadmap rows on dev for current scope. The evidence paths
below are relative to the Atomiverse finish evidence directory. Both
replays passed on CPU and FP64 CUDA at the listed revisions.

| Feature state | Benchmark coverage | Confirmed revision and evidence |
| --- | --- | --- |
| [Molecular TS](https://github.com/MolCrafts/Atomiverse/blob/dev/docs/roadmap/dft.md#L931) | [dft.ts.forces](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/roadmap.toml#L683) | `d5c9e3014` · `mol-ts/final/replay.jsonl` |
| [Constrained opt](https://github.com/MolCrafts/Atomiverse/blob/dev/docs/roadmap/optimization.md#L25) | [optimization.distance](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/roadmap.toml#L4) | `147b0c808` · `distance-constraints-opt/final/results.jsonl` |

Link each standalone C++20 client to `atomiverse` in separate CPU and CUDA
builds. Set `client` to the resulting executable for each run.

### Molecular Tkatchenko–Scheffler dispersion

Enable `ATV_BUILD_HF` and build
[`evaluate.cpp`](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/scf/dispersion/molecular-ts/evaluate.cpp).
Compile the CUDA copy as CUDA C++20 with `-DTS_CUDA` and architecture 80.
From the product root, give each process one XYZ deck in Bohr.

```bash
for deck in tools/pyscf_oracle/mol_ts/inputs/*.xyz; do
  "$client" < "$deck" || exit 1
done
```

Check `TkatchenkoScheffler::run(frame)` for isolated neutral H/C/O
RHF/STO-3G systems. The client prints values for comparison. Use the
[pin and column instructions](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/scf/dispersion/molecular-ts/REFERENCE.md)
and adjacent `pins.jsonl`. Compare the correction with total minus bare RHF
energy and relaxed forces with total minus bare forces. Check fixed forces
and volume derivatives separately. The TS row also covers periodic GPW,
which these three decks do not exercise.

### Distance constraints in Minimize

Enable `ATV_BUILD_MINIMIZER` and build
[`minimize.cpp`](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/minimizer/distance-constraints-opt/minimize.cpp).
Compiling as CUDA C++20 selects the device driver. Run `"$client"` without
arguments for the single-rank fixed-cell `ProjectedGradient` replay.
Check four PASS records against the
[analytic and OpenMM cases](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/minimizer/distance-constraints-opt/REFERENCE.md).
The first three stopped at 35, 51 and 35 moves. Each preceding budget
must remain nonterminal and the 2^40 budget must preserve the first stop.
The tilted dimer projects at zero moves without declaring convergence.
For the negative control, `"$client" control` shifts lengths by 0.01 Å.
Require a reported mismatch and exit code 1.
