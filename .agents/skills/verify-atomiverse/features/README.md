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

## ESP fitting, weighted CHARMM and open-shell UMP2

Use the product checkout for the paths below. The links point to the sibling
`decisions` worktree because the verification checkout predates these cases.
Read both backend fields in the linked table at the revision under review.
The verification records cover CPU and RTX 5090 at the indicated feature heads.

| Feature | CPU and CUDA state in [benchmarks/roadmap.toml](../../../../../decisions/benchmarks/roadmap.toml) | Verification evidence |
| --- | --- | --- |
| esp-fit | [mk](../../../../../decisions/benchmarks/roadmap.toml#L745-L752) and [chelpg](../../../../../decisions/benchmarks/roadmap.toml#L755-L762) | [PySCF water replay](../../../../../decisions/regressions/scf/properties/REFERENCE.md#water-esp-replay-with-pyscf-2151) · `esp-fit/verify-a328774b98.jsonl` |
| charmm-weighted-14 | [forcefield.charmm-weighted-14](../../../../../decisions/benchmarks/roadmap.toml#L34-L41) | [LAMMPS replay](../../../../../decisions/regressions/forcefield/charmm-weighted-14/REFERENCE.md#weighted-replay) · `charmm-weighted-14/verify-fe234d060/evidence.jsonl` |
| cuda-ump2 | No UMP2 entry. The [RMP2 row](../../../../../decisions/benchmarks/roadmap.toml#L95-L105) covers restricted references only. See the [UMP2 method row for CPU and CUDA](../../../../../decisions/docs/roadmap/post-hf.md#L17). | [PySCF spin channels](../../../../../decisions/regressions/scf/mp2/REFERENCE.md#open-shell-ump2-spin-channels) · `cuda-ump2/final/merge-7707f6f3d.jsonl` (CPU `cpu2`, CUDA `gpu`) |

Resolve run records under `.tack-autodev-evidence/atomiverse-approved-decisions/`
beside the two worktrees. Use the case-specific build instructions below.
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

For LAMMPS timing in the GPU container, use `/opt/atv-venv/bin/python`
with `/oracle/lib/python3.12/site-packages` on `PYTHONPATH` and
`/oracle/lib` first on `LD_LIBRARY_PATH`. Check that `lammps.lammps()`
starts and reports 20250722 before timing. The mounted interpreter failed
to launch. See `commands` beside the CHARMM evidence for the working retry.

### Open-shell UMP2 energies

Build [ump2-open-shell.cpp](../../../../../decisions/regressions/scf/mp2/ump2-open-shell.cpp)
as a standalone C++20 executable linked to `atomiverse` with
`-DATV_BUILD_HF=ON`. For CUDA use CUDA C++20, `--expt-relaxed-constexpr`
and `-DCMAKE_CUDA_ARCHITECTURES=80`. Include the [CUDA tutorial](../../../../../decisions/docs/tutorial/methods/scf-mp2.md#cuda-open-shell-mp2) target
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

For paired timing use `bin/atv_perf run --case scf.ump2 --variant warm --size 13 --threads 2 --warmup 1 --repeats 3 --json perf.json`.
For the separate PySCF timing comparison, start UHF with
`hf.kernel(dm0=hf.get_init_guess(key="1e"))` to select the same solution.
Keep the molecular pin commands unchanged.

## Wilson CUDA negative control

For `fix-cuda-mutation-build`, run the [build and GPU commands](../../../../../decisions/.agents/skills/verify-atomiverse/features/cuda-mutation.md)
from the sibling `decisions` checkout containing the
[helper](../../../../../decisions/.agents/skills/verify-atomiverse/cuda_mutation.py).
Set `CHECKOUT` separately to the clean internal-coordinates checkout.
The helper enables MD for `MrecRecorder`. The FIRE launch flags disable MD
and would break the test link. Use the CUDA stub only for listing on testbox.

Read `fix-cuda-mutation-build/final/replay-2ffc23f6d.jsonl` under the evidence
root above. For Wilson revision `614d130bc`, the CPU host record at stage
`built` shows both CUDA objects rebuilt exactly once. The RTX 5090 record at
stage `verified` shows six FP64 baseline passes and six mutant failures at
the pinned assertions. The host step only builds and lists the CUDA tests.
This verification tool has no product row in
[benchmarks/roadmap.toml](../../../../../decisions/benchmarks/roadmap.toml).
