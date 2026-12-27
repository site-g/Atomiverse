---
name: verify-atomiverse
description: Verify Atomiverse CPU and CUDA behavior through public drivers and charge fits. Use for constrained constant-potential electrodes, minimizer control, Dimer saddle searches, MK and CHELPG ESP fitting, weighted CHARMM 1–4 interactions, open-shell UMP2 energies, spin-conserving UHF TDA, through-g RHF integrals and gradients, damped Coulomb, Gaussian Hirshfeld charges, canonical Monte Carlo, LINCS, fixed-cell distance minimization, molecular Tkatchenko–Scheffler dispersion, molecular XDM, D3(BJ), PIM induced dipoles, empty-spin PW stress, standalone PW PZ81, restricted CCSD energy, rRESPA fixes, Gasteiger charges, thermal GFN1 replay, direct RPA, RRHO thermochemistry or single-grid Gamma GPW RKS and UKS.
---

# Verify Atomiverse

Read the [feature map](features/README.md) and the selected case's REFERENCE.md
before measuring. The following Bash session proves FIRE on CPU. Each client
builds a fresh Frame from embedded inputs and exits. Independent runs can
share a checkout. Reuse each configuration serially. No server is involved.

## Launch

Start in a testbox job at the clean verification worktree root in Bash with CMake, Ninja,
a C++20 compiler, OpenBLAS, jq and the shared offline dependencies.
Run the CPU blocks in order in one shell. The build log stays in scratch.
A successful launch links all three clients. These targets cover minimizers
only. For other cases use the product checkout and the feature map’s build flags and targets.

```bash
set -euo pipefail
skill="$PWD/.agents/skills/verify-atomiverse"
base=/mdata/lijichen/molcrafts/atv-wt/.tack-autodev-evidence/atomiverse-finish/verifier
build=/tmp/tack-work/atomiverse-unfinished-branches/verifier/cpu
mkdir -p "$base" "$build"
deps=/mdata/lijichen/molcrafts/Atomiverse/.tack/deps
flags=(-DATV_BUILD_MINIMIZER=ON -DATV_BUILD_MD=OFF -DATV_BUILD_MC=OFF
       -DATV_BUILD_VIB=OFF -DATV_BUILD_PATH=OFF -DATV_BUILD_SEMIEMPIRICAL=OFF
       -DCMAKE_PROJECT_Atomiverse_INCLUDE="$skill/clients.cmake")
targets="verify_fire verify_fr verify_fixed"
TMPDIR="$build" CCACHE_DIR="$build/ccache" CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 \
  "$deps/build.sh" "$PWD" "$build" "$targets" '' -DATV_BUILD_CUDA=OFF "${flags[@]}" > "$build/build.log" 2>&1 || { tail -40 "$build/build.log"; exit 1; }
test -x "$build/verify_fire"
```

## Doctor

Check the linked client without starting a simulation. For a different
feature use the target in the [map](features/README.md).

```bash
export LD_LIBRARY_PATH="$deps/rust/lib:${LD_LIBRARY_PATH:-}"
ldd "$build/verify_fire" | tee "$build/doctor.log"
if grep -q 'not found' "$build/doctor.log"; then exit 1; fi
```

## Drive

The CPU replay calls `ATV::cpu::minimizer::Minimize::run`. Keep pipefail
enabled. A printed energy alone cannot establish that later checks passed.

```bash
OMP_NUM_THREADS=2 "$build/verify_fire" 2>&1 | tee "$build/fire.log"
grep -Fx 'cap=0 budget=4 moves=2 E=0.390625 reason=force_converged' "$build/fire.log"
grep -Fx 'cap=0 budget=1099511627776 moves=2 E=0.390625 reason=force_converged' "$build/fire.log"
```

For CUDA use the [GPU instructions](#helpers) below. The same replay calls
`ATV::cuda::minimizer::Minimize::run` when built with FIRE_CUDA.

## Evidence

Record the revision, invocation, dependency check and complete client
output. Resolve input.json and REFERENCE.md from the recorded case at that
revision. For another feature substitute its target, case and log.

```bash
evidence=$(mktemp "$base/cpu-XXXXXXXX.jsonl")
jq -cn --arg commit "$(git rev-parse HEAD)" --rawfile doctor "$build/doctor.log" \
  --rawfile output "$build/fire.log" --arg command "OMP_NUM_THREADS=2 $build/verify_fire" \
  '{commit:$commit,backend:"cpu",case:"regressions/minimizer/fire-quadratic",
    command:$command,doctor:$doctor,output:$output}' > "$evidence"
```

## Cleanup

Keep testbox builds for subsequent steps. Tack removes them at item end.

```bash
jq -e '.output | length > 0' "$evidence"
printf '%s\n' "$evidence"
```

## Helpers

Launch invokes the shared executable build.sh. For the Wilson negative
control see [cuda_mutation.py usage](features/cuda-mutation.md).
[clients.cmake](clients.cmake) adds standalone clients through CMake's
project include hook without registering tests. For unit checks see
[atomiverse-test](../atomiverse-test/SKILL.md). For Python see
`python/tests/test_minimizer.py` and `Minimize.run(frame, 1)`.

For an authorized GPU item keep its checkout unchanged. Use the Launch
variables in the testbox build command, with the skill available at
`$skill`. Stage the archive under the main checkout's shared scratch.

```bash
gpu="${build%/*}/double"
scratch=/mdata/lijichen/molcrafts/Atomiverse/.tack/tmp/verifier
mkdir -p "$scratch"
stage=$(mktemp -d "$scratch/double-XXXXXXXX")
"$deps/cuda_build.sh" "$PWD" "$gpu" "$stage/clients.tar" \
  "$targets" -DATV_CUDA_PREC_MODE=double "${flags[@]}"
printf '%s\n' "$gpu" > "$stage/gpu-path"
```

Follow [GPU evidence](features/gpu-evidence.md) for preflight, CPU capture,
profiling and offline assessment. Pass absolute `stage`, `skill` and the
tested `revision` to the single GPU job. Run from the tested checkout.

```bash
(
set -euo pipefail
gpu=$(cat "$stage/gpu-path")
[[ $gpu == /tmp/tack-work/atomiverse-unfinished-branches/verifier/double ]]
test ! -e "$gpu"
trap 'rm -rf -- "$gpu"' EXIT
tar -xf "$stage/clients.tar" -C /
export LD_LIBRARY_PATH=/mdata/lijichen/molcrafts/Atomiverse/.tack/deps/rust/lib:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=2
nvidia-smi -L
ldd "$gpu/verify_fire"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$skill:${PYTHONPATH:-}"
python "$skill/gpu_evidence.py" capture "$stage" cuda "$revision" fire-quadratic double timeout 120 "$gpu/verify_fire"
# Insert the profile and export block from GPU evidence here, before cleanup.
)
```

Keep the job ID, GPU model, precision and results with the CPU evidence.
Check FP64 energies, forces and virials componentwise at 1e-9 relative,
with exact zeros. Resident control also needs a device loop review and
checks of custom criteria, rollback and the first stop index.

After offline assessment and archiving the evidence, remove only the shared transfer files on testbox.

```bash
rm -- "$stage/clients.tar" "$stage/clients.tar.tests" "$stage/gpu-path"
# Retain raw.jsonl and profile.sqlite for offline reassessment.
```
