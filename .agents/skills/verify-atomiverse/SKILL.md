---
name: verify-atomiverse
description: Verify Atomiverse CPU and CUDA behavior through public drivers and charge fits. Use for constrained constant-potential electrodes, minimizer control, MK and CHELPG ESP fitting, weighted CHARMM 1–4 interactions, open-shell UMP2 energies, spin-conserving UHF TDA, or through-g RHF integrals and gradients.
---

# Verify Atomiverse

Read the [feature map](features/README.md) and the selected case's REFERENCE.md
before measuring. The following Bash session proves FIRE on CPU. Each client
builds a fresh Frame from embedded inputs and exits. Independent runs can
share a checkout with separate output and build paths. No server is involved.

## Launch

Start at the clean verification worktree root in Bash with CMake, Ninja,
a C++20 compiler, OpenBLAS, jq and the shared offline dependencies.
Run the CPU blocks in order in one shell. The build log stays in scratch.
A successful launch links all three clients. This local build is for the CPU
verifier only. Run item builds through the assigned testbox slot.

```bash
set -euo pipefail
skill="$PWD/.agents/skills/verify-atomiverse"
base=/mdata/lijichen/molcrafts/atv-wt/.tack-autodev-evidence/atomiverse-finish/verifier
mkdir -p "$base" /tmp/tack-work/atomiverse-unfinished-branches/verifier
build=$(mktemp -d /tmp/tack-work/atomiverse-unfinished-branches/verifier/cpu-XXXXXXXX)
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
evidence="$base/${build##*/}.jsonl"
jq -cn --arg commit "$(git rev-parse HEAD)" --rawfile doctor "$build/doctor.log" \
  --rawfile output "$build/fire.log" --arg command "OMP_NUM_THREADS=2 $build/verify_fire" \
  '{commit:$commit,backend:"cpu",case:"regressions/minimizer/fire-quadratic",
    command:$command,doctor:$doctor,output:$output}' > "$evidence"
```

## Cleanup

Remove only this run's temporary build and check the retained record.

```bash
[[ $build == /tmp/tack-work/atomiverse-unfinished-branches/verifier/cpu-???????? ]]
rm -rf -- "$build"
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
gpu="${build/cpu-/cuda-}"
stage="/mdata/lijichen/molcrafts/Atomiverse/.tack/tmp/verifier/${gpu##*/}"
mkdir -p "$stage"
"$deps/cuda_build.sh" "$PWD" "$gpu" "$stage/clients.tar" \
  "$targets" -DATV_CUDA_PREC_MODE=double "${flags[@]}"
printf '%s\n' "$gpu" > "$stage/gpu-path"
```

Pass the absolute value of `stage` as an environment variable to the
item's single GPU job. Use the same shared paths on both machines.
Run this block in the job output directory.

```bash
(
set -euo pipefail
gpu=$(cat "$stage/gpu-path")
[[ $gpu == /tmp/tack-work/atomiverse-unfinished-branches/verifier/cuda-???????? ]]
test ! -e "$gpu"
trap 'rm -rf -- "$gpu"' EXIT
tar -xf "$stage/clients.tar" -C /
export LD_LIBRARY_PATH=/mdata/lijichen/molcrafts/Atomiverse/.tack/deps/rust/lib:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=2
nvidia-smi -L
ldd "$gpu/verify_fire"
"$gpu/verify_fire" 2>&1 | tee fire-cuda.log
grep -Fx 'cap=0 budget=4 moves=2 E=0.390625 reason=force_converged' fire-cuda.log
grep -Fx 'cap=0 budget=1099511627776 moves=2 E=0.390625 reason=force_converged' fire-cuda.log
)
```

Keep the job ID, GPU model, precision and results with the CPU evidence.
Check FP64 energies, forces and virials componentwise at 1e-9 relative,
with exact zeros. Resident control also needs a device loop review and
checks of custom criteria, rollback and the first stop index.

After the job exits and evidence is saved, clean up on testbox.

```bash
[[ $gpu == /tmp/tack-work/atomiverse-unfinished-branches/verifier/cuda-???????? ]]
rm -rf -- "$gpu"
rm -- "$stage/clients.tar" "$stage/gpu-path"
rmdir "$stage"
```
