---
name: verify-atomiverse
description: Verify Atomiverse minimizer behavior through public CPU and CUDA C++ drivers. Use for FIRE stopping, Fletcher–Reeves restart or fixed-atom line search evidence during resident-control work.
---

# Verify Atomiverse

Read the [feature map](features/README.md) and the selected case's REFERENCE.md
before measuring. The following Bash session proves FIRE on CPU. Each client
builds a fresh Frame from embedded inputs and exits. Independent runs can
share a checkout with separate output and build paths. No server is involved.

## Launch

Start at the clean worktree root. The offline builder runs on testbox.
Success ends with three linked executables in the remote build directory.

```bash
set -euo pipefail
skill="$PWD/.agents/skills/verify-atomiverse"
base="$PWD/../.tack-autodev-evidence/atomiverse-approved-decisions/verifier"
mkdir -p "$base"
out=$(mktemp -d "$base/run-XXXXXXXX")
build="/tmp/autodev-atv/${out##*/}-cpu"
slot=(tack autodev slot --cluster testbox --cpus 8 --memory-gib 32 --)
deps=/mdata/lijichen/tack-runs/atv-deps-next
flags=(-DATV_BUILD_MINIMIZER=ON -DATV_BUILD_MD=OFF -DATV_BUILD_MC=OFF
       -DATV_BUILD_VIB=OFF -DATV_BUILD_PATH=OFF -DATV_BUILD_SEMIEMPIRICAL=OFF
       -DCMAKE_PROJECT_Atomiverse_INCLUDE="$skill/clients.cmake")
targets="verify_fire verify_fr verify_fixed"
git rev-parse HEAD > "$out/commit"
printf '%s\n' "$build" > "$out/build-path"
"${slot[@]}" env CTEST_J=64 "$deps/build.sh" "$PWD" "$build" "$targets" '' \
  -DATV_BUILD_CUDA=OFF "${flags[@]}" 2>&1 | tee "$out/build.log"
```

## Doctor

Check the actual executable's dynamic dependencies without running a simulation.
For a different client use its target name in place of verify_fire.

```bash
"${slot[@]}" env LD_LIBRARY_PATH="$deps/rust/lib" ldd "$build/verify_fire" | tee "$out/doctor.log"
if grep -q 'not found' "$out/doctor.log"; then exit 1; fi
```

## Drive

CPU uses `ATV::cpu::minimizer::Minimize::run`. Keep pipefail enabled so
a later failed assertion cannot be hidden by earlier output.

```bash
"${slot[@]}" env LD_LIBRARY_PATH="$deps/rust/lib" OMP_NUM_THREADS=2 "$build/verify_fire" 2>&1 | tee "$out/fire.log"
grep -F 'budget=4 moves=2 E=0.390625 reason=force_converged' "$out/fire.log"
```

For a separately authorized CUDA verification, use the same Launch variables
and immutable checkout. Build on testbox and place the archive in a shared
run directory. The CUDA clients call `ATV::cuda::minimizer::Minimize::run`.

```bash
gpu=${build%-cpu}-cuda
"${slot[@]}" env CTEST_J=64 "$deps/cuda_build.sh" "$PWD" "$gpu" "$out/clients.tar" \
  "$targets" -DATV_CUDA_PREC_MODE=double "${flags[@]}"
printf '%s\n' "$gpu" > "$out/gpu-path"
```

Mount that output directory at /job and the dependency directory at /deps
in the GPU job. Run this inside the job from its results directory.

```bash
set -euo pipefail
gpu=$(cat /job/gpu-path)
tar -xf /job/clients.tar -C /
export LD_LIBRARY_PATH=/deps/rust/lib:${LD_LIBRARY_PATH:-}
nvidia-smi -L
ldd "$gpu/verify_fire"
"$gpu/verify_fire" 2>&1 | tee fire-cuda.log
grep -F 'budget=4 moves=2 E=0.390625 reason=force_converged' fire-cuda.log
```

## Evidence

Keep the commit, commands, case input, oracle, build and doctor logs and
complete client output together. For FIRE run the following on the launch host.

```bash
cp regressions/minimizer/fire-quadratic/{input.json,REFERENCE.md,replay.cpp} "$out/"
cp "$skill/SKILL.md" "$out/commands.md"
printf '%s\n' "$out"
```

For GPU runs retain the job ID, GPU model, precision and staged logs alongside
the CPU evidence. Check FP64 energy and every force and virial component
against CPU at 1e-9 relative with exact zeros where applicable. A CPU smoke
run proves only that path. Resident control also requires inspecting the
device loop and checking custom criteria, rollback and the first stop index.

## Cleanup

After the CPU run, remove only this session's remote build. For other cases
check the corresponding log. Leave the evidence directory intact.

```bash
[[ $build == /tmp/autodev-atv/run-????????-cpu ]]
"${slot[@]}" rm -rf -- "$build"
test -s "$out/fire.log"
```

After a CUDA job exits, run on the launch host only if that build was created.

```bash
[[ $gpu == /tmp/autodev-atv/run-????????-cuda ]]
"${slot[@]}" rm -rf -- "$gpu"
rm -- "$out/clients.tar"
```

## Helpers

Launch invokes the supplied executable build.sh and Drive uses cuda_build.sh.
[clients.cmake](clients.cmake) adds opt-in standalone clients through CMake's
project include hook. It creates no CTest registrations. For unit checks see
[atomiverse-test](../atomiverse-test/SKILL.md). For Python surface coverage
see `python/tests/test_minimizer.py` and its public `Minimize.run(frame, 1)`.
