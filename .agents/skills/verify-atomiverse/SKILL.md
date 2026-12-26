---
name: verify-atomiverse
description: Check public Atomiverse MD on CPU against LAMMPS radial pins and locate paired CPU and CUDA evidence for other drivers.
---

# Verify Atomiverse

Start with the [feature map](features/README.md). For a local smoke check,
run the Bash blocks in order from the verification worktree in one shell.
This verifies the installed contents of the local MolCI wheels. Their source
revision may differ from the checkout. Never use this as branch acceptance.
The older job commands in linked replay notes are historical only.

## Resuming a capability check

Before any build, oracle run, timing or job submission, check the
[public API prerequisites](features/public-api-prerequisites.md) against the
current product branch and latest owner decisions. Record the handoff even
when a required decision stops the replay. Launch below is only a wheel smoke check.

## Verifying the prerequisite procedure itself

Run the [read-only replay](features/public-api-prerequisites.md#read-only-replay)
first. It checks the handoffs without launching work on the product branches.
For a CPU build required by the tooling task, submit the following from the
verification worktree on testbox, with `slug` set to the tooling item's name.

```sh
R=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
git rev-parse HEAD
CTEST_J=64 "$R/.tack/deps/build.sh" "$PWD" \
  "/tmp/tack-work/atomiverse/${slug:?}/cpu" atv_tests affected -DATV_BUILD_CUDA=OFF
```

Report the verification SHA, build command, job ID, exit status and affected
test count separately from the handoff decisions. A skill-only change can
reach zero CTest files. Confirm the target built before reporting CPU success.
Keep the product holds in force.

## Launch

Use the paired CPython 3.12 Linux wheels from the main checkout. A private
extraction per shell lets runs share the wheels without installing anything.
Keep the printed evidence path. Missing wheels or import errors stop the check.

```bash
set -euo pipefail
S=$PWD/.agents/skills/verify-atomiverse
R=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
P=$R/.venv/bin/python
W=$R/build/molci
D=/mdata/lijichen/molcrafts/atv-wt/.tack-autodev-evidence/atomiverse-capability/verifier
T=/tmp/tack-work/atomiverse/verifier
mkdir -p "$D" "$T"
E=$(mktemp -d "$D/run.XXXXXXXX")
echo "$E"
B=$(mktemp -d "$T/wheel.XXXXXXXX")
wheels=("$W"/native/dist/atomiverse-*.whl "$W"/molpy/dist/molcrafts_molpy-*.whl)
test "${#wheels[@]}" = 2
sha256sum "${wheels[@]}" > "$E/wheels.sha256"
for wheel in "${wheels[@]}"; do unzip -q "$wheel" -d "$B"; done
py=(env PYTHONPATH="$B" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$P" -B -s)
"${py[@]}" -c 'import atomiverse, molpy; print(atomiverse.__file__, molpy.__file__)'
```

## Doctor

Check both module paths, the public CPU driver, the linked libraries and
the companion build's precision. Keep capsule validation enabled. A mismatch
during Drive means the two wheels must be replaced as a pair.

```bash
(
  grep -Fx 'ATV_REAL_STORAGE:STRING=double' "$W/native/cmake/CMakeCache.txt"
  grep -Fx 'ATV_REAL_WORK:STRING=double' "$W/native/cmake/CMakeCache.txt"
  "${py[@]}" -c 'import atomiverse, molpy, sys
from pathlib import Path
from atomiverse.md import MD
for module in (atomiverse, molpy):
    assert Path(module.__file__).is_relative_to(sys.argv[1])
print(MD(device="cpu", units="lj").run)' "$B"
  ldd "$B"/atomiverse/_atomiverse*.so
) | tee "$E/doctor.log"
if grep -q 'not found' "$E/doctor.log"; then exit 1; fi
```

## Drive

Use the single-rank LAMMPS 20250722 records in
[the radial archive](../../../regressions/forcefield/radial/REFERENCE.md).
Zero steps evaluate the initial forces without advancing positions. Keep
logging enabled. Use a fresh evidence directory for each replay. The capture
command opens separate `.stdout`, `.stderr` and `.raw` files before the producer
imports native modules. It passes the producer an inherited `--record-fd`.
Write one complete JSON value per line there with `allow_nan=False`. Only
a successful exit and a complete, valid manifest publish the requested file.
On failure inspect the three sidecars and retry with a new prefix.

```bash
cat > "$E/commands" <<'BASH'
pins=regressions/forcefield/radial/REFERENCE.md
grep -E '^\{"(wca|morse|yukawa)":' "$pins" > "$E/lammps.jsonl"
style=wca
python3 -B "$S/records.py" dimer "$E/$style.json" --run "${py[@]}" "$S/dimer.py" cpu "$style"
"$S/check.py" "$style" "$E/lammps.jsonl" "$E/$style.json" | tee "$E/$style-errors.json"
BASH
source "$E/commands"
```

## Evidence

Record the verifier revision separately from the wheel hashes. Keep the
pin, array, component errors and doctor report. Check that a Morse array
fails specifically at the WCA tolerance.

Drive saves the Bash commands it runs. To replay after cleanup, run Launch
and Doctor again from the same revision, then run
`source /path/to/original/run/commands` instead of Drive. The quoted
here-document reads `S`, the wheel environment in `py` and the fresh evidence
directory `E` at replay time. Compare the two `wheels.sha256` files before
comparing results.

```bash
git rev-parse HEAD > "$E/verifier-commit"
python3 -B "$S/records.py" dimer "$E/control.json" --run "${py[@]}" "$S/dimer.py" cpu morse
if "$S/check.py" wca "$E/lammps.jsonl" "$E/control.json" > "$E/control.log" 2>&1; then
  exit 1
fi
grep 'exceeds 1e-8' "$E/control.log"
```

## Cleanup

The client exits on its own. Remove only this extraction, leaving builds
and evidence in place.

```bash
[[ $B == "$T"/wheel.???????? ]]
rm -r -- "$B"
test ! -e "$B"
test -s "$E/wca.json"
test -s "$E/wca-errors.json"
"$S/check.py" wca "$E/lammps.jsonl" "$E/wca.json"
```

## Helpers

- [dimer.py](dimer.py) runs under [records.py](records.py) as shown in Drive.
  It sorts forces by tag and emits energy, six forces and six virials.
- [check.py](check.py) runs as `"$S/check.py" wca "$E/lammps.jsonl" "$E/wca.json"`.
  It requires one matching pin and 13 finite values with nonzero references.
- [pairs.cmake](pairs.cmake) adds the optional [C++ Evaluate client](pairs.cpp)
  via `-DCMAKE_PROJECT_Atomiverse_INCLUDE="$S/pairs.cmake"`. Run
  `./verify_pairs wca` from its build directory.

## Radial matrix

The [archive](../../../regressions/forcefield/radial/REFERENCE.md) defines
all seven styles and the ordering for the 110-record C++ replay. Historical
paired results are indexed in [Evidence](features/README.md#evidence).

### Fresh FP64 comparison

Only in an authorized GPU item, use the item's testbox build via
`.tack/deps/cuda_build.sh` and its single molq GPU job. With the matching
CUDA Python package on that job's PYTHONPATH, run from the product checkout
with S pointing to this skill. Request the virial through the pressure recorder.
Capture the arrays in the job and check them afterwards with check.py against
the same LAMMPS pin and independently against CPU at 1e-9 relative per component
(check.py applies only the 1e-8 LAMMPS gate).

```bash
OMP_NUM_THREADS=1 python3 -B "$S/records.py" dimer "$E/cuda.json" --run /opt/atv-venv/bin/python -B "$S/dimer.py" cuda wca
```

## Mixed stdout replay

Keep the originals. These segment boundaries apply only to the named runs.
The radial job appended 28 benchmark reports after Python accuracy (two
precisions × seven styles × two devices in `run.sh`). The torsion job wrote
63 native comparisons first (three comparisons × 21 decks in `report.py`).
Save those separate sections as well. Run after Launch with a new prefix.

```bash
A=$(dirname "$D")
M=$A/cuda-radial-tile/merge2-0cb095462
F=$A/cuda-improper-harmonic/merge-5b5ec8cd7
sha256sum "$M/gpu/results.json" "$F/fp64/results.json" > "$E/archive.sha256"
tail -n 28 "$M/gpu/results.json" > "$E/performance.jsonl"
head -n -28 "$M/gpu/results.json" > "$E/radial.raw"
head -n 63 "$F/fp64/results.json" > "$E/comparisons.jsonl"
tail -n +64 "$F/fp64/results.json" > "$E/torsions.raw"
python3 -B "$S/records.py" radial "$E/radial.jsonl" --archive "$E/radial.raw"
python3 -B "$S/records.py" torsions "$E/public.jsonl" --archive "$E/torsions.raw"
cmp "$E/public.jsonl" "$F/public.jsonl"
python3 -B "$F/report.py" | cmp - "$F/maxima"
python3 -B -m unittest discover -s "$S" -p test_records.py
```

The radial manifest uses the seven styles in `python_accuracy.py`, each
with Evaluate and MD on cpu and cuda. Each of the 28 vectors contains energy
and six force components (nine for FENE-WCA). The torsion manifest uses the
seven styles in `auditb0cdf/fp64/replay.py` at both signs of z, on the same
four routes. Each of the 56 vectors has three energies and twelve force
components. Keep the producer's external error and CUDA parity error.
A dimer has exactly one array of 13 components. Keep the original scientific
checks for every replay. Transport validation alone cannot verify accuracy.

The decoder preserves emission order and JSON spelling. The `.native` sidecar
keeps every byte outside each JSON value, including line separators. Records
must fit on a single logical line. Unknown brackets (including stray `]` or
`}`), malformed records and missing or repeated identities stop replay.
Never guess how to join a token
interrupted by logging. If inserted bytes still form a valid value, syntax
cannot reveal the change. Require independent evidence or capture again.
