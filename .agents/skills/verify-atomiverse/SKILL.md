---
name: verify-atomiverse
description: Replay public Atomiverse Frame calculations against scientific pins. Use for molecular DFTB2 and TD-DFTB, LJ-PME, umbrella windows, KS Hessians and open-shell MP2 on CPU or CUDA.
---

# Verify Atomiverse

Choose a [feature](features/README.md). For a quick CPU check, run the five
Bash blocks below in order in a fresh Bash shell from the verification root.
They use the local CPython 3.12 wheels and the archived DFTB+ 24.1 water pin.
This checks the installed artifacts only. Use the item build for branch verdicts.

## Launch

The local interpreter needs NumPy. Extract both wheels together so molpy
and the native bridge agree. Separate sessions have independent directories
and Frames. There is no service or port. A missing wheel stops launch.

```bash
set -euo pipefail
repo=/mdata/lijichen/molcrafts/Atomiverse
base=/mdata/lijichen/molcrafts/atv-wt/.tack-autodev-evidence/atomiverse-second-round/verifier
scratch=/tmp/tack-work/atomiverse-second-round/verifier
mkdir -p "$base" "$scratch"
run=$(mktemp -d "$scratch/session.XXXXXXXX")
py="$repo/.venv/bin/python"
wheels=("$repo"/build/molci/{molpy,native}/dist/*.whl)
for wheel in "${wheels[@]}"; do "$py" -B -m zipfile -e "$wheel" "$run"; done
export PYTHONPATH="$run" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
test -d "$run/atomiverse"
trap 'rm -r -- "$run"' EXIT
test -d "$run/molpy"
sha256sum "${wheels[@]}" > "$run/wheels"
```

## Doctor

Import both packages and inspect the public entry point without a solve.

```bash
"$py" -c 'import atomiverse as av, molpy; print(av.__file__, molpy.__file__, av.DFTB2.run.__doc__); assert callable(av.DFTB2.run)' | tee "$run/doctor"
```

## Drive

Run the [cluster case](features/dftb.md) once. Write the result separately
from runtime messages. For CUDA use the [UMP2 replay](features/ump2.md)
in a GPU job after building on testbox.

```bash
"$py" - "$run/result.jsonl" <<'PY'
import sys
import json
import atomiverse as av
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("x", np.array([0., .96, -.24]))
atoms.insert("y", np.array([0., 0., .93]))
atoms.insert("z", np.zeros(3))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.)
method = av.DFTB2(av.DftbSkSet.mio)
method.boundary = av.DftbBoundary.cluster
method.run(frame)
energy = float(frame.meta["energy"])
error = abs(energy - (-110.9590))
with open(sys.argv[1], "x") as output:
    print(json.dumps(dict(backend="cpu", case="H2O mio-1-1 cluster", atoms=3,
    oracle="DFTB+ 24.1", reference_eV=-110.9590, energy_eV=energy,
    error_eV=error, tolerance_eV=0.05, passed=error <= 0.05), allow_nan=False), file=output)
if error > 0.05:
    raise SystemExit("outside archived DFTB+ gate")
PY
cat "$run/result.jsonl"
```

## Evidence

Preserve one JSON line with the skill revision, wheel identities, doctor
output, observable and gate. The revision identifies the instructions.
The wheel hashes identify the binaries. For item checks also record the
product HEAD, backend, settings, oracle version, component errors and
negative control under the item's evidence directory.

```bash
evidence=$(mktemp "$base/dftb2-XXXXXXXX.jsonl")
jq -ce --arg revision "$(git rev-parse HEAD)" --rawfile wheels "$run/wheels" \
  --rawfile doctor "$run/doctor" \
  '. + {skill_revision:$revision,wheels:$wheels,doctor:$doctor,
        command:"DFTB2(DftbSkSet.mio).run(frame)",source:"regressions/semiempirical/dftb2/REFERENCE.md"}' \
  "$run/result.jsonl" > "$evidence"
```

## Cleanup

Remove only this session's extracted files. Keep item builds and evidence.

```bash
rm -r -- "$run"
trap - EXIT
unset PYTHONPATH
test -s "$evidence"
jq -e '.passed and (.error_eV <= .tolerance_eV)' "$evidence"
printf '%s\n' "$evidence"
```

## Helpers

Use the [map](features/README.md) for executable replay and pin commands.
For branch work use the item's clean worktree root, its compiled extension
and matching molpy. Run Python commands in the item job with the staged
package on PYTHONPATH and the job interpreter first on PATH. Keep oracle
environments separate. See [atomiverse-test](../atomiverse-test/SKILL.md)
for unit scope. Scientific clients stay outside CTest.
