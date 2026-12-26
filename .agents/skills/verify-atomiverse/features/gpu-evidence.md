# Capture once and assess offline

Use [gpu_evidence.py](../gpu_evidence.py) from the verification checkout.
Keep one fresh shared directory per revision, case and precision under the
main checkout's `.tack/tmp/<slug>/`. Never reuse a directory for a retry.
The four producers append to one `raw.jsonl` in sequence. Each row retains
the command arguments, revision, case, precision, stdout, stderr and exit
status. Nsight exports separately to `profile.sqlite`.

## Preflight on testbox

Start from the tested checkout with the [Launch and Helpers](../SKILL.md#helpers)
variables. Use the absolute verification skill path for `skill`. Run
`bash -n` on the assembled job text and parse its JSON spec with `jq -e .`.
Check the CPU client and its dependencies before cleanup. For jobs with unit
tests, confirm that `ctest --test-dir "$gpu" -N -R "$regex"` lists exactly
the expected tests. FIRE's standalone client has no CTest registration.

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$skill:${PYTHONPATH:-}"
export revision=$(git rev-parse HEAD)
python -m pytest -p no:cacheprovider -q "$skill/test_gpu_evidence.py"
python "$skill/gpu_evidence.py" capture "$stage" cpu "$revision" fire-quadratic double timeout 120 "$build/verify_fire"
jq -e 'select(.role=="cpu") | .status==0' "$stage/raw.jsonl"
```

The CPU test generates the independent SQLite fixture from
`tests/benchmarks/test_nsight.py::capture`. Its analytic energy control
uses [FIRE](fire.md) with K = 1 and q = 5/16, giving 4Kq² = 0.390625 eV.
Changing the simulated CUDA result to 0.390626 eV gives a 1e-6 eV error
against 3.90625e-10 eV allowed. Capture exits 0 and assessment must exit 1
with a failed energy comparison and a valid profile. The two kernel totals
are 80 and 10 ns, with shares 8/9 and 1/9. Busy fractions are 90/545 for
kernels and 115/545 including copies.

## Record on the GPU

Use the CUDA capture in [Helpers](../SKILL.md#helpers). Put the installed
Nsight Systems bin directory on PATH and pass the representative benchmark
command as a JSON argument array in `HARNESS_JSON`. Check it with
`jq -e 'type=="array" and length>0 and all(.[]; type=="string")'`
on testbox. Insert this block in the same job after CUDA capture. It uses
graph-node tracing and a single profiled sample with cudaProfilerApi
boundaries. For a harness without those boundaries pass `full_process=True`
to `nsys_argv` and record the measured start and end in trace nanoseconds.

```bash
export stage revision
python - <<'PY'
import json, os
from pathlib import Path
from benchmarks.framework.nsight import nsys_argv, export_argv
from gpu_evidence import capture

stage = Path(os.environ["stage"])
meta = os.environ["revision"], "fire-quadratic", "double"
prefix = stage / "trace"
command = nsys_argv(prefix, json.loads(os.environ["HARNESS_JSON"]))
capture(stage, "profile", *meta, ["timeout", "120", *command])
export = export_argv(prefix.with_suffix(".nsys-rep"), stage / "profile.sqlite")
capture(stage, "export", *meta, ["timeout", "120", *export])
PY
```

Capture returns zero when it records a producer failure so later producers
can still run. A launch failure has null status. Preserve partial files and
inspect stderr even when the job itself succeeded. Never judge values in
the GPU job.

## Assess on testbox

Use a Python environment with the benchmark dependencies. From the same
checkout run this command again for each reassessment.

```bash
python "$skill/gpu_evidence.py" assess "$stage"
```

For FIRE both clients must exit zero and print these exact first stops.

```text
cap=0 budget=4 moves=2 E=0.390625 reason=force_converged
cap=0 budget=1099511627776 moves=2 E=0.390625 reason=force_converged
```

For ordinary double precision use a different case name and have CPU and
CUDA each emit one JSON object such as `{"energy":1,"force":[0,2]}`.
Pass `--require energy --require force` to enforce the case's full list.
The tool compares matching finite arrays componentwise at 1e-9 relative
with exact reference zeros. Keep every additional case gate and use the
case's own checker for other precisions or special bounds.

The report ranks complete kernel calls by summed duration. Shares use all
kernel durations. Busy fractions use the union of intervals clipped to the
sample, counting simultaneous work once. Device activity also includes
copies and sets. With no NVTX table the full trace gives rankings only.
Supply `--window START_NS END_NS` from the recorded timing range for
utilization. Never infer wall time from the first and last kernel.

CPU and CUDA producer failures invalidate parity. Profile and export failures
invalidate profiling even if a readable SQLite trace remains. If the export
contains a duplicate JSON field, the report includes the
record number and decoding error alongside any profiler failure. Complete
parity records and readable trace statistics remain available even when
the export is malformed or truncated.
All four producers must succeed for a zero exit. For a deliberate mismatch verify the
specific failed observable and successful profile. Missing, malformed,
truncated or duplicate records and producer failures invalidate the run.
Archive both artifacts, the assessment command and output, recorded window,
job ID and GPU model with the CPU evidence before cleanup. Reassessment
reads the originals without running a producer or submitting a job.
