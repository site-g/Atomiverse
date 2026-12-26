"""Record producers verbatim and independently assess FP64 and Nsight evidence."""

import argparse
import json
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

from benchmarks.framework import nsight

PARITY_ROLES = ("cpu", "cuda")
PROFILE_ROLES = ("profile", "export")
ROLES = PARITY_ROLES + PROFILE_ROLES


def capture(directory, role, revision, case, precision, argv):
    """Append one record even if the executable could not start."""
    with (directory / "raw.jsonl").open("a", encoding="utf8") as out:
        try:
            run = subprocess.run(argv, check=False, capture_output=True)
            status, stdout, stderr = (
                run.returncode,
                run.stdout.decode(errors="surrogateescape"),
                run.stderr.decode(errors="surrogateescape"),
            )
        except OSError as error:
            status, stdout, stderr = None, "", str(error)
        print(
            json.dumps(
                {
                    "role": role,
                    "revision": revision,
                    "case": case,
                    "precision": precision,
                    "argv": argv,
                    "status": status,
                    "stdout": stdout,
                    "stderr": stderr,
                }
            ),
            file=out,
        )


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON field")
    return fields


def measurements(case, stdout):
    if case == "fire-quadratic":
        lines = stdout.splitlines()
        values = {}
        for budget in (4, 2**40):
            prefix = f"cap=0 budget={budget} moves=2 E="
            stops = {
                line.removeprefix(prefix) for line in lines if line.startswith(prefix)
            }
            if stops != {"0.390625 reason=force_converged"}:
                raise ValueError(
                    f"missing or incorrect FIRE checkpoint at budget {budget}"
                )
            values[str(budget)] = float(stops.pop().split()[0])
        return values
    values = json.loads(stdout, object_pairs_hook=unique_fields)
    if not isinstance(values, dict) or not values or "" in values:
        raise ValueError("expected nonempty observable object")
    # NumPy promotes booleans to numbers in mixed arrays.
    pending = list(values.values())
    while pending:
        value = pending.pop()
        if isinstance(value, bool):
            raise TypeError("boolean observable component")
        if isinstance(value, list):
            pending.extend(value)
    return values


def read_records(path):
    records = {}
    read_errors = []
    with path.open("rb") as source:
        for number, line in enumerate(source, 1):
            if not line.endswith(b"\n"):
                read_errors.append(f"truncated record {number}")
                break
            try:
                row = json.loads(line.decode("utf8"), object_pairs_hook=unique_fields)
            except ValueError as error:
                # Keep complete producers and diagnose the missing record with its pair.
                read_errors.append(f"record {number}: {error}")
                continue
            if not isinstance(row, dict):
                raise TypeError(f"invalid record {number}")
            role = row["role"]
            if role not in ROLES or role in records:
                raise ValueError(f"unknown or duplicate role {role}")
            records[role] = row
    read_error = "; ".join(read_errors)
    if read_error and len(records) == len(ROLES):
        raise ValueError(read_error)
    return records, read_error


def check_producers(records, roles, read_error):
    errors = []
    missing = set(roles) - records.keys()
    for role in roles:
        row = records.get(role)
        if row is None:
            continue
        if not all(
            isinstance(row.get(k), str) and row[k] for k in ("case", "revision")
        ) or not (
            isinstance(row.get("argv"), list)
            and row["argv"]
            and all(isinstance(arg, str) for arg in row["argv"])
            and isinstance(row.get("stdout"), str)
            and isinstance(row.get("stderr"), str)
            and "status" in row
        ):
            errors.append(f"incomplete {role} record")
            continue
        if row.get("precision") != "double":
            errors.append(f"{role} needs its own precision gate")
        status = row["status"]
        if type(status) is not int or status != 0:
            errors.append(f"{role} producer exit {status}: {row['stderr']}")
    if missing:
        errors.append(read_error or f"missing producers {sorted(missing)}")
    if errors:
        raise ValueError("; ".join(errors))
    identities = {(records[k]["case"], records[k]["revision"]) for k in roles}
    if len(identities) != 1:
        raise ValueError("case or revision mismatch")
    return identities.pop()


def parity(records, required):
    from benchmarks.framework.comparison import compare_values

    case = records["cpu"]["case"]
    cpu, cuda = (measurements(case, records[k]["stdout"]) for k in PARITY_ROLES)
    if cpu.keys() != cuda.keys() or not set(required) <= cpu.keys():
        raise ValueError("missing or mismatched observables")
    results = {
        name: compare_values(cuda[name], ref, atol=0, rtol=1e-9)
        for name, ref in cpu.items()
    }
    return {
        "pass": all(r["pass"] for r in results.values()),
        "case": case,
        "observables": results,
    }


def profile(path, window=None):
    with closing(nsight.open_ro(path)) as db:
        tables = nsight.table_names(db)
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
            raise ValueError("missing kernel table (use --cuda-graph-trace=node)")
        if window is None and "NVTX_EVENTS" in tables:
            window = nsight.sample_window(db)
        bounds = window or {"lo": -(2**63), "hi": 2**63 - 1}
        lo, hi = bounds["lo"], bounds["hi"]
        if hi <= lo:
            raise ValueError("empty profiling window")
        queries = []
        for kind in ("KERNEL", "MEMCPY", "MEMSET", "MEMCPY2"):
            table = "CUPTI_ACTIVITY_KIND_" + kind
            if table not in tables:
                continue
            if db.execute(
                f"SELECT 1 FROM {table} WHERE typeof(start) != 'integer' "
                "OR typeof(end) != 'integer' OR end < start LIMIT 1"
            ).fetchone():
                raise ValueError(f"incomplete {kind} interval")
            queries.append(
                f"SELECT start,end,'{kind}' FROM {table} WHERE end > :lo AND start < :hi"
            )
        if db.execute("""
            SELECT 1 FROM CUPTI_ACTIVITY_KIND_KERNEL k
            LEFT JOIN StringIds s ON k.shortName = s.id
            WHERE s.value IS NULL OR s.value = '' LIMIT 1
        """).fetchone():
            raise ValueError("missing kernel name")
        top = nsight.kernel_summary(db, bounds, top=3)
        if not top or top[0]["total_ns"] <= 0:
            raise ValueError("no complete kernels in window")
        if window is None:
            return {
                "pass": False,
                "scope": "full trace",
                "top": top,
                "error": "missing measured window for utilization",
            }

        # In start order only the portion past the previous union contributes.
        device_end = kernel_end = lo
        device_ns = kernel_ns = 0
        for start, end, kind in db.execute(
            " UNION ALL ".join(queries) + " ORDER BY start", bounds
        ):
            end = min(end, hi)
            device_ns += max(0, end - max(device_end, start))
            device_end = max(device_end, end)
            if kind == "KERNEL":
                kernel_ns += max(0, end - max(kernel_end, start))
                kernel_end = max(kernel_end, end)
        return {
            "pass": True,
            "scope": "window",
            "top": top,
            "window": window,
            "kernel_busy": kernel_ns / (hi - lo),
            "device_busy": device_ns / (hi - lo),
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    record = commands.add_parser("capture")
    record.add_argument("directory", type=Path)
    record.add_argument("role", choices=ROLES)
    record.add_argument("revision")
    record.add_argument("case")
    record.add_argument("precision")
    record.add_argument("argv", nargs=argparse.REMAINDER)
    check = commands.add_parser("assess")
    check.add_argument("directory", type=Path)
    check.add_argument("--require", action="append", default=[])
    check.add_argument("--window", nargs=2, type=int, metavar=("START_NS", "END_NS"))
    args = parser.parse_args(argv)
    if args.command == "capture":
        if not args.argv:
            parser.error("missing producer command")
        capture(
            args.directory,
            args.role,
            args.revision,
            args.case,
            args.precision,
            args.argv,
        )
        return 0

    window = dict(zip(("lo", "hi"), args.window)) if args.window else None
    evidence_errors = (OSError, ValueError, KeyError, TypeError, OverflowError)
    report = {}
    records = None
    parity_identity = None
    try:
        records, read_error = read_records(args.directory / "raw.jsonl")
        parity_identity = check_producers(records, PARITY_ROLES, read_error)
        report["parity"] = parity(records, args.require)
    except evidence_errors as error:
        report["parity"] = {"pass": False, "error": f"raw.jsonl: {error}"}

    try:
        report["profile"] = profile(args.directory / "profile.sqlite", window)
    except (*evidence_errors, sqlite3.Error) as error:
        report["profile"] = {"pass": False, "error": f"profile.sqlite: {error}"}

    # SQLite statistics remain useful even when the export did not finish.
    if records:
        try:
            profile_identity = check_producers(records, PROFILE_ROLES, read_error)
            if parity_identity and parity_identity != profile_identity:
                raise ValueError("case or revision mismatch")
        except (ValueError, KeyError, TypeError) as error:
            report["profile"].update({"pass": False, "error": f"raw.jsonl: {error}"})
    print(json.dumps(report))
    return int(not all(result["pass"] for result in report.values()))


if __name__ == "__main__":
    raise SystemExit(main())
