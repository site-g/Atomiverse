"""CPU replay against the analytic FIRE pin and independent Nsight fixture."""

import hashlib
import json
import runpy
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import gpu_evidence as evidence
import pytest

REFERENCE = 4 * (5 / 16) ** 2
FIXTURE = Path(__file__).resolve().parents[3] / "tests/benchmarks/test_nsight.py"


@pytest.fixture
def bundle(tmp_path):
    with (
        closing(runpy.run_path(str(FIXTURE))["capture"]()) as src,
        closing(sqlite3.connect(tmp_path / "profile.sqlite")) as dst,
    ):
        src.backup(dst)
    return tmp_path


def record(directory, role, output, case="energy-control", status=0):
    assert (
        evidence.main(
            [
                "capture",
                str(directory),
                role,
                "abc",
                case,
                "double",
                sys.executable,
                "-c",
                "import sys; print(sys.argv[1]); print('diagnostic',file=sys.stderr); sys.exit(int(sys.argv[2]))",
                output,
                str(status),
            ]
        )
        == 0
    )


def assess(directory, capsys, code):
    assert evidence.main(["assess", str(directory)]) == code
    return json.loads(capsys.readouterr().out)


def test_capture_then_repeat_failed_parity_with_valid_export(
    tmp_path, capsys, monkeypatch
):
    record(tmp_path, "cpu", json.dumps({"energy": REFERENCE}))
    record(tmp_path, "cuda", '{"energy":0.390626}')
    record(tmp_path, "profile", "profile collected")
    assert (
        evidence.main(
            [
                "capture",
                str(tmp_path),
                "export",
                "abc",
                "energy-control",
                "double",
                sys.executable,
                "-c",
                "import runpy,sqlite3,sys; src=runpy.run_path(sys.argv[1])['capture'](); src.backup(sqlite3.connect(sys.argv[2]))",
                str(FIXTURE),
                str(tmp_path / "profile.sqlite"),
            ]
        )
        == 0
    )
    rows = list(map(json.loads, (tmp_path / "raw.jsonl").read_text().splitlines()))
    assert [r["status"] for r in rows] == [0] * 4
    assert rows[1]["stderr"] == "diagnostic\n"
    assert rows[1]["stdout"] == '{"energy":0.390626}\n'

    def hashes():
        return {
            p.name: hashlib.sha256(p.read_bytes()).digest() for p in tmp_path.iterdir()
        }

    before = hashes()
    monkeypatch.setattr(
        evidence.subprocess, "run", lambda *a, **kw: pytest.fail("producer reran")
    )
    result = assess(tmp_path, capsys, 1)
    assert assess(tmp_path, capsys, 1) == result
    assert hashes() == before
    energy = result["parity"]["observables"]["energy"]
    assert not energy["pass"]
    assert energy["max_abs_error"] == pytest.approx(1e-6)
    assert energy["max_limit"] == pytest.approx(3.90625e-10, abs=1e-20)
    profile = result["profile"]
    assert profile["pass"]
    assert profile["top"] == [
        {"kernel": "pair_lj_cut_kernel", "count": 2, "total_ns": 80, "share": 8 / 9},
        {"kernel": "integrate_kernel", "count": 2, "total_ns": 10, "share": 1 / 9},
    ]
    assert profile["kernel_busy"] == 90 / 545
    assert profile["device_busy"] == 115 / 545


@pytest.mark.parametrize(
    "gpu",
    ["[0,2.000000001]", "[1e-20,2]", "[false,2]", "[0]", "[]", "[0,NaN]", '"bad"'],
)
def test_componentwise_parity(bundle, capsys, gpu):
    for role in evidence.ROLES:
        record(bundle, role, '{"force":' + (gpu if role == "cuda" else "[0,2]") + "}")
    success = gpu == "[0,2.000000001]"
    assert assess(bundle, capsys, int(not success))["parity"]["pass"] is success


@pytest.mark.parametrize("role", ["cpu", "cuda"])
def test_nested_boolean_is_not_a_force_component(bundle, capsys, role):
    for producer in evidence.ROLES:
        component = True if producer == role else 1
        record(bundle, producer, json.dumps({"force": [[0, 2.5], [component, 3]]}))
    report = assess(bundle, capsys, 1)
    assert "boolean" in report["parity"]["error"]
    assert report["profile"]["pass"]


def test_fire_requires_both_stops(bundle, capsys):
    lines = [
        f"cap=0 budget={b} moves=2 E=0.390625 reason=force_converged"
        for b in (4, 2**40, 4)
    ]
    for role in evidence.ROLES:
        record(bundle, role, "\n".join(lines), "fire-quadratic")
    assess(bundle, capsys, 0)
    path = bundle / "raw.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    rows[1]["stdout"] = lines[0]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert "checkpoint" in assess(bundle, capsys, 1)["parity"]["error"]


@pytest.mark.parametrize("data", [None, "", "{\n", "{}", "{}\n"])
def test_missing_or_invalid_record_keeps_profile(bundle, capsys, data):
    if data is not None:
        (bundle / "raw.jsonl").write_text(data)
    report = assess(bundle, capsys, 1)
    assert report["parity"]["error"]
    assert report["profile"]["pass"]


@pytest.mark.parametrize("cut", [1, 10])
def test_truncated_export_keeps_parity_and_trace_diagnostics(bundle, capsys, cut):
    for role in evidence.ROLES:
        record(bundle, role, '{"energy":1}', status=124 if role == "export" else 0)
    path = bundle / "raw.jsonl"
    path.write_bytes(path.read_bytes()[:-cut])
    report = assess(bundle, capsys, 1)
    assert report["parity"]["pass"]
    profile = report["profile"]
    assert not profile["pass"]
    assert "truncated record 4" in profile["error"]
    assert profile["top"] and profile["device_busy"] == 115 / 545


@pytest.mark.parametrize("status", [0, 1])
@pytest.mark.parametrize(
    ("row", "error"),
    [
        ('{"role":"export"}', "incomplete export record"),
        ('{"role":"export","status":0,"status":1}', "duplicate JSON field"),
    ],
)
def test_malformed_export_keeps_parity_and_profile_diagnostics(
    bundle, capsys, status, row, error
):
    for role in evidence.PARITY_ROLES:
        record(bundle, role, '{"energy":1}')
    record(bundle, "profile", "", status=status)
    with (bundle / "raw.jsonl").open("a") as raw:
        print(row, file=raw)
    report = assess(bundle, capsys, 1)
    assert report["parity"]["pass"]
    profile = report["profile"]
    assert not profile["pass"]
    assert error in profile["error"]
    if status:
        assert "profile producer exit 1: diagnostic" in profile["error"]
    assert profile["top"] and profile["device_busy"] == 115 / 545


@pytest.mark.parametrize("failed", evidence.ROLES)
def test_producer_failure_only_invalidates_its_section(bundle, capsys, failed):
    for role in evidence.ROLES:
        record(bundle, role, '{"energy":1}', status=124 if role == failed else 0)
    report = assess(bundle, capsys, 1)
    section = "parity" if failed in ("cpu", "cuda") else "profile"
    assert f"{failed} producer exit 124: diagnostic" in report[section]["error"]
    assert not report[section]["pass"]
    assert report["profile" if section == "parity" else "parity"]["pass"]


def test_producer_failure_is_not_parity(bundle, capsys):
    record(bundle, "cuda", "{}", status=9)
    assert "exit 9: diagnostic" in assess(bundle, capsys, 1)["parity"]["error"]


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "corrupt",
        "DROP TABLE CUPTI_ACTIVITY_KIND_KERNEL",
        "DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL",
        "UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET end=NULL",
        "UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET end=start-1",
        "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start='bad'",
        "DELETE FROM StringIds WHERE id=5",
        "UPDATE NVTX_EVENTS SET end=start",
    ],
)
def test_invalid_trace_keeps_parity(bundle, capsys, damage):
    for role in evidence.ROLES:
        record(bundle, role, '{"energy":1}')
    path = bundle / "profile.sqlite"
    if damage == "missing":
        path.unlink()
    elif damage == "corrupt":
        path.write_bytes(b"corrupt")
    else:
        with closing(sqlite3.connect(path)) as db:
            db.execute(damage)
            db.commit()
    report = assess(bundle, capsys, 1)
    assert report["parity"]["pass"]
    assert report["profile"]["error"]


def test_clips_and_unions_overlaps_without_inventing_window(bundle):
    path = bundle / "profile.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
        DROP TABLE NVTX_EVENTS;
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start,end);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES(90,150),(530,650);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(150,170,0,2,7,6,6);
        """)
    full = evidence.profile(path)
    assert full["top"] and not full["pass"] and "device_busy" not in full
    result = evidence.profile(path, {"lo": 95, "hi": 640})
    assert result["kernel_busy"] == 90 / 545
    assert result["device_busy"] == (115 + 45 + 100) / 545


@pytest.mark.parametrize(
    "key,value",
    [
        ("case", "other"),
        ("revision", "xyz"),
        ("precision", "mixed"),
        ("stdout", '{"different":1}'),
        ("stdout", "{"),
        ("stdout", '{"energy":2,"energy":1}'),
    ],
)
def test_inconsistent_measurements(bundle, capsys, key, value):
    for role in evidence.ROLES:
        record(bundle, role, '{"energy":1}')
    path = bundle / "raw.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    rows[1][key] = value
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert assess(bundle, capsys, 1)["parity"]["error"]
