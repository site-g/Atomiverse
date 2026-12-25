"""Compare native JSON lines with fresh capture.py and capture_deck.py output."""

import json
import math
import sys
from pathlib import Path


def errors(values, reference):
    return [value - target for value, target in zip(values, reference, strict=True)]


def measurements(path):
    records = {}
    for line in path.read_text().splitlines():
        if not line.startswith("{"):
            continue
        sample = json.loads(line)
        name = sample["case"]
        if name in records:
            raise ValueError(f"Duplicate measurement for {name} in {path}")
        scalars = ("energy_ha", "stress_energy_ha", "magnetization", "entropy_ry",
                   "electrons", "mu_ry", "iterations")
        if (sample["converged"] != 1
                or not all(math.isfinite(sample[key]) for key in scalars)
                or not all(map(math.isfinite, sample["forces"] + sample["stress"]))):
            raise ValueError(f"Unconverged or nonfinite measurement for {name} in {path}")
        records[name] = sample
    return records


def main(log, oracle, cpu_log=None):
    twins = measurements(cpu_log) if cpu_log else {}
    matrix = json.loads((oracle / "qe-h3-matrix/reference.json").read_text())
    cases = {}
    for item in matrix["cases"]:
        if item["smearing"] == "fd" and item["degauss_ry"] == .02:
            name = Path(item["output"]).parent.name
            if name in cases:
                raise ValueError(f"Duplicate QE case {name}")
            cases[name] = item
    if cases.keys() != {"lsda-fd-0.02", "pbe-fd-0.02"}:
        raise ValueError("Expected two magnetic H3 FD matrix entries")
    for name in ["sih-uks-fd", "h3-uks-pbesol", "h3-uks-revpbe", "h3-uks-rpbe",
                 "h3-uks-pw86pbe"]:
        cases[name] = json.loads((oracle / f"qe-{name}/reference.json").read_text())
    pin = json.loads(Path(__file__).with_name("reference.json").read_text())
    nonlocal_rows = cases["sih-uks-fd"]["nonlocal_forces_ha_bohr"]
    for actual, target in zip(nonlocal_rows, pin["nonlocal_forces_ha_bohr"], strict=True):
        if not all(abs(value) <= 1e-4 for value in errors(actual, target)):
            raise ValueError("SiH QE nonlocal force does not match the archived decomposition")
    passed = True
    for name, sample in measurements(log).items():
        ref = cases.pop(name)
        forces = [value / 2 for row in ref["forces_ry_bohr"] for value in row]
        energy = sample["energy_ha"] - ref["energy_ry"] / 2
        force = errors(sample["forces"], forces)
        stress = errors(sample["stress"], ref["stress_voigt_ev_ang3"])
        electrons = 5 if name == "sih-uks-fd" else 3
        ok = True
        if cpu_log:
            twin = twins.pop(name)
            for field, output in (("energy_ha", "cpu_energy_error_ha"),
                                  ("stress_energy_ha", "cpu_stress_energy_error_ha")):
                delta = sample[field] - twin[field]
                sample[output] = delta
                ok &= abs(delta) <= 1e-9 * abs(twin[field])
            for field in ("forces", "stress"):
                delta = errors(sample[field], twin[field])
                sample[f"cpu_{field}_errors"] = delta
                ok &= all(abs(error) <= 1e-9 * abs(target)
                          for error, target in zip(delta, twin[field], strict=True))
        ok &= bool(ref["converged"] and "v.7.6" in ref["engine"]
                  and ref["spin_nontrivial"] and ref["entropy_nontrivial"]
                  and abs(sample["magnetization"]) > 1e-3 and sample["entropy_ry"] < -1e-5
                  and abs(sample["electrons"] - electrons) <= 1e-8
                  and abs(sample["stress_energy_ha"] - sample["energy_ha"]) <= 1e-8
                  and abs(energy) <= 1e-5 and len(stress) == 6
                  and len(force) == (6 if electrons == 5 else 9)
                  and all(abs(value) <= 1e-4 for value in force)
                  and all(abs(value) <= 2e-3 for value in stress))
        print(json.dumps(dict(sample, passed=ok, energy_error_ha=energy,
                              force_errors_ha_bohr=force, stress_errors_ev_ang3=stress,
                              output_sha256=ref["output_sha256"]), allow_nan=False))
        passed &= ok
    return int(not passed or bool(cases) or bool(twins))


if __name__ == "__main__":
    raise SystemExit(main(*map(Path, sys.argv[1:])))
