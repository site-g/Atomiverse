"""Replay the archived periodic OpenMM windows through Python Evaluate and MD."""

import argparse
import json
from pathlib import Path

import molpy
import numpy as np

import atomiverse as av


def replay(case, md, device, cpu=None):
    results = []
    tags = case["tags"]
    n = case["count"]
    cv = {2: av.DistanceCV, 3: av.AngleCV, 4: av.DihedralCV}[n](*tags[:n])
    bias = av.HarmonicBias(cv, case["k"], case["center"], device=device)
    driver = (
        av.MD(units="metal", device=device)
        if md
        else av.Evaluate(units="metal", device=device)
    )
    if md:
        driver.set_integrator(av.VelocityVerlet(0.001))
    driver.set_evaluator(bias)
    expected = np.r_[
        case["cv"],
        case["energy"],
        case["energy"],
        np.ravel(case["forces"]),
        case["virial"],
    ]
    if case["name"].endswith("_center"):
        expected[1:] = 0  # exactly centered, including OpenMM distance roundoff
    if case["name"].startswith("tilted_trans_"):
        # Every affine strain preserves coplanarity, so all six moments vanish.
        expected[-6:] = 0
    for stride in (1, -1):
        frame = molpy.Frame()
        frame.meta["units_style"] = "metal"
        frame.box = molpy.Box(
            molpy.core.Cell.matrix(np.transpose(case["cell"]).tolist())
        )
        atoms = molpy.Block()
        atoms.insert("tag", np.array(tags[::stride], dtype=np.int32))
        atoms.insert("mass", np.full(len(tags), 12.0))
        atoms.insert("atomic_number", np.full(len(tags), 6, dtype=np.uint64))
        atoms.insert("type_id", np.zeros(len(tags), dtype=np.uint64))
        for axis, values in zip("xyz", zip(*case["positions"][::stride])):
            atoms.insert(axis, np.array(values, dtype=float))
        frame["atoms"] = atoms
        if md:
            driver.run(frame, 0)
        else:
            driver.run(frame)
        atoms = frame["atoms"]
        rows = list(atoms["tag"])
        forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])[
            [rows.index(tag) for tag in tags]
        ]
        actual = np.r_[
            bias.last_cv(),
            bias.last_bias_energy(),
            frame.meta["energy"],
            forces.ravel(),
            frame.meta["stress"],
        ]
        np.testing.assert_array_less(
            np.abs(actual - expected),
            np.where(expected == 0, 1e-12, 1e-9 * np.abs(expected)),
            err_msg=f"{case['name']} md={md} stride={stride}",
        )
        np.testing.assert_allclose(forces.sum(axis=0), 0, atol=1e-12)
        if cpu is not None:
            baseline = cpu[len(results)]
            np.testing.assert_array_less(
                np.abs(actual - baseline),
                np.where(expected == 0, 1e-12, 1e-9 * np.abs(baseline)),
                err_msg=f"CPU parity {case['name']} md={md} stride={stride}",
            )
        results.append(actual)
        print(
            json.dumps(
                dict(
                    device=device,
                    case=case["name"],
                    openmm=case["version"],
                    md=md,
                    stride=stride,
                    values=actual.tolist(),
                ),
                allow_nan=False,
            )
        )

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    for line in Path(__file__).with_name("openmm.jsonl").read_text().splitlines():
        for use_md in (False, True):
            case = json.loads(line)
            cpu = replay(case, use_md, "cpu")
            if args.device == "cuda":
                replay(case, use_md, "cuda", cpu)
