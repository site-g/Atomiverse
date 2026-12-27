"""Replay ionic AM1 against native OpenMOPAC and STO-6G SQM pins."""

import argparse
import json
from pathlib import Path
import sys

import atomiverse as av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python_nddo_checks import Z, check_pin, columns, frame_for, near

TOOLS = Path(__file__).resolve().parents[3] / "tools"
# Molecular charge, alpha and beta valence occupations.
IONS = {
    "ammonium": (1, 4, 4),
    "formate": (-1, 9, 9),
    "tetramethylammonium": (1, 16, 16),
    "water": (1, 4, 3),
    "carbon-dioxide": (-1, 9, 8),
}


def replay(name, pin, sqm, device="cpu"):
    samples = {}
    if device == "cuda":
        reference = replay(name, pin, None)
    q, alpha, beta = IONS[name]
    core = np.array([1 if e == "H" else Z[e] - 2 for e in pin["elements"]])
    assert sum(core) - q == alpha + beta
    if alpha != beta:
        assert (pin["alpha"], pin["beta"]) == (alpha, beta)
    options = dict(
        charge=q,
        multiplicity=alpha - beta + 1,
        device=device,
        density_tol=1e-13 if sqm is None else 1e-10,
        energy_tol=1e-12,
        sqm=sqm is not None,
    )
    frame = frame_for(pin)
    method = av.AM1(max_iter=1, **options)
    failure = (
        "exhausted its iteration budget"
        if device == "cuda" and alpha == beta
        else "did not converge"
    )
    with np.testing.assert_raises_regex(RuntimeError, failure):
        method.forces(frame)
    assert not method.has_density()
    method.max_iter = 1000
    for step in ("retry", "cold forces", "cold run", "warm run", "warm forces"):
        if step.startswith("cold"):
            method = av.AM1(max_iter=1000, **options)
            frame = frame_for(pin)
        if step.endswith("run"):
            method.run(frame)
            forces = None
        else:
            forces = method.forces(frame)
            near(columns(frame, ("fx", "fy", "fz")), forces, 1e-12)
        result = method.last_result()
        assert method.has_density() and result.converged
        charges = np.array(result.mulliken_charges)
        near(charges.sum(), q, 1e-10)
        near((core - charges).sum(), alpha + beta, 1e-10)
        samples[step] = (result.total_energy_ev, charges, forces)
        if device == "cuda":
            energy, ref_charges, ref_forces = reference[step]
            np.testing.assert_allclose(result.total_energy_ev, energy, rtol=1e-9, atol=0)
            near(charges, ref_charges, 1e-8)
            if forces is not None:
                np.testing.assert_allclose(forces, ref_forces, rtol=1e-9, atol=0)
        if sqm is None:
            check_pin(method, frame, pin, force=forces is not None)
            if alpha != beta:
                near(core - charges, pin["populations_e"], 1e-7)
        else:
            near(frame.meta["energy"], sqm["energy"], 1e-6)
            near(result.total_energy_ev, sqm["energy"], 1e-6)
            near(charges, sqm["charges"], 1e-3)
            near(frame["atoms"]["charge"], charges, 1e-12)
            if forces is not None:
                near(forces, sqm["forces"], 1e-5)
    displaced = frame_for(pin)
    displaced["atoms"]["x"][0] += 0.01
    warm = method.forces(displaced)
    cold = av.AM1(max_iter=1000, **options).forces(displaced)
    near(warm, cold, 1e-5)
    samples["displaced"] = (warm, cold)
    if device == "cuda":
        np.testing.assert_allclose(
            samples["displaced"], reference["displaced"], rtol=1e-9, atol=0
        )
    print(
        json.dumps(
            dict(
                case=name, device=device, sqm=sqm is not None,
                charge=q, alpha=alpha, beta=beta,
            )
        )
    )
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    native = json.loads(
        (TOOLS / "tb_oracle/inputs/mopac/charge-23.2.5/pins.json").read_text()
    )
    lines = (TOOLS / "sqm_oracle/outputs/am1-charge-sqm.jsonl").read_text().splitlines()
    amber = {row["case"]: row for row in map(json.loads, lines)}
    for name, (_, alpha, beta) in IONS.items():
        replay(name, native[name], None, args.device)
        if args.device == "cpu" and alpha == beta:
            replay(name, native[name], amber[name])

    if args.device == "cuda":
        pin = native["tetramethylammonium"]
        method = av.AM1(charge=1, device="cuda")
        parent = av.Evaluate(device="cuda", units="metal").set_evaluator(method)
        with np.testing.assert_raises_regex(ValueError, "requires standalone"):
            parent.run(frame_for(pin))
        larger = dict(
            elements=pin["elements"] + ["C"],
            coordinates_angstrom=pin["coordinates_angstrom"] + [[7, 1, 0]],
        )
        with np.testing.assert_raises_regex(ValueError, "at most 32 orbitals"):
            av.AM1(charge=1, device="cuda").run(frame_for(larger))
