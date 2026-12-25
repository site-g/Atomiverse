"""Compare public PW records with QE and optionally with a CPU twin."""

import argparse
import json
from pathlib import Path

from benchmarks.periodic.mp1_stress import compare, read_measurement
from tools.qe_oracle.pin_periodic_dispersion import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("--cuda", type=Path)
    args = parser.parse_args()
    if args.cuda and args.cuda.samefile(args.cpu):
        parser.error("expected distinct CPU and CUDA runs")
    root = Path(__file__).parent
    decks = {path.stem: path for path in root.glob("*.in")}
    failed = False
    for line in (root / "qe_pins.jsonl").read_text().splitlines():
        pin = json.loads(line)
        name = pin["case"]
        deck = decks.pop(name)
        potential = (
            root.parent
            / "mp1-stress"
            / deck.read_text().split("ATOMIC_SPECIES\n")[1].split()[2]
        )
        if pin["sha256"] != {p.name: digest(p) for p in (potential, deck)}:
            raise ValueError(f"stale reference for {name}")
        forces = pin["forces"]
        reference = (
            pin["energy"],
            pin["stress"],
            [forces[i : i + 3] for i in range(0, len(forces), 3)],
        )
        for backend, folder in (("cpu", args.cpu), ("cuda", args.cuda)):
            if not folder:
                continue
            row = read_measurement(
                folder / f"{name}.combined", "combined", len(reference[2])
            )
            checks = {"qe": compare(row, "combined", *reference)}
            if backend == "cpu":
                twin = (
                    row[0],
                    row[3:9],
                    [row[i : i + 3] for i in range(9, len(row), 3)],
                )
            else:
                checks["twin"] = compare(row, "combined", *twin, twin=True)
            entropy = abs(row[1] - (pin["entropy_ry"] or 0)) <= (
                2e-5 if "-fd-" in name else 0
            )
            moment = abs(row[2] - (pin["magnetization"] or 0)) <= 0.005
            ok = entropy and moment and all(check["ok"] for check in checks.values())
            print(
                json.dumps(
                    dict(
                        case=name,
                        backend=backend,
                        ok=ok,
                        entropy=entropy,
                        moment=moment,
                        **checks,
                    )
                )
            )
            failed |= not ok
    if decks or failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
