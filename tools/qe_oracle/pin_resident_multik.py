"""Capture QE 7.6 fixed and Fermi-Dirac PW runs with their printed evidence."""

import argparse
import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path

from .pin_periodic_dispersion import digest, parse

spin = import_module(".inputs.pw-spin-smear-stress.capture", __package__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pw", required=True, type=Path)
    parser.add_argument("--decks", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    def capture(deck):
        folder = args.out / deck.stem
        folder.mkdir(parents=True)
        text = deck.read_text()
        potential = (
            deck.parent.parent
            / "mp1-stress"
            / text.split("ATOMIC_SPECIES\n")[1].split()[2]
        )
        hashes = {p.name: digest(p) for p in (deck, potential)}
        for path in (deck, potential):
            shutil.copy2(path, folder)
        log = folder / "qe.out"
        with log.open("w") as output:
            subprocess.run(
                [args.pw, "-in", deck.name],
                cwd=folder,
                stdout=output,
                stderr=subprocess.STDOUT,
                check=True,
            )
        if any(digest(folder / name) != value for name, value in hashes.items()):
            raise ValueError("QE input changed during capture")
        result = log.read_text()
        data = spin.parse(result)
        pin = parse(result, int(re.search(r"nat=(\d+)", text)[1]))
        if "-fixed-" in deck.stem:
            gap = re.search(
                r"highest occupied, lowest unoccupied level \(ev\):\s+(\S+)\s+(\S+)",
                result,
            )
            if not gap or not float(gap[2]) > float(gap[1]):
                raise ValueError(f"no insulating gap for {deck}")
        elif not data["entropy_nontrivial"]:
            raise ValueError(f"missing FD entropy for {deck}")
        for i, line in enumerate(result.splitlines(), 1):
            if any(
                key in line
                for key in (
                    "smearing contrib.",
                    "total magnetization",
                    "highest occupied",
                )
            ):
                pin["lines"][i] = line
        return dict(
            pin,
            case=deck.stem,
            version="7.6",
            sha256=hashes,
            magnetization=data["magnetization_e"],
            entropy_ry=data["entropy_energy_ry"],
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        pins = list(pool.map(capture, sorted(args.decks.glob("*.in"))))
    with (args.out / "qe_pins.jsonl").open("w") as output:
        for pin in pins:
            print(json.dumps(pin, allow_nan=False), file=output)


if __name__ == "__main__":
    main()
