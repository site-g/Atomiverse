"""Archive charged AM1 singlet single points from AmberTools SQM."""

import argparse
import json
from pathlib import Path

from pin_am1_bomd import single_point, sqm_provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--sqm", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sqm = args.sqm.resolve(strict=True)
    provenance = sqm_provenance(sqm)
    records = []
    for path in sorted(args.inputs.glob("*.in")):
        result = single_point(sqm, path.read_text(), charges=True)
        record = dict(case=path.stem, **provenance, **result)
        records.append(json.dumps(record, allow_nan=False) + "\n")
        print(path.stem, result["version"], result["energy"], flush=True)
    if not records:
        parser.error("no SQM decks found")
    args.output.write_text("".join(records))


if __name__ == "__main__":
    main()
