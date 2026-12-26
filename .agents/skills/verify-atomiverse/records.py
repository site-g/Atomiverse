"""Capture verification JSONL separately or replay legacy mixed stdout."""

import argparse
import json
import math
import re
import subprocess
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def number(value):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"expected finite number, got {value!r}")


DECODER = json.JSONDecoder(object_pairs_hook=unique_keys, parse_constant=number)
# Consume only known non-JSON brackets. Unknown candidates must decode or fail.
BOUNDARY = re.compile(
    r"\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+\]|"
    r"\x1b\[[0-?]*[ -/]*[@-~]|\[(?:md|info|warning|error|debug)\]|[\[\]{}]"
)
ROUTES = list(product(("Evaluate", "MD"), ("cpu", "cuda")))
RADIAL = (
    "wca",
    "yukawa",
    "buck",
    "morse",
    "fene-wca",
    "lj-soft/1/p2/0.5",
    "coul-soft/1*(-1)/p2/0.5",
)
TORSIONS = (
    "fourier",
    "charmm",
    "cvff_plus",
    "cvff_minus",
    "harmonic_minus25",
    "harmonic_25",
    "harmonic_0",
)

# Keys identify a record. Each value gives the payload column and vector length.
MANIFESTS = {
    "dimer": ((), {(): (None, 13)}),
    "radial": (
        ("style", "driver", "device"),
        {
            (style, *route): ("actual", 10 if style == "fene-wca" else 7)
            for style, route in product(RADIAL, ROUTES)
        },
    ),
    "torsions": (
        ("case", "z", "driver", "device"),
        {
            (case, z, *route): ("values", 15)
            for case, z, route in product(TORSIONS, (1, -1), ROUTES)
        },
    ),
}


def validate(record, keys, pending):
    identity = ()
    vector = record
    if keys:
        if not isinstance(record, dict) or not record.keys() >= set(keys):
            raise ValueError(f"expected object with {keys}")
        identity = tuple(record[k] for k in keys)
        for key, value in zip(keys, identity):
            if type(value) is not (int if key == "z" else str):
                raise ValueError(f"invalid identity field {key}")
    if identity not in pending:
        raise ValueError(f"unexpected or duplicate record {identity}")
    column, length = pending.pop(identity)
    if column:
        fields = {*keys, column}
        if column == "values":
            fields.add("external")
            if record["device"] == "cuda":
                fields.add("parity")
        if record.keys() != fields:
            raise ValueError(f"wrong fields for {identity}")
        for name in fields.intersection(("external", "parity")):
            number(record[name])
        vector = record[column]
    if not isinstance(vector, list) or len(vector) != length:
        raise ValueError(f"expected {length} numbers for {identity}")
    for value in vector:
        number(value)


def separate(source, output, manifest, native=None):
    """Read binary lines. Only mixed archives may contain native bytes."""
    keys, expected = manifest
    pending = expected.copy()
    for line_no, raw in enumerate(source, 1):
        line = raw.decode("utf-8", "surrogateescape")
        start = cursor = 0
        while match := BOUNDARY.search(line, cursor):
            cursor = match.end()
            if len(match[0]) > 1:
                continue
            begin = match.start()
            try:
                record, cursor = DECODER.raw_decode(line, begin)
                validate(record, keys, pending)
            except ValueError as exc:
                raise ValueError(f"line {line_no}, column {begin + 1}: {exc}") from exc
            if native is None:
                if begin or line[cursor:] != "\n":
                    raise ValueError(
                        f"line {line_no}: expected one newline-terminated record"
                    )
            else:
                native.write(line[start:begin].encode("utf-8", "surrogateescape"))
            output.write(line[begin:cursor].encode("utf-8") + b"\n")
            start = cursor
        if native is not None:
            native.write(line[start:].encode("utf-8", "surrogateescape"))
        elif not start:
            raise ValueError(f"line {line_no}: expected JSON record")
    if pending:
        raise ValueError(f"missing records: {list(pending)}")


def capture(destination, manifest, command=None, archive=None):
    """Use a new evidence prefix. Publish only after exit and validation."""
    if destination.exists():
        raise FileExistsError(destination)
    prefix = str(destination)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as result:
        try:
            if archive is not None:
                with (
                    archive.open("rb") as source,
                    open(prefix + ".native", "xb") as native,
                ):
                    separate(source, result, manifest, native)
            else:
                with (
                    open(prefix + ".raw", "x+b") as source,
                    open(prefix + ".stdout", "xb") as stdout,
                    open(prefix + ".stderr", "xb") as stderr,
                ):
                    fd = source.fileno()
                    subprocess.run(
                        [*command, "--record-fd", str(fd)],
                        pass_fds=(fd,),
                        stdout=stdout,
                        stderr=stderr,
                        check=True,
                    )
                    source.seek(0)
                    separate(source, result, manifest)
            result.close()
            destination.hardlink_to(result.name)
        finally:
            Path(result.name).unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", choices=MANIFESTS)
    parser.add_argument("destination", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--archive", type=Path)
    mode.add_argument("--run", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.run == []:
        parser.error("--run requires a producer command")
    capture(args.destination, MANIFESTS[args.manifest], args.run, args.archive)
