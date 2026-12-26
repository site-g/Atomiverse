"""Independent transport pins for verification clients."""

import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from records import MANIFESTS, capture, separate

FIRST = b'{"id":"b}{[","actual":[1.20e-3]}'
SECOND = b'{"id":"a","actual":[-5]}'
MANIFEST = (("id",), {("a",): ("actual", 1), ("b}{[",): ("actual", 1)})
PREFIX = b"\xff\x1b[31m[2026-12-27 12:30:00.000] [info]\x1b[0m "
SUFFIX = b"Timing breakdown [md]\r\nPair   0.01\n"
DIMER = b"[1,2,3,4,5,6,7,8,9,10,11,12,13]\n"


class Records(unittest.TestCase):
    def test_interleaved(self):
        raw = PREFIX + FIRST + SECOND + SUFFIX
        output, native = io.BytesIO(), io.BytesIO()
        separate(io.BytesIO(raw), output, MANIFEST, native)
        self.assertEqual(output.getvalue(), FIRST + b"\n" + SECOND + b"\n")
        self.assertEqual(native.getvalue(), PREFIX + SUFFIX)

    def test_large_fragmented_array(self):
        class SlowReader(io.BytesIO):
            def readinto(self, buffer):
                return super().readinto(memoryview(buffer)[:17])

        array = b"[" + b"1," * 65536 + b"2]"
        output, native = io.BytesIO(), io.BytesIO()
        with io.BufferedReader(SlowReader(b"log" + array + b"end")) as source:
            separate(source, output, ((), {(): (None, 65537)}), native)
        self.assertEqual(output.getvalue(), array + b"\n")
        self.assertEqual(native.getvalue(), b"logend")

    def test_reject_invalid_archives(self):
        for bad, reason in [
            (FIRST, "missing"),
            (FIRST + FIRST, "duplicate record"),
            (FIRST + SECOND + b"{", "line 1"),
            (FIRST + SECOND + b"}", "line 1"),
            (FIRST + SECOND[:-1], "line 1"),
            (FIRST + SECOND.replace(b"-5", b"-Timing [md]5"), "line 1"),
            (FIRST + SECOND.replace(b'"a"', b'"other"'), "unexpected"),
            (FIRST + SECOND.replace(b'"a"', b"false"), "identity"),
            (FIRST + SECOND.replace(b'"a"', b'"a","id":"a"'), "duplicate JSON key"),
            (FIRST + SECOND.replace(b"-5", b"1,2"), "expected 1 numbers"),
            (FIRST + SECOND.replace(b"-5", b'"5"'), "finite"),
            (FIRST + SECOND.replace(b"-5", b"true"), "finite"),
            (FIRST + SECOND.replace(b"-5", b"NaN"), "finite"),
            (FIRST + SECOND.replace(b"-5", b"-Infinity"), "finite"),
            (FIRST + SECOND.replace(b"-5", b"1e999"), "finite"),
        ]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, reason):
                separate(io.BytesIO(bad), io.BytesIO(), MANIFEST, io.BytesIO())

    def test_unmatched_array_close_prevents_publication(self):
        for bad in (DIMER.rstrip() + b"]\n", DIMER + DIMER[1:]):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as directory:
                archive = Path(directory) / "archive"
                archive.write_bytes(bad)
                destination = Path(directory) / "result"
                with self.assertRaisesRegex(ValueError, "line .*column"):
                    capture(destination, MANIFESTS["dimer"], archive=archive)
                self.assertFalse(destination.exists())

    def test_strict_lines(self):
        for data in (
            DIMER[:-1],
            DIMER + DIMER,
            b"log" + DIMER,
            DIMER + b"\n",
            DIMER[:-1] + DIMER,
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                separate(io.BytesIO(data), io.BytesIO(), MANIFESTS["dimer"])

    def test_producer(self):
        for status, data, error in [
            (0, DIMER, None),
            (7, DIMER, subprocess.CalledProcessError),
            (0, b"[1]", ValueError),
        ]:
            with (
                self.subTest(status=status, data=data),
                tempfile.TemporaryDirectory() as directory,
            ):
                path = Path(directory) / "result"
                script = f"""
import os, sys
os.write(1, b'log')
os.write(int(sys.argv[-1]), {data!r})
os.write(2, b'warning')
sys.exit({status})
"""
                command = [sys.executable, "-B", "-c", script]
                if error:
                    with self.assertRaises(error):
                        capture(path, MANIFESTS["dimer"], command)
                    self.assertFalse(path.exists())
                else:
                    capture(path, MANIFESTS["dimer"], command)
                    self.assertEqual(path.read_bytes(), DIMER)
                for suffix, expected in [
                    (".stdout", b"log"),
                    (".stderr", b"warning"),
                    (".raw", data),
                ]:
                    self.assertEqual(path.with_suffix(suffix).read_bytes(), expected)
