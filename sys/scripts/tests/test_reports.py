"""Regression tests for the machine-readable OpenMP_VV reports."""

import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "createSummary.py"


class ReportTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.log = self.work / "probe.log"
        self.diagnostic = 'expected "one", got "two"'
        start = "*-*-*BEGIN*-*-*RUN*-*-*start*-*-*generic*-*-*bin/probe.c*-*-*none*-*-*abc*-*-*6.0"
        end = "*-*-*END*-*-*RUN*-*-*end*-*-*generic*-*-*FAIL*-*-*comment*-*-*abc*-*-*6.0"
        suffix = "*-*-*null*-*-*null*-*-*\n"
        self.log.write_text(start + suffix + self.diagnostic + "\n" + end + suffix)

    def report(self, fmt, stdout=False):
        cmd = [sys.executable, SCRIPT, "-f", fmt]
        out = self.work / ("out." + fmt)
        if not stdout:
            cmd.extend(["-o", out])
        text = subprocess.check_output([*cmd, self.log], cwd=self.work, text=True, timeout=15)
        return text if stdout else out.read_text()

    def test_csv_fields_and_quoting(self):
        row, = csv.DictReader(io.StringIO(self.report("csv")), strict=True)
        self.assertNotIn(None, row)
        self.assertEqual(row["ompVersion"], "6.0")
        self.assertEqual(row["runtimePass"], "FAIL")
        self.assertEqual(row["runtimeOutput"], self.diagnostic)
        self.assertEqual(row["gitCommit"], "abc")

    def test_runtime_only_record(self):
        row, = json.loads(self.report("json"))
        self.assertIs(row["Runtime only"], True)

    def test_machine_formats_on_stdout(self):
        for fmt in ("csv", "json"):
            with self.subTest(fmt=fmt):
                self.assertEqual(self.report(fmt, stdout=True).rstrip("\n"), self.report(fmt).rstrip("\n"))
