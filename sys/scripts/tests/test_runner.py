"""Regression tests for launching and reporting OpenMP_VV programs."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]


class RunnerTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.app = self.work / "probe.c.o"
        self.app.write_text('#!/bin/sh\nprintf "%s\\n" "$MESSAGE"\nexit "${CODE:-0}"\n')
        self.app.chmod(0o755)
        # A two-CPU host, including on macOS where lscpu does not exist.
        lscpu = self.work / "lscpu"
        lscpu.write_text("#!/bin/sh\nprintf '0\\n1\\n'\n")
        lscpu.chmod(0o755)
        self.env = dict(os.environ, PATH=f"{self.work}:{os.environ['PATH']}", MESSAGE="fixture ran")
        self.env.pop("PSTL_VV_THREAD_LIMIT", None)
        self.env.pop("CODE", None)

    def launch(self, *args, **env):
        return subprocess.run(["/bin/bash", ROOT / "sys/scripts/run_test.sh", *args],
                              env={**self.env, **env}, cwd=self.work, text=True,
                              capture_output=True, timeout=15)

    def test_empty_env_array(self):
        """A child with no --env arguments must actually run (including under Bash 3.2)."""
        result = self.launch(self.app, "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("fixture ran", result.stderr)

    def test_thread_limit(self):
        """Read the child's limit without allocating any worker threads."""
        self.app.write_text('#!/bin/sh\necho "limit=$OMP_THREAD_LIMIT"\n')
        for overrides, expected in (({}, 64), ({"PSTL_VV_THREAD_LIMIT": "7"}, 7)):
            with self.subTest(expected=expected):
                result = self.launch(self.app, "1", **overrides)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"limit={expected}", result.stderr)

    def test_optional_log_argument(self):
        """The documented APP-only invocation must propagate the child's status."""
        for code in (0, 7):
            with self.subTest(code=code):
                result = self.launch(self.app, CODE=str(code))
                self.assertEqual(result.returncode, code, result.stderr)
                self.assertIn(f"exit code: {code}", result.stdout)
