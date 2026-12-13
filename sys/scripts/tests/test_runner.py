"""Regression tests for launching and reporting OpenMP_VV programs."""

import os
from pathlib import Path
import subprocess
import sys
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

    def make_fixture(self):
        (self.work / "sys").symlink_to(ROOT / "sys", target_is_directory=True)
        (self.work / "tests/6.0").mkdir(parents=True)
        (self.work / "bin").mkdir()
        (self.work / "logs").mkdir()
        # The log header names the test through `realpath --relative-to`, which macOS's realpath lacks
        # (setup.sh gives the suite GNU's); this one does only what the header needs.
        realpath = self.work / "realpath"
        realpath.write_text(f"#!{sys.executable}\n"
                            "import os, sys\n"
                            "base = os.getcwd()\n"
                            "for arg in sys.argv[1:]:\n"
                            "    if arg.startswith('--relative-to='):\n"
                            "        base = arg.split('=', 1)[1]\n"
                            "    else:\n"
                            "        print(os.path.relpath(os.path.realpath(arg), os.path.realpath(base)))\n")
        realpath.chmod(0o755)

    def make_run(self, name, mode, **env):
        # With CC=none the Makefile fixes the status file's name only for runonly targets; elsewhere each use of
        # its default draws a new $RANDOM, and the footer reads a file that nothing wrote.
        cmd = ["make", "-sf", ROOT / "Makefile", f"bin/{name}.c.{mode}", "CC=none", "CXX=none", "FC=none",
               "VERBOSE=1", "LOG_ALL=1", "OMP_VERSION=6.0", f"LOGTEMPFILE={self.work / 'status'}"]
        result = subprocess.run(cmd, cwd=self.work, env={**self.env, **env}, text=True, capture_output=True,
                                timeout=20)
        # The log's helpers report their failures only on standard error.
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        return result.stdout

    def log_fields(self, name, section):
        """The fields of the log's last header or footer of the section (`BEGIN` or `END`)."""
        lines = (self.work / f"logs/{name}.c.log").read_text().splitlines()
        return [line for line in lines if line.startswith(f"*-*-*{section}*-*-*RUN")][-1].split("*-*-*")

    def test_skip_requires_status_and_report(self):
        """A diagnostic must not turn a failure or timeout into a skip in either report."""
        self.make_fixture()
        self.app.rename(self.work / "bin" / self.app.name)
        skip = "[OMPVV_RESULT: probe.c] Test skipped on the host."
        for code, text, label, footer in ((101, skip, "SKIPPED: TEST NOT RUN", "SKIPPED"),
                                          (101, "not skipped", "FAIL", "FAIL"),
                                          (1, skip, "FAIL", "FAIL"), (124, skip, "FAIL: TEST HAS TIMEOUT", "FAIL")):
            with self.subTest(code=code, text=text):
                output = self.make_run("probe", "runonly", CODE=str(code), MESSAGE=text)
                displayed = -667 if footer == "SKIPPED" else code
                self.assertIn(f"probe.c.o: {label}. exit code: {displayed}", output.splitlines())
                self.assertEqual(self.log_fields("probe", "BEGIN")[5], "bin/probe.c")
                self.assertEqual(self.log_fields("probe", "END")[5], footer)

    def test_prebuilt_thread_reserve(self):
        """Both C run modes must supply the reservation to the child."""
        self.make_fixture()
        name = "probe_THREADS_RESERVE"
        self.app.write_text('#!/bin/sh\n[ "$OMP_THREAD_LIMIT" = 16 ] && '
                            '[ "$(echo "$OMP_THREADS_RESERVE" | tr -d " ")" = "structured(5),free_agent(2)" ]\n')
        self.app.rename(self.work / f"bin/{name}.c.o")
        for mode in ("run", "runonly"):
            with self.subTest(mode=mode):
                output = self.make_run(name, mode, OMP_THREADS_RESERVE="")
                self.assertIn(f"{name}.c.o: PASS. exit code: 0", output.splitlines())
                self.assertEqual(self.log_fields(name, "BEGIN")[5], f"bin/{name}.c")
                self.assertEqual(self.log_fields(name, "END")[5], "PASS")
