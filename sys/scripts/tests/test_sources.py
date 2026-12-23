"""Host-side regression controls for fixes to OpenMP_VV test sources (CC: GCC, CLANG: Clang)."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]


class SourceTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.exe = self.work / "test"
        self.env = dict(os.environ, OMP_TARGET_OFFLOAD="DISABLED", OMP_THREAD_LIMIT="1", OMP_NUM_THREADS="1")
        self.env.pop("OMP_DEFAULT_DEVICE", None)

    def source(self, name):
        return (ROOT / "tests" / name).read_text()

    def build(self, source, *extra):
        cmd = [os.environ.get("CC", "gcc"), "-std=c99", "-O2", "-fopenmp", "-foffload=disable",
               "-I", ROOT / "ompvv", *extra, "-x", "c", "-", "-o", self.exe]
        subprocess.run(cmd, input=source, cwd=self.work, text=True, check=True, timeout=60)

    def expect(self, code, **env):
        result = subprocess.run([self.exe], env={**self.env, **env}, cwd=self.work,
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return result.stdout

    def build_cxx(self, source, *faults):
        """Builds a C++ test after replacing each (original, fault) pair, whose original must occur once."""
        for original, fault in faults:
            self.assertEqual(source.count(original), 1)
            source = source.replace(original, fault)
        # GCC's C driver, as for the C tests, with the C++ library it links only for g++
        cmd = [os.environ.get("CC", "gcc"), "-std=c++11", "-O2", "-fopenmp", "-foffload=disable", "-pthread",
               "-I", ROOT / "ompvv", "-x", "c++", "-", "-lstdc++", "-o", self.exe]
        subprocess.run(cmd, input=source, cwd=self.work, text=True, check=True, timeout=60)

    def test_single_worker_taskloop(self):
        """A single worker may execute all deferrable tasks."""
        self.build(self.source("4.5/taskloop/test_taskloop_if.c"))
        self.expect(0)

    def test_undeferred_taskloop_completes_before_return(self):
        """Every if(false) iteration completes, on any thread of the team, before the taskloop returns."""
        source = self.source("4.5/taskloop/test_taskloop_if.c")
        self.assertIn("#pragma omp taskloop if(M == THRESHOLD) nogroup", source)
        source = source.replace("#define NUM_THREADS 1000", "#define NUM_THREADS 4")
        assignment = "thread_ids[i] = omp_get_thread_num();"
        self.assertEqual(source.count(assignment), 1)

        def run(body, code):
            self.build(source.replace(assignment, body))
            output = self.expect(code, OMP_THREAD_LIMIT="4", OMP_NUM_THREADS="4")
            if code:
                self.assertIn("Test failed.", output)

        run(assignment, 0)
        # An undeferrable task may run on a thread other than the encountering one.
        run("thread_ids[i] = (omp_get_thread_num() + 1) % omp_get_num_threads();", 0)
        run("thread_ids[i] = M == THRESHOLD ? omp_get_thread_num() : -123;", 1)
        # Iteration 0 leaves its store to a child task that first waits half a second. libgomp and libomp defer the
        # child, so the store comes after the taskloop returns; OpenMP would also let the thread run it at once (a
        # task scheduling point follows its generation), and then the test would pass and this check fail.
        run("""if (M == THRESHOLD || i != 0) thread_ids[i] = omp_get_thread_num(); else {
            #pragma omp task
            { double start = omp_get_wtime(); while (omp_get_wtime() - start < 0.5) {} thread_ids[0] = 0; }
            }""", 1)

    def test_no_device_reports_skip(self):
        """A skip needs a result line as well as a shell exit code."""
        self.build(self.source("4.5/target/test_target_device1.c"))
        self.assertIn("Test skipped on the host.", self.expect(101))

    def test_nogroup_completes_before_exit(self):
        """Observe the original target nowait at the boundary, not after a later taskwait."""
        source = self.source("6.0/target/test_target_data.c")
        # GCC implements target nowait and taskgroup, not the OpenMP 6 compound target_data.
        # Give its two grouped blocks real taskgroups; sample a at scope exit for the nogroup block.
        def lower(match):
            if "nogroup" in match[0]:
                return "{ int *at_exit __attribute__((cleanup(observe))) = &a;"
            return "#pragma omp taskgroup\n{"
        body, count = re.subn(r"#pragma omp target_data[^\n]*\n\s*\{", lower, source)
        self.assertEqual(count, 3)
        control = "static int seen = -1;\nstatic void observe(int **p) { seen = **p; }\n"
        self.build(control + "#define main suite_main\n" + body + """
            #undef main
            int main(void) {
                int errors;
                #pragma omp parallel num_threads(1)
                #pragma omp single
                errors = test_target_data();
                return errors != 0 || seen != 1;
            }
        """)
        self.expect(0)

    def syntax(self, name, *flags):
        cmd = [os.environ.get("CLANG", "clang"), "-std=c99", "-I", ROOT / "ompvv", "-fsyntax-only",
               *flags, ROOT / "tests" / name]
        result = subprocess.run(cmd, cwd=self.work, text=True, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_groupprivate_storage(self):
        self.syntax("6.0/target/test_target_teams_groupprivate.c", "-fopenmp", "-fopenmp-version=60")

    def test_nohost_groupprivate_storage(self):
        """Only the storage: Clang 23 still ignores the directive's device_type, with a -Wextra-tokens warning."""
        self.syntax("6.0/target/test_target_teams_groupprivate_devicetype_nohost.c", "-fopenmp",
                    "-fopenmp-version=60")

    def test_taskgraph_target_clauses(self):
        """GCC checks target/task clauses even when it doesn't recognize the enclosing taskgraph."""
        self.build(self.source("6.0/taskgraph/test_taskgraph_target.c"))
        self.expect(0)

    def test_policy_and_last_element(self):
        source = self.source("5.0/program_control/test_omp_target_offload_env_DEFAULT.c")
        self.build(source)
        self.expect(0, OMP_TARGET_OFFLOAD="DEFAULT")
        with self.subTest(fault="wrong policy"):
            self.expect(1, OMP_TARGET_OFFLOAD="DISABLED")
        check = "OMPVV_TEST_AND_SET_VERBOSE(errors, scalar != 70);"
        self.assertEqual(source.count(check), 1)
        self.build(source.replace(check, "x[N-1] = -1;\n" + check))
        with self.subTest(fault="damaged last element"):
            self.expect(1, OMP_TARGET_OFFLOAD="DEFAULT")

    def test_async_copy_errors_and_payload(self):
        source = self.source("5.1/target/test_target_memcpy_async_no_obj.c")
        # Allocate on the initial device. Exercise the suite's transfer/check logic, not physical offload.
        control = r"""
            #include <stdlib.h>
            #include <string.h>
            #include <omp.h>
            static int copy(void *dst, const void *src, size_t n, size_t off1, size_t off2,
                            int d, int s, int count, omp_depend_t *deps) {
                static int calls;
                int fault = atoi(getenv("FAULT"));
                ++calls;
                if (fault == 1 && calls == 1) return 7;
                if (fault == 3 && calls == 1) { memset(dst, 0, n); return 0; }
                int rc = omp_target_memcpy_async(dst, src, n, off1, off2, d, s, count, deps);
                #pragma omp taskwait
                return fault == 2 && calls == 2 ? 9 : rc;
            }
            #define omp_get_num_devices() (omp_get_initial_device() + 1)
            #define omp_get_default_device() omp_get_initial_device()
            #define omp_target_memcpy_async copy
        """
        self.build(control + source)
        for fault in (0, 1, 2, 3):
            with self.subTest(fault=fault):
                self.expect(int(fault != 0), FAULT=str(fault))

    def test_device_selection_errors(self):
        source = self.source("5.0/target/test_target_device.c")
        for token in ("device(device_num: first_device_num)", "which_device = 75;"):
            self.assertEqual(source.count(token), 1)
        control = r"""
            #include <stdlib.h>
            #include <omp.h>
            static int device_number(void) {
                static int call;
                return call++ == 0 ? 0 : atoi(getenv("NUMBER"));
            }
            #define omp_get_device_num() device_number()
            #define omp_get_num_devices() 3
            #define main suite_main
        """
        # Force host execution, then vary only the observed device number and the ancestor write.
        body = source.replace("device(device_num: first_device_num)", "if(0)")
        body = body.replace("which_device = 75;", "which_device = atoi(getenv(\"ANCESTOR\"));")
        self.build(control + body + """
            #undef main
            int main(void) { return !!(test_target_device_ancestor() || test_target_device_device_num()); }
        """)
        for number, ancestor, expected in (("2", "75", 0), ("1", "75", 1), ("2", "0", 1)):
            with self.subTest(number=number, ancestor=ancestor):
                self.expect(expected, NUMBER=number, ANCESTOR=ancestor)

    def test_dynamic_lastprivate(self):
        """Reject a missing copy-out, a value from an earlier chunk and incomplete iteration coverage."""
        source = self.source("5.0/parallel_for/test_parallel_for_lastprivate_dynamic.c")
        team = dict(OMP_THREAD_LIMIT="4", OMP_NUM_THREADS="4")
        self.build(source)
        self.assertIn("Test skipped.", self.expect(101))
        self.assertIn("Test passed.", self.expect(0, **team))
        for original, fault in (("lastprivate(last32)", "private(last32)"),
                                ("last64 = i;", "last64 = i == 1 ? 3 : i;"),
                                ("++visits32[i];", "visits32[i] += (i != 0);")):
            with self.subTest(fault=fault):
                self.assertEqual(source.count(original), 1)
                self.build(source.replace(original, fault))
                self.assertIn("Test failed.", self.expect(1, **team))

    def test_hard_pause_reentry(self):
        """A failed pause, a stale first query after it or a serialized team must not pass."""
        source = self.source("5.0/program_control/test_omp_pause_resource_all_hard.cpp")
        pause = "omp_pause_resource_all(omp_pause_hard)"
        include = '#include "ompvv.h"\n'
        # The first rank query after the pause sees the paused root's state: rank 1.
        stale = ((include, include + "static int stale;\n"
                  "#define omp_get_thread_num() (stale ? (stale = 0, 1) : omp_get_thread_num())\n"),
                 (pause, "(stale = 1, " + pause + ")"))
        team = dict(OMP_THREAD_LIMIT="2", OMP_NUM_THREADS="2")
        self.build_cxx(source)
        self.assertIn("Test skipped.", self.expect(101))
        self.assertIn("Test passed.", self.expect(0, **team))
        for name, faults in (("failed pause", ((pause, "1"),)), ("stale first query", stale),
                             ("serialized team", (("num_threads(2)", "num_threads(1)"),))):
            with self.subTest(fault=name):
                self.build_cxx(source, *faults)
                self.assertIn("Test failed.", self.expect(1, **team))

    def test_repeated_pause(self):
        """A pause rejected after an earlier one, on this or another thread, or a serialized team must not pass."""
        source = self.source("5.0/program_control/test_omp_pause_resource_all_repeat.cpp")
        team = dict(OMP_THREAD_LIMIT="2", OMP_NUM_THREADS="2")
        self.build_cxx(source)
        self.assertIn("Test skipped.", self.expect(101))
        self.assertIn("Test passed.", self.expect(0, **team))
        for name, kind in (("again", "hard"), ("soft", "soft"), ("last", "hard")):
            with self.subTest(fault=f"{name} pause rejected"):
                self.build_cxx(source, (f"int {name} = omp_pause_resource_all(omp_pause_{kind});", f"int {name} = 1;"))
                self.assertIn("Test failed.", self.expect(1, **team))
        with self.subTest(fault="serialized team"):
            self.build_cxx(source, ("omp_set_num_threads(2)", "omp_set_num_threads(1)"))
            self.assertIn("Test failed.", self.expect(1, **team))

    def faulty(self, source, *faults):
        """Returns the source after replacing each (original, fault) pair, whose original must occur once."""
        for original, fault in faults:
            self.assertEqual(source.count(original), 1, original)
            source = source.replace(original, fault)
        return source

    def test_cancel_dispatch_reuse(self):
        """Lost, repeated and misordered iterations after a cancelled loop fail; no cancellation skips."""
        source = self.source("4.5/parallel_for/test_parallel_for_cancel_dispatch_reuse.c")
        team = dict(OMP_THREAD_LIMIT="4", OMP_NUM_THREADS="4")
        self.build(source)
        self.assertIn("Test skipped.", self.expect(101))
        self.assertIn("Test passed.", self.expect(0, **team))
        for name, fault in (("lost iteration", ("++counts[i];", "counts[i] += i != 5;")),
                            ("repeated iteration", ("++counts[i];", "counts[i] += 2;")),
                            ("repeated in the cancelled loop", ("++cancelled[i];", "cancelled[i] += 2;")),
                            ("ordered regions out of order", ("++next_ordered;", "next_ordered += 2;"))):
            with self.subTest(fault=name):
                self.build(self.faulty(source, fault))
                self.assertIn("Test failed.", self.expect(1, **team))
        with self.subTest(fault="cancellation stays off"):
            self.build(self.faulty(source, ('setenv("OMP_CANCELLATION", "true", 1);',
                                            'setenv("OMP_CANCELLATION", "false", 1);')))
            self.assertIn("Test skipped.", self.expect(101, **team))

    def build_clang(self, source, *faults):
        """Builds a C test with Clang and its OpenMP runtime after replacing each (original, fault) pair."""
        cmd = [os.environ.get("CLANG", "clang"), "-std=c99", "-O2", "-fopenmp", "-I", ROOT / "ompvv", "-x", "c", "-",
               "-o", self.exe]
        subprocess.run(cmd, input=self.faulty(source, *faults), cwd=self.work, text=True, check=True, timeout=60)

    @unittest.skipUnless(shutil.which(os.environ.get("CLANG", "clang")), "needs Clang and its libomp (OMPT)")
    def test_taskwait_depend_ompt_tool(self):
        """A wrong taskwait result fails; a tool that does not start, or is disabled, skips."""
        source = self.source("5.0/taskwait/test_taskwait_depend_ompt_tool.c")
        team = dict(OMP_THREAD_LIMIT="4", OMP_NUM_THREADS="4")
        self.build_clang(source)
        self.assertIn("Test skipped.", self.expect(101))
        self.assertIn("Test passed.", self.expect(0, **team))
        with self.subTest(fault="task ran after the taskwait"):
            self.build_clang(source, ("value = rank + 1;", "value = rank + 2;"))
            self.assertIn("Test failed.", self.expect(1, **team))
        with self.subTest(fault="no tool"):
            self.build_clang(source, ("return &result;", "return NULL;"))
            self.assertIn("Test skipped.", self.expect(101, **team))
        with self.subTest(fault="tool disabled"):
            self.build_clang(source)
            self.assertIn("Test skipped.", self.expect(101, OMP_TOOL="disabled", **team))

    def test_threadprivate_new_threads(self):
        """A copy left by a dead thread, an unconstructed object, a lost value and a rejected pause must not pass."""
        source = self.source("5.0/program_control/test_threadprivate_new_threads.cpp")
        team = dict(OMP_THREAD_LIMIT="4", OMP_NUM_THREADS="4")
        self.build_cxx(source)
        self.assertIn("Test skipped.", self.expect(101))
        self.assertIn("Test passed.", self.expect(0, **team))
        # A runtime that gives a new thread the copy of the one that last had its slot: the constructor starts from
        # the last value that a thread stored
        stale = (("struct counted {", "static int stale = -1;\nstruct counted {"), ("value(-1)", "value(stale)"),
                 ("tp.value = 999;", "tp.value = stale = 999;"))
        for name, faults in (
                ("copy of a dead thread", stale),
                ("unconstructed object", (("magic[rank] = tp.magic;", "magic[rank] = rank == 2 ? DEAD : tp.magic;"),)),
                ("value not kept", (("value2[rank] != 100 + rank", "value2[rank] != 101 + rank"),)),
                ("pause rejected", (("omp_pause_resource_all(omp_pause_hard) != 0", "1"),)),
                ("foreign value after the pause",
                 (("value3[rank] != -1 && value3[rank] != 100 + rank", "value3[rank] != 999"),))):
            with self.subTest(fault=name):
                self.build_cxx(source, *faults)
                self.assertIn("Test failed.", self.expect(1, **team))

    def test_cancel_sections_reuse(self):
        """Lost and repeated sections after a cancelled sections construct fail; no cancellation skips."""
        source = self.source("4.5/parallel_sections/test_parallel_sections_cancel_reuse.c")
        team = dict(OMP_THREAD_LIMIT="4", OMP_NUM_THREADS="4")
        self.build(source)
        self.assertIn("Test skipped.", self.expect(101))
        self.assertIn("Test passed.", self.expect(0, **team))
        for name, fault in (("lost section", ("++counts[k];", "counts[k] += k != 3;")),
                            ("repeated section", ("++counts[k];", "counts[k] += 2;")),
                            ("repeated in the cancelled construct", ("++cancelled[k];", "cancelled[k] += 2;"))):
            with self.subTest(fault=name):
                self.build(self.faulty(source, fault))
                self.assertIn("Test failed.", self.expect(1, **team))
        with self.subTest(fault="cancellation stays off"):
            self.build(self.faulty(source, ('setenv("OMP_CANCELLATION", "true", 1);',
                                            'setenv("OMP_CANCELLATION", "false", 1);')))
            self.assertIn("Test skipped.", self.expect(101, **team))
