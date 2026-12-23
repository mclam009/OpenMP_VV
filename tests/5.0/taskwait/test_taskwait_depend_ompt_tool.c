//===--- test_taskwait_depend_ompt_tool.c ----------------------------------===//
//
// OpenMP API Version 5.0 Nov 2018
//
// A taskwait with a depend clause works on every thread of a team while an OMPT
// tool is active, also on a thread that has run an earlier region. A tool that
// keeps a value in each implicit task's data, as many tools do, must not make the
// runtime's own task data for the taskwait unusable on a thread that joined a
// previous team. This program is its own tool (ompt_start_tool). The test is
// skipped if the compiler has no <omp-tools.h> or the runtime does not start the
// tool (OMP_TOOL=disabled).
//
//===----------------------------------------------------------------------===//

#include <omp.h>
#include <stdlib.h>
#include "ompvv.h"

#if defined(__has_include)
#if __has_include(<omp-tools.h>)
#include <omp-tools.h>
#define OMPVV_HAVE_OMPT 1
#endif
#endif

#define THREADS 4
#define ROUNDS 25

#ifdef OMPVV_HAVE_OMPT
static int tool_started;

static void on_implicit_task(ompt_scope_endpoint_t endpoint, ompt_data_t *parallel_data, ompt_data_t *task_data,
                             unsigned int actual_parallelism, unsigned int index, int flags) {
  (void)parallel_data, (void)actual_parallelism, (void)index, (void)flags;
  if (endpoint == ompt_scope_begin)
    task_data->value = 1;
}

static int initialize(ompt_function_lookup_t lookup, int initial_device, ompt_data_t *tool_data) {
  (void)initial_device, (void)tool_data;
  ompt_set_callback_t set_callback = (ompt_set_callback_t)lookup("ompt_set_callback");
  set_callback(ompt_callback_implicit_task, (ompt_callback_t)on_implicit_task);
  tool_started = 1;
  return 1;
}

static void finalize(ompt_data_t *tool_data) { (void)tool_data; }

ompt_start_tool_result_t *ompt_start_tool(unsigned int omp_version, const char *runtime_version) {
  (void)omp_version, (void)runtime_version;
  static ompt_start_tool_result_t result = {initialize, finalize, {0}};
  return &result;
}
#endif

int main(void) {
#ifdef OMPVV_HAVE_OMPT
  int limit = omp_get_thread_limit();
  OMPVV_CHECK_TO_SKIP(limit < 2 || omp_get_max_active_levels() == 0);
  omp_set_dynamic(0);
  int team = limit < THREADS ? limit : THREADS;
  int wrong = 0, missing = 0;
  int produced[THREADS];
  OMPVV_CHECK_TO_SKIP(!tool_started);
  for (int round = 0; round < ROUNDS; ++round) {
    for (int i = 0; i < THREADS; ++i)
      produced[i] = 0;
    // Every rank, the ones that are not the primary thread included, creates a task and waits for it
#pragma omp parallel num_threads(team) shared(produced) reduction(+ : wrong)
    {
      int rank = omp_get_thread_num();
      int value = 0;
#pragma omp task depend(out : value) shared(value)
      value = rank + 1;
#pragma omp taskwait depend(in : value)
      wrong += value != rank + 1;
      produced[rank] = value;
    }
    for (int rank = 0; rank < team; ++rank)
      missing += produced[rank] != rank + 1;
  }
  OMPVV_ERROR_IF(wrong, "A taskwait with depend returned before its task ran, %d times", wrong);
  OMPVV_ERROR_IF(missing, "A thread did not finish its taskwait with depend, %d times", missing);
  int errors = wrong + missing;
  OMPVV_REPORT_AND_RETURN(errors);
#else
  OMPVV_WARNING("This compiler has no <omp-tools.h>, so there is no tool to start");
  OMPVV_CHECK_TO_SKIP(1);
  return 0;
#endif
}
