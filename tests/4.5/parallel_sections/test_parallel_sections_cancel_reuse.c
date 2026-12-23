//===--- test_parallel_sections_cancel_reuse.c -----------------------------===//
//
// OpenMP API Version 4.5 Nov 2015
//
// A sections construct that is cancelled ends for every thread of the team, and
// the sections constructs after it, in the same parallel region and in the next
// one, run each of their sections once. A runtime that hands out the sections
// of a construct from state kept per team (libomp has seven buffers that it
// reuses in turn, for GCC's sections too) must not leave that state in use when
// the threads leave the construct through a cancellation point. Cancel a
// construct in each of its eight sections, then run nine constructs after it
// and two more in a second region. Each cancelled section may or may not run,
// but none runs twice.
//
// cancel needs OMP_CANCELLATION=true when the runtime starts. The test sets it
// and runs itself again, as test names can carry only one variable.
//
//===----------------------------------------------------------------------===//

#define _POSIX_C_SOURCE 200809L
#include <omp.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "ompvv.h"

#define SECTIONS 8
#define ROWS 9
#define STAMP "OMPVV_CANCEL_SECTIONS_REUSE_STARTED_AGAIN"

#define PRAGMA(text) _Pragma(#text)

static int cancelled[SECTIONS];
static int ran[ROWS][SECTIONS];
static int later[2][SECTIONS];
static int team;
static int repeated_in_cancelled, bad_followers, bad_later;

static void reset(void) {
  memset(cancelled, 0, sizeof cancelled);
  memset(ran, 0, sizeof ran);
  memset(later, 0, sizeof later);
}

static void check(void) {
  for (int k = 0; k < SECTIONS; ++k)
    repeated_in_cancelled += cancelled[k] > 1;
  for (int row = 0; row < ROWS; ++row)
    for (int k = 0; k < SECTIONS; ++k)
      bad_followers += ran[row][k] != 1;
  for (int row = 0; row < 2; ++row)
    for (int k = 0; k < SECTIONS; ++k)
      bad_later += later[row][k] != 1;
}

#define COUNT(counts, k) \
  PRAGMA(omp section) \
  { \
    PRAGMA(omp atomic update) \
    ++counts[k]; \
  }

// A construct of eight sections that count their runs
#define FOLLOW(counts) \
  PRAGMA(omp sections) \
  { \
    COUNT(counts, 0) COUNT(counts, 1) COUNT(counts, 2) COUNT(counts, 3) \
    COUNT(counts, 4) COUNT(counts, 5) COUNT(counts, 6) COUNT(counts, 7) \
  }

// A section that cancels the construct if it is the section `at`, and otherwise polls for the cancellation
#define CANCEL(k) \
  PRAGMA(omp section) \
  { \
    if (k == at) { \
      PRAGMA(omp cancel sections) \
    } \
    PRAGMA(omp atomic update) \
    ++cancelled[k]; \
    PRAGMA(omp cancellation point sections) \
  }

int main(int argc, char **argv) {
  int limit = omp_get_thread_limit();
  OMPVV_CHECK_TO_SKIP(limit < 2 || omp_get_max_active_levels() == 0);
  if (!omp_get_cancellation()) {
    if (getenv(STAMP) == NULL && argc > 0 && strchr(argv[0], '/') != NULL) {
      setenv("OMP_CANCELLATION", "true", 1);
      setenv(STAMP, "1", 1);
      execv(argv[0], argv);
    }
    OMPVV_WARNING("OMP_CANCELLATION cannot be enabled, omp cancel cannot be tested");
    OMPVV_CHECK_TO_SKIP(1);
  }
  omp_set_dynamic(0);
  team = limit < 4 ? limit : 4;

  for (int round = 0; round < 3; ++round) {
    for (int at = 0; at < SECTIONS; ++at) {
      reset();
#pragma omp parallel num_threads(team)
      {
#pragma omp sections
        {
          CANCEL(0) CANCEL(1) CANCEL(2) CANCEL(3) CANCEL(4) CANCEL(5) CANCEL(6) CANCEL(7)
        }
        FOLLOW(ran[0]) FOLLOW(ran[1]) FOLLOW(ran[2]) FOLLOW(ran[3]) FOLLOW(ran[4])
        FOLLOW(ran[5]) FOLLOW(ran[6]) FOLLOW(ran[7]) FOLLOW(ran[8])
      }
#pragma omp parallel num_threads(team)
      {
        FOLLOW(later[0]) FOLLOW(later[1])
      }
      check();
    }
  }

  OMPVV_ERROR_IF(repeated_in_cancelled, "A section of a cancelled construct ran twice, %d times",
                 repeated_in_cancelled);
  OMPVV_ERROR_IF(bad_followers, "Sections of constructs after a cancelled one missing or repeated: %d",
                 bad_followers);
  OMPVV_ERROR_IF(bad_later, "Sections of constructs in the next region missing or repeated: %d", bad_later);
  int errors = repeated_in_cancelled + bad_followers + bad_later;
  OMPVV_REPORT_AND_RETURN(errors);
}
