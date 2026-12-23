//===--- test_parallel_for_cancel_dispatch_reuse.c ------------------------===//
//
// OpenMP API Version 4.5 Nov 2015
//
// A worksharing-loop that is cancelled ends for every thread of the team, and the
// loops after it, in the same parallel region and in the next one, run each of
// their iterations once. A runtime that keeps the state of a dynamically
// scheduled loop per team (libomp has seven buffers that it reuses in turn) must
// not leave that state in use when the threads leave the loop through a
// cancellation point. Cancel loops of several schedules and loop variable widths
// at several iterations, then run nine loops after each, an ordered one among
// them, and two more in a second region. Each cancelled loop may run any of its
// iterations, but none twice.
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

#define N 256
#define ROWS 9
#define POSITIONS 4
#define STAMP "OMPVV_CANCEL_DISPATCH_REUSE_STARTED_AGAIN"

#define PRAGMA(text) _Pragma(#text)
#define LOOP(...) PRAGMA(omp for schedule(__VA_ARGS__))

static int cancelled[N];
static int visits[ROWS][N];
static int later[2][N];
static int next_ordered;
static int ordered_errors;
static int team;
static int repeated_in_cancelled, bad_followers, bad_later, bad_order;

static void reset(void) {
  memset(cancelled, 0, sizeof cancelled);
  memset(visits, 0, sizeof visits);
  memset(later, 0, sizeof later);
  next_ordered = 0;
  ordered_errors = 0;
}

static void check(void) {
  for (int i = 0; i < N; ++i)
    repeated_in_cancelled += cancelled[i] > 1;
  for (int row = 0; row < ROWS; ++row)
    for (int i = 0; i < N; ++i)
      bad_followers += visits[row][i] != 1;
  for (int row = 0; row < 2; ++row)
    for (int i = 0; i < N; ++i)
      bad_later += later[row][i] != 1;
  bad_order += ordered_errors;
}

// A loop of the given schedule and variable type that counts each iteration
#define FOLLOW(T, counts, ...) \
  LOOP(__VA_ARGS__) \
  for (T i = 0; i < N; ++i) { \
    PRAGMA(omp atomic update) \
    ++counts[i]; \
  }

// An ordered loop, whose ordered regions must run in iteration order
#define ORDERED_FOLLOW(ordered_counts) \
  PRAGMA(omp for schedule(dynamic, 2) ordered) \
  for (int i = 0; i < N; ++i) { \
    PRAGMA(omp atomic update) \
    ++ordered_counts[i]; \
    PRAGMA(omp ordered) \
    { \
      ordered_errors += i != next_ordered; \
      ++next_ordered; \
    } \
  }

// Cancel the loop of the given variable type and schedule at iteration `at`, then run the followers
#define SCENARIO(T, ...) \
  for (int p = 0; p < POSITIONS; ++p) { \
    const int at = positions[p]; \
    reset(); \
    PRAGMA(omp parallel num_threads(team)) \
    { \
      LOOP(__VA_ARGS__) \
      for (T i = 0; i < N; ++i) { \
        if (i == at) { \
          PRAGMA(omp cancel for) \
        } \
        PRAGMA(omp atomic update) \
        ++cancelled[i]; \
        PRAGMA(omp cancellation point for) \
      } \
      FOLLOW(int, visits[0], dynamic, 3) \
      FOLLOW(long long, visits[1], guided, 2) \
      FOLLOW(int, visits[2], dynamic, 1) \
      FOLLOW(long long, visits[3], static, 7) \
      FOLLOW(long long, visits[4], dynamic, 5) \
      FOLLOW(int, visits[5], guided, 1) \
      FOLLOW(int, visits[6], dynamic, 2) \
      FOLLOW(long long, visits[7], dynamic, 4) \
      ORDERED_FOLLOW(visits[8]) \
    } \
    PRAGMA(omp parallel num_threads(team)) \
    { \
      FOLLOW(int, later[0], dynamic, 3) \
      FOLLOW(long long, later[1], guided, 2) \
    } \
    check(); \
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
  const int positions[POSITIONS] = {0, 1, N / 2, N - 1};

  SCENARIO(int, dynamic, 4)
  SCENARIO(long long, dynamic, 1)
  SCENARIO(int, nonmonotonic: dynamic, 3)
  SCENARIO(long long, guided, 3)
  SCENARIO(int, static, 8)

  OMPVV_ERROR_IF(repeated_in_cancelled, "An iteration of a cancelled loop ran twice, %d times",
                 repeated_in_cancelled);
  OMPVV_ERROR_IF(bad_followers, "Iterations of loops after a cancelled loop missing or repeated: %d",
                 bad_followers);
  OMPVV_ERROR_IF(bad_later, "Iterations of loops in the next region missing or repeated: %d", bad_later);
  OMPVV_ERROR_IF(bad_order, "Ordered regions out of order: %d", bad_order);
  int errors = repeated_in_cancelled + bad_followers + bad_later + bad_order;
  OMPVV_REPORT_AND_RETURN(errors);
}
