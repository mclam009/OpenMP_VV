//===--- test_parallel_for_lastprivate_dynamic.c ---------------------------===//
//
// OpenMP API Version 5.0 Nov 2018
//
// A dynamic loop may assign an earlier chunk to the thread that ran the
// sequentially last iteration. Only that last iteration supplies lastprivate.
// Repeat with a one-iteration final chunk, without assuming a dispatch order.
//
//===----------------------------------------------------------------------===//

#include <omp.h>
#include "ompvv.h"

#define RUNS 100

int main(void) {
  int wrong32 = 0, wrong64 = 0, bad_visits = 0;
  int limit = omp_get_thread_limit();
  OMPVV_CHECK_TO_SKIP(limit < 2 || omp_get_max_active_levels() == 0);
  omp_set_dynamic(0);
  omp_set_num_threads(limit < 4 ? limit : 4);

  for (int run = 0; run < RUNS; ++run) {
    int visits32[67] = {0}, visits64[67] = {0};
    int last32 = -1, stale = 0;
    long long last64 = -1;

#pragma omp parallel for schedule(dynamic, 3) lastprivate(last32)
    for (int i = 0; i < 67; ++i) {
      last32 = i;
#pragma omp atomic update
      ++visits32[i];
    }

#pragma omp parallel reduction(+:stale)
    {
#pragma omp for schedule(nonmonotonic:dynamic, 3) lastprivate(last64)
      for (long long i = 133; i > 0; i -= 2) {
        last64 = i;
#pragma omp atomic update
        ++visits64[i / 2];
      }
      stale += last64 != 1;
    }

    OMPVV_TEST_AND_SET(wrong32, last32 != 66);
    OMPVV_TEST_AND_SET(wrong64, last64 != 1 || stale != 0);
    for (int i = 0; i < 67; ++i) {
      OMPVV_TEST_AND_SET(bad_visits, visits32[i] != 1);
      OMPVV_TEST_AND_SET(bad_visits, visits64[i] != 1);
    }
  }

  OMPVV_ERROR_IF(wrong32, "Expected 66 in the ascending loop; wrong in %d/%d runs", wrong32, RUNS);
  OMPVV_ERROR_IF(wrong64, "Expected 1 after the descending loop barrier; wrong in %d/%d runs", wrong64, RUNS);
  OMPVV_ERROR_IF(bad_visits, "Missing or repeated iterations: %d", bad_visits);
  int errors = wrong32 + wrong64 + bad_visits;
  OMPVV_REPORT_AND_RETURN(errors);
}
