//===--- test_omp_pause_resource_all_repeat.cpp ---------------------------===//
//
// OpenMP API Version 5.0 Nov 2018
//
// Pause resources more than once. The initial thread pauses, re-enters OpenMP
// through a runtime routine and pauses again. Another native thread then
// pauses while the initial thread waits for it, after which the initial thread
// pauses softly and hard. Every request must succeed and leave OpenMP usable.
//
//===----------------------------------------------------------------------===//

#include <omp.h>
#include <thread>
#include "ompvv.h"

// A hard pause need not preserve the ICVs, so set them before every team.
static bool team_of_two() {
  int ranks = 0, invalid = 0;
  omp_set_dynamic(0);
  omp_set_num_threads(2);
#pragma omp parallel reduction(+:ranks,invalid)
  {
    int rank = omp_get_thread_num();
    invalid += omp_get_num_threads() != 2 || rank < 0 || rank > 1;
    ranks += rank + 1;
  }
  return invalid == 0 && ranks == 3;
}

int main() {
  int errors = 0;
  OMPVV_CHECK_TO_SKIP(omp_get_thread_limit() < 2 || omp_get_max_active_levels() == 0);
  OMPVV_TEST_AND_SET_VERBOSE(errors, !team_of_two());

  int first = omp_pause_resource_all(omp_pause_hard);
  OMPVV_TEST_AND_SET_VERBOSE(errors, first != 0);
  OMPVV_TEST_AND_SET_VERBOSE(errors, omp_get_max_threads() < 1);
  int again = omp_pause_resource_all(omp_pause_hard);
  OMPVV_TEST_AND_SET_VERBOSE(errors, again != 0);
  OMPVV_TEST_AND_SET_VERBOSE(errors, !team_of_two());

  std::thread other([&] {
    OMPVV_TEST_AND_SET_VERBOSE(errors, omp_get_thread_num() != 0);
    int other_pause = omp_pause_resource_all(omp_pause_hard);
    OMPVV_TEST_AND_SET_VERBOSE(errors, other_pause != 0);
    OMPVV_TEST_AND_SET_VERBOSE(errors, !team_of_two());
  });
  other.join();
  int soft = omp_pause_resource_all(omp_pause_soft);
  OMPVV_TEST_AND_SET_VERBOSE(errors, soft != 0);
  OMPVV_TEST_AND_SET_VERBOSE(errors, !team_of_two());
  int last = omp_pause_resource_all(omp_pause_hard);
  OMPVV_TEST_AND_SET_VERBOSE(errors, last != 0);
  OMPVV_TEST_AND_SET_VERBOSE(errors, !team_of_two());
  OMPVV_REPORT_AND_RETURN(errors);
}
