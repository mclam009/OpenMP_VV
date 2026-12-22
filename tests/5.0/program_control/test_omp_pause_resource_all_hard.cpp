//===--- test_omp_pause_resource_all_hard.cpp -----------------------------===//
//
// OpenMP API Version 5.0 Nov 2018
//
// Keep the initial thread alive while another native thread calls OpenMP,
// pauses resources outside a parallel region and re-enters on the same thread.
// A stale runtime thread ID can break the first query after the pause or exit.
//
//===----------------------------------------------------------------------===//

#include <omp.h>
#include <thread>
#include "ompvv.h"

static bool serial_root() {
  return omp_get_thread_num() == 0 && omp_get_num_threads() == 1 &&
         omp_get_level() == 0 && !omp_in_parallel();
}

int main() {
  int errors = 0;
  OMPVV_TEST_AND_SET_VERBOSE(errors, !serial_root());
  OMPVV_CHECK_TO_SKIP(omp_get_thread_limit() < 2 || omp_get_max_active_levels() == 0);

  std::thread root([&] {
    OMPVV_TEST_AND_SET_VERBOSE(errors, !serial_root());
    int status = omp_pause_resource_all(omp_pause_hard);
    OMPVV_TEST_AND_SET_VERBOSE(errors, status != 0);
    if (status != 0)
      return;

    OMPVV_TEST_AND_SET_VERBOSE(errors, !serial_root());
    omp_set_dynamic(0);
    int ranks = 0, invalid = 0;
#pragma omp parallel num_threads(2) reduction(+:ranks,invalid)
    {
      int rank = omp_get_thread_num();
      invalid += omp_get_num_threads() != 2 || omp_get_level() != 1 ||
                 rank < 0 || rank > 1;
      ranks += rank + 1;
    }
    OMPVV_TEST_AND_SET_VERBOSE(errors, invalid != 0 || ranks != 3);
    OMPVV_TEST_AND_SET_VERBOSE(errors, !serial_root());
  });
  root.join();
  OMPVV_TEST_AND_SET_VERBOSE(errors, !serial_root());
  OMPVV_REPORT_AND_RETURN(errors);
}
