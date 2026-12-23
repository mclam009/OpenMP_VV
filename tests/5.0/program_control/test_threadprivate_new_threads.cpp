//===--- test_threadprivate_new_threads.cpp --------------------------------===//
//
// OpenMP API Version 5.0 Nov 2018
//
// The copy of a threadprivate object that a thread finds is its own: constructed
// for that thread, never one that another thread left. Check it for native
// threads that enter OpenMP one after the other (each is the initial thread of
// its own contention group), for the new threads of a team that is made after
// they ended, for the persistence of the values in a second team of the same
// size, and for the threads of a team after a hard pause. A runtime that keeps
// the copies in a table indexed by its global thread ID (libomp for Flang, and
// for Clang with -fnoopenmp-use-tls; the default is a thread-local variable)
// must not hand the next thread that takes an ID the copy of the thread that
// had it, nor an object whose destructor has run.
//
//===----------------------------------------------------------------------===//

#include <omp.h>
#include <thread>
#include "ompvv.h"

#define MAGIC 0x5EED
#define DEAD 0xDEAD
#define THREADS 4

struct counted {
  int magic;
  int value;
  counted() : magic(MAGIC), value(-1) {}
  ~counted() { magic = DEAD; }
};

// The directive comes between the declaration and the definition: GCC rejects it after the definition of an object
// with a constructor ("declared 'threadprivate' after first use")
extern counted tp;
#pragma omp threadprivate(tp)
counted tp;

static int team;

// A team of `team` threads: each rank records the object it finds, then stores 100 + its rank
static void region(int *magic, int *value) {
  omp_set_dynamic(0);
  omp_set_num_threads(team);
#pragma omp parallel
  {
    int rank = omp_get_thread_num();
    magic[rank] = tp.magic;
    value[rank] = tp.value;
    tp.value = 100 + rank;
  }
}

int main() {
  int errors = 0;
  OMPVV_CHECK_TO_SKIP(omp_get_thread_limit() < 2 || omp_get_max_active_levels() == 0);
  team = omp_get_thread_limit() < THREADS ? omp_get_thread_limit() : THREADS;

  // The initial thread's own copy
  OMPVV_TEST_AND_SET_VERBOSE(errors, tp.magic != MAGIC);
  tp.value = 7;

  // Native threads that use OpenMP one after the other: the second must not find what the first stored
  for (int root = 0; root < 2; ++root) {
    int magic = 0, value = 0;
    std::thread other([&] {
      (void)omp_get_thread_num();
      magic = tp.magic;
      value = tp.value;
      tp.value = 999;
    });
    other.join();
    OMPVV_TEST_AND_SET_VERBOSE(errors, magic != MAGIC);
    OMPVV_TEST_AND_SET_VERBOSE(errors, value != -1);
  }

  // The first team: its new threads find constructed objects with their initial value
  int magic1[THREADS] = {0}, value1[THREADS] = {0};
  region(magic1, value1);
  OMPVV_TEST_AND_SET_VERBOSE(errors, value1[0] != 7);
  for (int rank = 0; rank < team; ++rank) {
    OMPVV_TEST_AND_SET_VERBOSE(errors, magic1[rank] != MAGIC);
    if (rank > 0)
      OMPVV_TEST_AND_SET_VERBOSE(errors, value1[rank] != -1);
  }

  // A second team of the same size, with dynamic adjustment off: each rank finds the value it stored
  int magic2[THREADS] = {0}, value2[THREADS] = {0};
  region(magic2, value2);
  for (int rank = 0; rank < team; ++rank) {
    OMPVV_TEST_AND_SET_VERBOSE(errors, magic2[rank] != MAGIC);
    OMPVV_TEST_AND_SET_VERBOSE(errors, value2[rank] != 100 + rank);
  }

  // After a hard pause the runtime may have new threads, and then a rank finds the initial value; if it kept its
  // threads, the stored one. Either way the object is a constructed one.
  OMPVV_TEST_AND_SET_VERBOSE(errors, omp_pause_resource_all(omp_pause_hard) != 0);
  OMPVV_TEST_AND_SET_VERBOSE(errors, omp_get_max_threads() < 1);
  int magic3[THREADS] = {0}, value3[THREADS] = {0};
  region(magic3, value3);
  for (int rank = 0; rank < team; ++rank) {
    OMPVV_TEST_AND_SET_VERBOSE(errors, magic3[rank] != MAGIC);
    OMPVV_TEST_AND_SET_VERBOSE(errors, value3[rank] != -1 && value3[rank] != 100 + rank);
  }
  OMPVV_REPORT_AND_RETURN(errors);
}
