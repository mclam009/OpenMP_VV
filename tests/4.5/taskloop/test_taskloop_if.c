//--------------------------------------------- test_taskloop_if.c ----------------------------------------//
//
// OpenMP API Version 4.5 November 2015
//
// This test checks the taskloop directive with the if clause specified.
// The 'taskloop' construct parallelize loops with independent iterations by creating tasks. 
// It allows for efficient parallel execution of loop iterations by distributing them among multiple threads. 
// The 'if' clause used to check the condition and taskloop will take into consideration only,      
// if the condition is TRUE.
//----------------------------------------------------------------------------------------------------------//

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include "ompvv.h"

#define NUM_TASKS 1000
#define NUM_THREADS 1000

#define M 100

//if all thread ids are same, return 1 else return 0
int thread_ids_are_same(int a[], int len) {

	int first = a[0];

	for(int i = 1; i < len; i++) {
		if(first != a[i]) 
		  return 0; //if all the thread ids are not same
	}

	return 1; //if all the thread ids are same	
}

// pstl-omp: 1 if every element holds the number of a thread of a team of num_threads, else 0
int all_ran_on_team(int a[], int len, int num_threads) {
  for (int i = 0; i < len; i++) {
    if (a[i] < 0 || a[i] >= num_threads)
      return 0;
  }
  return 1;
}

int test_taskloop_if(int THRESHOLD) {
  
  int errors = 0;
  
  int thread_ids[NUM_TASKS];
  // pstl-omp: with if(true) the tasks are deferrable, and the specification lets one thread of the team, the
  // encountering one or another, run all of them, so that case checks only that every iteration ran, and reports one
  // thread as a warning. With if(false) the tasks are undeferrable: any thread of the team may run them, but each one
  // completes before the encountering task goes on, and the construct's implicit flushes make their stores visible
  // when it returns. With nogroup no taskgroup waits for the tasks at the end of the construct, so the if(false) case
  // checks right after it that every iteration ran on a thread of the team. The distinct negative initial values make
  // both checks fail if an iteration did not run.
  int num_threads = 0, completed_on_return = 0;
  for (int i = 0; i < NUM_TASKS; i++)
    thread_ids[i] = -1 - i;

  #pragma omp parallel num_threads(NUM_THREADS)
  {
  	#pragma omp single
    	{	
        	num_threads = omp_get_num_threads();
        	#pragma omp taskloop if(M == THRESHOLD) nogroup
      		for (int i = 0; i < NUM_TASKS; i++) {
	 		thread_ids[i] = omp_get_thread_num();
      		} 
        	if (M != THRESHOLD)
        	  completed_on_return = all_ran_on_team(thread_ids, NUM_TASKS, num_threads);
   	}
  } 
  
  if (M ==  THRESHOLD) {
    OMPVV_WARNING_IF(num_threads > 1 && thread_ids_are_same(thread_ids, NUM_TASKS),
                     "One of %d threads ran all %d iterations of the deferrable tasks", num_threads, NUM_TASKS);
    if (!all_ran_on_team(thread_ids, NUM_TASKS, num_threads)) {
      errors++; 
    }
  } else if (M != THRESHOLD) {
    if (!completed_on_return) {
      errors++; 
    }
  }

  return errors;            

}

int main() {
 
   int errors = 0;
   
   int THRESHOLD = 100; //Equal to M
   OMPVV_TEST_AND_SET_VERBOSE(errors, (test_taskloop_if(THRESHOLD) != 0));

   THRESHOLD = 110; // Not equal to M
   OMPVV_TEST_AND_SET_VERBOSE(errors, (test_taskloop_if(THRESHOLD) != 0));
   
   OMPVV_REPORT_AND_RETURN(errors);

   return 0;
}
