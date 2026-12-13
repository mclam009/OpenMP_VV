//===--- test_target_memcpy_async_no_obj.c --------------------------------===//
//
//  OpenMP API Version 5.1 Nov 2020
//
//  Inspired from OpenMP 5.1 Examples Doc, 5.16.4 & 8.9
//  This test utilizes the omp_target_memcpy_async construct to
//  allocate memory on the device asynchronously. The construct
//  uses 0 for 'depobj_count'; therefore, the generated target task
//  is not a dependent task, but the memory copy is still asynchronous.
//
////===--------------------------------------------------------------------===//

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include "ompvv.h"
#include <math.h>

#define N 1024

int test_target_memcpy_async_no_obj() {

    int h, t, i, err_r, errors = 0;
    double *mem;
    double *mem_dev_cpy;
    h = omp_get_initial_device();
    t = omp_get_default_device();

    OMPVV_TEST_AND_SET_VERBOSE(errors, t < 0 || t >= omp_get_num_devices());
    if (errors) return errors;

    //allocate space on host & target
    mem = (double *)malloc( sizeof(double)*N);
    OMPVV_TEST_AND_SET_VERBOSE(errors, mem == NULL);
    if(mem == NULL) {
       return errors;
    }

    mem_dev_cpy = (double *)omp_target_alloc( sizeof(double)*N, t);
    OMPVV_TEST_AND_SET_VERBOSE(errors, mem_dev_cpy == NULL);
    if(mem_dev_cpy == NULL) {
       free(mem);
       return errors;
    }

    for(i = 0; i < N; i++){
        mem[i] = i;
    }   

    /* copy to target */
    err_r = omp_target_memcpy_async(mem_dev_cpy, mem, sizeof(double)*N,
                                0,          0,
                                t,          h,
                                0,          NULL);
    #pragma omp taskwait
    OMPVV_TEST_AND_SET_VERBOSE(errors, err_r != 0);
    if (err_r) goto cleanup;
    #pragma omp target is_device_ptr(mem_dev_cpy) device(t)
    #pragma omp teams distribute parallel for
    for(i = 0; i < N; i++){
        mem_dev_cpy[i] += i;
    }
    /* copy to host */
    err_r = omp_target_memcpy_async(mem, mem_dev_cpy, sizeof(double)*N,
                                0,          0,
                                h,          t,
                                0,          NULL);
    #pragma omp taskwait
    OMPVV_TEST_AND_SET_VERBOSE(errors, err_r != 0);
    if (err_r) goto cleanup;
    for(i = 0; i < N; i++){
        OMPVV_TEST_AND_SET(errors, mem[i]!=i*2);
    }
cleanup:
    free(mem);
    omp_target_free(mem_dev_cpy, t);
    return errors;
}

int main() {
   int errors = 0;
   OMPVV_TEST_OFFLOADING;
   OMPVV_TEST_AND_SET_VERBOSE(errors, test_target_memcpy_async_no_obj() != 0);
   OMPVV_REPORT_AND_RETURN(errors);
}
