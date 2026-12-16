// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: Antti-Pekka Hynninen, Samarjeet Prasad
//
// ENDLICENSE

#ifndef NOCUDAC

#ifndef REDUCE_H
#define REDUCE_H

#include "cuda_utils.h"

//------------------------------------------------------------------------------

__global__ void reduce_force(const int n, const int stride_in,
                             const long long int *__restrict__ data_in,
                             const int stride_out,
                             float *__restrict__ data_out);

__global__ void reduce_force(const int n, const int stride_in,
                             const long long int *__restrict__ data_in,
                             const int stride_out,
                             double *__restrict__ data_out);

//------------------------------------------------------------------------------

__global__ void reduce_force(const int nfft_tot,
                             const long long int *__restrict__ data_in,
                             float *__restrict__ data_out);

__global__ void reduce_force(const int nfft_tot,
                             const int *__restrict__ data_in,
                             float *__restrict__ data_out);

__global__ void reduce_force(const int nfft_tot,
                             const long long int *__restrict__ data_in,
                             double *__restrict__ data_out);

__global__ void reduce_force(const int nfft_tot,
                             const float *__restrict__ data_in,
                             double *__restrict__ data_out);

//------------------------------------------------------------------------------

__global__ void reduce_force(const int nfft_tot, long long int *data_in);

//------------------------------------------------------------------------------

__global__ void reduce_add_force(const int nfft_tot,
                                 const float *__restrict__ data_add,
                                 long long int *__restrict__ data_inout);

//------------------------------------------------------------------------------

__global__ void add_force(const int nfft_tot,
                          const long long int *__restrict__ data_add,
                          double *__restrict__ data_inout);

//------------------------------------------------------------------------------

__global__ void add_nonstrided_force(const int n,
                                     const Float3 *__restrict__ data_add,
                                     const int stride,
                                     double *__restrict__ data_inout);
#endif // REDUCE_H
#endif // NOCUDAC
