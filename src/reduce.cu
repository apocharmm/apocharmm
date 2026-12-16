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

#include "gpu_utils.h"
#include <cuda.h>

//----------------------------------------------------------------------------------------

// Convert "long long int" -> "float"
__global__ void reduce_force(const int n, const int stride_in,
                             const long long int *__restrict__ data_in,
                             const int stride_out,
                             float *__restrict__ data_out) {
  unsigned int pos = blockIdx.x * blockDim.x + threadIdx.x;

  while (pos < n) {
    long long int val1 = data_in[pos];
    long long int val2 = data_in[pos + stride_in];
    long long int val3 = data_in[pos + stride_in * 2];
    data_out[pos] = ((float)val1) * INV_FORCE_SCALE;
    data_out[pos + stride_out] = ((float)val2) * INV_FORCE_SCALE;
    data_out[pos + stride_out * 2] = ((float)val3) * INV_FORCE_SCALE;
    pos += blockDim.x * gridDim.x;
  }
}

// Convert "long long int" -> "double"
__global__ void reduce_force(const int n, const int stride_in,
                             const long long int *__restrict__ data_in,
                             const int stride_out,
                             double *__restrict__ data_out) {
  unsigned int pos = blockIdx.x * blockDim.x + threadIdx.x;

  while (pos < n) {
    long long int val1 = data_in[pos];
    long long int val2 = data_in[pos + stride_in];
    long long int val3 = data_in[pos + stride_in * 2];
    data_out[pos] = ((double)val1) * INV_FORCE_SCALE;
    data_out[pos + stride_out] = ((double)val2) * INV_FORCE_SCALE;
    data_out[pos + stride_out * 2] = ((double)val3) * INV_FORCE_SCALE;
    pos += blockDim.x * gridDim.x;
  }
}

//----------------------------------------------------------------------------------------

// Convert "long long int" -> "float"
__global__ void reduce_force(const int nfft_tot,
                             const long long int *__restrict__ data_in,
                             float *__restrict__ data_out) {
  unsigned int pos = blockIdx.x * blockDim.x + threadIdx.x;

  while (pos < nfft_tot) {
    long long int val = data_in[pos];
    data_out[pos] = ((float)val) * INV_FORCE_SCALE;
    pos += blockDim.x * gridDim.x;
  }
}

// Convert "int" -> "float"
__global__ void reduce_force(const int nfft_tot,
                             const int *__restrict__ data_in,
                             float *__restrict__ data_out) {
  unsigned int pos = blockIdx.x * blockDim.x + threadIdx.x;

  while (pos < nfft_tot) {
    int val = data_in[pos];
    data_out[pos] = ((float)val) * INV_FORCE_SCALE_I;
    pos += blockDim.x * gridDim.x;
  }
}

// Convert "long long int" -> "double"
__global__ void reduce_force(const int nfft_tot,
                             const long long int *__restrict__ data_in,
                             double *__restrict__ data_out) {
  unsigned int pos = blockIdx.x * blockDim.x + threadIdx.x;

  while (pos < nfft_tot) {
    long long int val = data_in[pos];
    data_out[pos] = ((double)val) * INV_FORCE_SCALE;
    pos += blockDim.x * gridDim.x;
  }
}

// Convert "float" -> "double"
__global__ void reduce_force(const int nfft_tot,
                             const float *__restrict__ data_in,
                             double *__restrict__ data_out) {
  unsigned int pos = blockIdx.x * blockDim.x + threadIdx.x;

  while (pos < nfft_tot) {
    float val = data_in[pos];
    data_out[pos] = ((double)val);
    pos += blockDim.x * gridDim.x;
  }
}

//----------------------------------------------------------------------------------------

// Convert "long long int" -> "double"
__global__ void reduce_force(const int nfft_tot, long long int *data_in) {
  unsigned int pos = blockIdx.x * blockDim.x + threadIdx.x;
  double *data_out = (double *)data_in;

  while (pos < nfft_tot) {
    long long int val = data_in[pos];
    data_out[pos] = ((double)val) * INV_FORCE_SCALE;
    pos += blockDim.x * gridDim.x;
  }
}

//----------------------------------------------------------------------------------------

// Convert "long long int" -> "double" and adds "float"
__global__ void reduce_add_force(const int nfft_tot,
                                 const float *__restrict__ data_add,
                                 long long int *__restrict__ data_inout) {
  unsigned int pos = blockIdx.x * blockDim.x + threadIdx.x;
  double *data_out = (double *)data_inout;

  while (pos < nfft_tot) {
    long long int val = data_inout[pos];
    double val_add = (double)data_add[pos];
    data_out[pos] = ((double)val) * INV_FORCE_SCALE + val_add;
    pos += blockDim.x * gridDim.x;
  }
}

//----------------------------------------------------------------------------------------

// Adds: "double" -> "double" + "long long int"
__global__ void add_force(const int nfft_tot,
                          const long long int *__restrict__ data_add,
                          double *__restrict__ data_inout) {
  unsigned int pos = blockIdx.x * blockDim.x + threadIdx.x;

  while (pos < nfft_tot) {
    long long int val_add = data_add[pos];
    data_inout[pos] += ((double)val_add) * INV_FORCE_SCALE;
    pos += blockDim.x * gridDim.x;
  }
}

//----------------------------------------------------------------------------------------

// Adds: "double" -> "double" + "Float3"
__global__ void add_nonstrided_force(const int n,
                                     const Float3 *__restrict__ data_add,
                                     const int stride,
                                     double *__restrict__ data_inout) {
  unsigned int pos = blockIdx.x * blockDim.x + threadIdx.x;

  while (pos < n) {
    data_inout[pos] += (double)data_add[pos].x;
    data_inout[pos + stride] += (double)data_add[pos].y;
    data_inout[pos + stride * 2] += (double)data_add[pos].z;
    pos += blockDim.x * gridDim.x;
  }
}
#endif // NOCUDAC
