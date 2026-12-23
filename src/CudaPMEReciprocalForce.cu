// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: Antti-Pekka Hynninen, Samarjeet Prasad
//
// ENDLICENSE

#include "CudaPMEReciprocalForce.h"

__global__ void createFullUnitCellKernel(int numAtoms, float xdim,
                                         const Float4 *__restrict__ coords,
                                         Float4 *__restrict__ fullCoords) {
  int i = threadIdx.x + blockDim.x * blockIdx.x;

  if (i < numAtoms) {
    fullCoords[i] = coords[i];
    fullCoords[numAtoms + i].x = coords[i].x + xdim;
    fullCoords[numAtoms + i].y = -coords[i].y;
    fullCoords[numAtoms + i].z = -coords[i].z;
    fullCoords[numAtoms + i].w = coords[i].w;
  }
}

__global__ void updateEWKS(double *ewksEnergy) { *ewksEnergy /= 2.0; }

void CudaPMEReciprocalForce::solvePoisson(
    const double inv_boxx, const double inv_boxy, const double inv_boxz,
    const Float4 *coord, const int ncoord, const bool calc_energy,
    const bool calc_virial, double *recip) {
  for (int i = 0; i < 9; i++)
    recip[i] = 0.0;
  recip[0] = inv_boxx;
  recip[4] = inv_boxy;
  recip[8] = inv_boxz;

  if (pbc == PBC::P1) {
    PMErecip.spread_charge(coord, ncoord, recip);
    PMErecip.r2c_fft();
    PMErecip.scalar_sum(recip, kappa, calc_energy, calc_virial);
    PMErecip.c2r_fft();
  }

  else if (pbc == PBC::P21) {
    recip[0] = 0.5 * inv_boxx;

    auto p21coords = p21FullCellCoords.getDeviceArray().data();

    int numThreads = 128;
    int numBlocks = (ncoord - 1) / numThreads + 1;

    createFullUnitCellKernel<<<numBlocks, numThreads, 0, *recipStream>>>(
        ncoord, 1.0f / inv_boxx, coord, p21coords);

    PMErecip.spread_charge(p21coords, ncoord * 2, recip);
    PMErecip.r2c_fft();
    PMErecip.scalar_sum(recip, kappa, calc_energy, calc_virial);

    // The grid holds the full cell, which is two asymmetric units, so the
    // reciprocal energy is halved. The stored term is cleared and summed only
    // when the energy is computed, so it is halved only then.
    if (calc_energy) {
      auto ewksPointer = energyVirial.getEnergyPointer("ewks");
      updateEWKS<<<1, 1, 0, *recipStream>>>(ewksPointer);
    }

    PMErecip.c2r_fft();
  }
}
int CudaPMEReciprocalForce::getFFTX() { return nfftx; }

//
// Strided add into Force<long long int>
//
void CudaPMEReciprocalForce::calc(const double inv_boxx, const double inv_boxy,
                                  const double inv_boxz, const Float4 *coord,
                                  const int ncoord, const bool calc_energy,
                                  const bool calc_virial,
                                  Force<long long int> &force) {
  double recip[9];

  solvePoisson(inv_boxx, inv_boxy, inv_boxz, coord, ncoord, calc_energy,
               calc_virial, recip);
  PMErecip.gather_force(coord, ncoord, recip, force.stride(), force.xyz());

  if (calc_energy)
    PMErecip.calc_self_energy(coord, ncoord, this->kappa);
}

void CudaPMEReciprocalForce::clear(void) {
  energyVirial.clear(*recipStream);
  forceVal->clear(*recipStream);
  return;
}
