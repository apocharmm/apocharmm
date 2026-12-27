// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: Samarjeet Prasad, James E. Gonzales II
//
// ENDLICENSE

#include "CharmmContext.h"

#include "ApoCharmmError.h"
#include "Constants.h"
#include "Crystal.h"
#include "CudaIntegrator.h"
#include "DeviceRegistry.h"
#include "EnergyTable.h"
#include "PBC.h"
#include "TimerProfile.h"
#include "cuda_utils.h"
#include "str_utils.h"

#include <cmath>
#include <cuda.h>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>

static bool hasValidBoxDimensions(const std::vector<double> &boxDimensions) {
  if (boxDimensions.size() != 3)
    return false;
  return (std::isfinite(boxDimensions[0]) && std::isfinite(boxDimensions[1]) &&
          std::isfinite(boxDimensions[2]) && (boxDimensions[0] > 0.0) &&
          (boxDimensions[1] > 0.0) && (boxDimensions[2] > 0.0));
}

static bool
hasCompatibleCrystalDimensions(const std::vector<double> &boxDimensions,
                               const CRYSTAL crystalType) {
  if (!hasValidBoxDimensions(boxDimensions))
    return false;

  switch (crystalType) {
  case CRYSTAL::UNSET:
  case CRYSTAL::ORTHORHOMBIC:
    return true;
  case CRYSTAL::TETRAGONAL:
    return (boxDimensions[0] == boxDimensions[1]);
  case CRYSTAL::CUBIC:
    return ((boxDimensions[0] == boxDimensions[1]) &&
            (boxDimensions[0] == boxDimensions[2]));
  }

  return false;
}

// Lists box dimensions for error messages.
static std::string
describeBoxDimensions(const std::vector<double> &boxDimensions) {
  std::string description = "(";
  for (std::size_t i = 0; i < boxDimensions.size(); i++) {
    if (i > 0)
      description += ", ";
    description += std::to_string(boxDimensions[i]);
  }
  return description + ")";
}

// Names a crystal type for error messages.
static std::string describeCrystalType(const CRYSTAL crystalType) {
  switch (crystalType) {
  case CRYSTAL::CUBIC:
    return "cubic (X == Y == Z)";
  case CRYSTAL::TETRAGONAL:
    return "tetragonal (X == Y)";
  case CRYSTAL::ORTHORHOMBIC:
    return "orthorhombic";
  default:
    return "unset";
  }
}

CharmmContext::CharmmContext(void)
    : m_Device(-1), m_RandomSeed(0), m_RandomGenerator(0), m_Groups(),
      m_CrystalType(CRYSTAL::UNSET),
      m_ForceManager(std::make_shared<ForceManager>()), m_NumAtoms(-1),
      m_NumDegreesOfFreedom(-1), m_CoordinatesChargesSP(),
      m_CoordinatesChargesDP(), m_HasCoordinates(false),
      m_VelocitiesInverseMasses(), m_EnergyTableEvaluationCount(0),
      m_PreviousPrintedPotentialEnergy(0.0),
      m_HasPreviousPrintedPotentialEnergy(false),
      m_UsingHolonomicConstraints(true), m_FixedAtomFlags(), m_NumFixedAtoms(0),
      m_FixedAtomsRevision(0), m_CoordinatesVelocitiesRevision(0),
      m_Integrators() {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);

  this->acquireDevice();
}

CharmmContext::CharmmContext(std::shared_ptr<CharmmPSF> psf,
                             std::shared_ptr<CharmmParameters> prm)
    : CharmmContext() {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);

  APOCHARMM_REQUIRE(psf != nullptr, ApoCharmmErrorCode::InvalidArgument,
                    "CharmmPSF must not be null");

  APOCHARMM_REQUIRE(prm != nullptr, ApoCharmmErrorCode::InvalidArgument,
                    "CharmmParameters must not be null");

  this->setPsf(psf);
  this->setPrm(prm);

  this->useHolonomicConstraints(true);

  std::random_device rd{};
  this->setRandomSeed(rd());
}

CharmmContext::CharmmContext(std::shared_ptr<ForceManager> fm)
    : CharmmContext() {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);

  this->setForceManager(fm);

  std::random_device rd{};
  this->setRandomSeed(rd());
}

CharmmContext::~CharmmContext(void) noexcept {
  DeviceRegistry::getInstance().releaseDevice(m_Device);
}

void CharmmContext::setPrm(std::shared_ptr<CharmmParameters> prm) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);
  this->makeDeviceCurrent();

  APOCHARMM_REQUIRE(prm != nullptr, ApoCharmmErrorCode::InvalidArgument,
                    "CharmmParameters must not be null");

  m_ForceManager->applyPrm(prm);

  this->finalizeSetupIfReady();

  return;
}

void CharmmContext::setPsf(std::shared_ptr<CharmmPSF> psf) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);
  this->makeDeviceCurrent();

  APOCHARMM_REQUIRE(psf != nullptr, ApoCharmmErrorCode::InvalidArgument,
                    "CharmmPSF must not be null");

  APOCHARMM_REQUIRE(
      (m_NumAtoms <= 0) || (m_NumAtoms == psf->getNumAtoms()),
      ApoCharmmErrorCode::InvalidArgument,
      "Atom count mismatch between CharmmContext and CharmmPSF; expected " +
          std::to_string(m_NumAtoms) + ", observed " +
          std::to_string(psf->getNumAtoms()));

  m_Groups.set(psf->getGroups());

  this->setNumAtoms(psf->getNumAtoms());
  this->setCharges(psf->getCharges());
  this->setMasses(psf->getMasses());
  this->setFixedAtomFlags(psf->getFixedAtomFlags());

  m_ForceManager->applyPsf(psf);

  this->finalizeSetupIfReady();

  return;
}

void CharmmContext::setForceManager(std::shared_ptr<ForceManager> fm) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);
  this->makeDeviceCurrent();

  APOCHARMM_REQUIRE(fm != nullptr, ApoCharmmErrorCode::InvalidArgument,
                    "ForceManager must not be null");

  const std::shared_ptr<CharmmContext> owner = fm->getContext();
  APOCHARMM_REQUIRE(owner == nullptr || owner.get() == this,
                    ApoCharmmErrorCode::InvalidArgument,
                    "ForceManager is attached to another CharmmContext; a "
                    "ForceManager serves one context");

  // The values of the manager that fm replaces take precedence over fm's own.
  // They are copied first, because the assignment below can destroy that
  // manager.
  const std::shared_ptr<CharmmPSF> psf = m_ForceManager->getPsf();
  const std::shared_ptr<CharmmParameters> prm = m_ForceManager->getPrm();
  const std::vector<double> boxDimensions = m_ForceManager->getBoxDimensions();
  const bool hasBoxDimensions = hasValidBoxDimensions(boxDimensions);
  const PBC pbc = m_ForceManager->getPeriodicBoundaryCondition();
  const bool hasPbc = m_ForceManager->m_HasPbc;

  // Apply a periodic boundary condition that was set on the replaced manager
  // to the incoming manager first: a manager whose subscribed forces reject it
  // is refused before the context replaces its manager or changes it further.
  if (hasPbc)
    fm->applyPeriodicBoundaryCondition(pbc);

  // The nonbonded settings that were set on the replaced manager, through the
  // context or directly, go to the incoming manager as well. Each value was
  // checked when it was set.
  const ForceManager &replaced = *m_ForceManager;
  if (replaced.m_HasKappa)
    fm->setKappa(replaced.m_Kappa);
  if (replaced.m_HasCutoff)
    fm->setCutoff(replaced.m_Cutoff);
  if (replaced.m_HasCtonnb)
    fm->setCtonnb(replaced.m_Ctonnb);
  if (replaced.m_HasCtofnb)
    fm->setCtofnb(replaced.m_Ctofnb);
  if (replaced.m_HasFFTGrid)
    fm->setFFTGrid(replaced.m_NfftX, replaced.m_NfftY, replaced.m_NfftZ);
  if (replaced.m_HasPmeSplineOrder)
    fm->setPmeSplineOrder(replaced.m_PmeSplineOrder);
  if (replaced.m_HasVdwType)
    fm->setVdwType(replaced.m_VdwType);

  // A manager initialized on another GPU starts over on this context's GPU.
  fm->adoptCurrentDevice();

  // The manager this one replaces no longer serves this context.
  if (m_ForceManager != fm && m_ForceManager->getContext().get() == this)
    m_ForceManager->setContext(nullptr);

  m_ForceManager = fm;

  // The new manager has no neighbor list for this context's coordinates.
  m_ForceManager->m_ImagesStale = true;

  if (psf != nullptr)
    m_ForceManager->applyPsf(psf);
  if (prm != nullptr)
    m_ForceManager->applyPrm(prm);
  if (hasBoxDimensions)
    m_ForceManager->applyBoxDimensions(boxDimensions);

  // The context imports the atom data of the manager's PSF, which changes the
  // context only when the PSF came with fm.
  this->syncStateFromForceManager();

  this->finalizeSetupIfReady();

  return;
}

void CharmmContext::setNumAtoms(const int numAtoms) {
  this->makeDeviceCurrent();

  APOCHARMM_REQUIRE(numAtoms > 0, ApoCharmmErrorCode::InvalidArgument,
                    "Atom count must be positive; observed " +
                        std::to_string(numAtoms));

  const bool coordinatesSizeChanged =
      (m_CoordinatesChargesSP.size() != static_cast<std::size_t>(numAtoms)) ||
      (m_CoordinatesChargesDP.size() != static_cast<std::size_t>(numAtoms));

  m_NumAtoms = numAtoms;

  // If array sizes change, reallocate and set to initial values

  if (coordinatesSizeChanged)
    m_HasCoordinates = false;

  if (m_CoordinatesChargesSP.size() != static_cast<std::size_t>(numAtoms)) {
    m_CoordinatesChargesSP.resize(numAtoms);
    m_CoordinatesChargesSP.setToValue(MakeFloat4(0.0f, 0.0f, 0.0f, 0.0f));
  }

  if (m_CoordinatesChargesDP.size() != static_cast<std::size_t>(numAtoms)) {
    m_CoordinatesChargesDP.resize(numAtoms);
    m_CoordinatesChargesDP.setToValue(MakeDouble4(0.0, 0.0, 0.0, 0.0));
  }

  if (m_VelocitiesInverseMasses.size() != static_cast<std::size_t>(numAtoms)) {
    m_VelocitiesInverseMasses.resize(numAtoms);
    m_VelocitiesInverseMasses.setToValue(MakeDouble4(0.0, 0.0, 0.0, 0.0));
  }

  // A new atom count frees every atom.
  if (m_FixedAtomFlags.size() != static_cast<std::size_t>(numAtoms)) {
    m_FixedAtomFlags.resize(numAtoms);
    m_FixedAtomFlags.setToValue(0);
    m_NumFixedAtoms = 0;
    m_FixedAtomsRevision++;
  }

  return;
}

void CharmmContext::setCoordinatesCharges(
    const std::vector<Double4> &coordinatesCharges) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);
  this->makeDeviceCurrent();

  APOCHARMM_REQUIRE(
      m_NumAtoms > 0, ApoCharmmErrorCode::NotInitialized,
      "Atom count must be set before assigning coordinates and charges");

  APOCHARMM_REQUIRE(coordinatesCharges.size() ==
                        static_cast<std::size_t>(m_NumAtoms),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Coordinate and charge count mismatch; expected " +
                        std::to_string(m_NumAtoms) + ", observed " +
                        std::to_string(coordinatesCharges.size()));

  if (m_ForceManager->isInitialized() && !m_ForceManager->isComposite()) {
    APOCHARMM_REQUIRE(
        coordinatesCharges.size() ==
            static_cast<std::size_t>(m_ForceManager->getPsf()->getNumAtoms()),
        ApoCharmmErrorCode::InvalidArgument,
        "Coordinate and charge count mismatch with ForceManager; expected " +
            std::to_string(m_ForceManager->getPsf()->getNumAtoms()) +
            ", observed " + std::to_string(coordinatesCharges.size()));
  }

  for (int i = 0; i < m_NumAtoms; i++) {
    const Double4 &xyzq = coordinatesCharges[i];
    m_CoordinatesChargesSP[i] =
        MakeFloat4(static_cast<float>(xyzq.x), static_cast<float>(xyzq.y),
                   static_cast<float>(xyzq.z), static_cast<float>(xyzq.w));
    m_CoordinatesChargesDP[i] = xyzq;
  }

  m_CoordinatesVelocitiesRevision++;

  m_CoordinatesChargesSP.transferToDeviceAsync(cudaStreamLegacy);
  m_CoordinatesChargesDP.transferToDeviceAsync(cudaStreamLegacy);
  cudaCheck(cudaStreamSynchronize(cudaStreamLegacy));

  // The coordinates are stored as given. The next force calculation centers
  // the images and builds the neighbor list.
  this->markImages();

  this->finalizeSetupIfReady();

  return;
}

void CharmmContext::setCoordinatesCharges(
    const std::vector<std::vector<double>> &coordinatesCharges) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);

  std::vector<Double4> coordsCharges;
  coordsCharges.reserve(coordinatesCharges.size());

  for (const std::vector<double> &xyzq : coordinatesCharges) {
    APOCHARMM_REQUIRE(
        xyzq.size() == 4, ApoCharmmErrorCode::InvalidArgument,
        "Each coordinate and charge entry must contain exactly 4 values");

    coordsCharges.push_back(MakeDouble4(xyzq[0], xyzq[1], xyzq[2], xyzq[3]));
  }

  this->setCoordinatesCharges(coordsCharges);

  return;
}

void CharmmContext::setCoordinatesCharges(
    const std::vector<double> &coordinatesCharges) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);

  APOCHARMM_REQUIRE(
      coordinatesCharges.size() % 4 == 0, ApoCharmmErrorCode::InvalidArgument,
      "Coordinate and charge array length must be a multiple of 4; observed " +
          std::to_string(coordinatesCharges.size()));

  const std::size_t natom = coordinatesCharges.size() / 4;
  std::vector<Double4> coordsCharges(natom);

  for (std::size_t i = 0; i < natom; i++) {
    coordsCharges[i] = MakeDouble4(
        coordinatesCharges[i * 4 + 0], coordinatesCharges[i * 4 + 1],
        coordinatesCharges[i * 4 + 2], coordinatesCharges[i * 4 + 3]);
  }

  this->setCoordinatesCharges(coordsCharges);

  return;
}

void CharmmContext::setCoordinates(const std::vector<Double3> &coordinates) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);
  this->makeDeviceCurrent();

  APOCHARMM_REQUIRE(m_NumAtoms > 0, ApoCharmmErrorCode::NotInitialized,
                    "Atom count must be set before assigning coordinates");

  APOCHARMM_REQUIRE(coordinates.size() == static_cast<std::size_t>(m_NumAtoms),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Coordinate count mismatch; expected " +
                        std::to_string(m_NumAtoms) + ", observed " +
                        std::to_string(coordinates.size()));

  for (int i = 0; i < m_NumAtoms; i++) {
    m_CoordinatesChargesSP[i].x = static_cast<float>(coordinates[i].x);
    m_CoordinatesChargesSP[i].y = static_cast<float>(coordinates[i].y);
    m_CoordinatesChargesSP[i].z = static_cast<float>(coordinates[i].z);

    m_CoordinatesChargesDP[i].x = coordinates[i].x;
    m_CoordinatesChargesDP[i].y = coordinates[i].y;
    m_CoordinatesChargesDP[i].z = coordinates[i].z;
  }

  m_CoordinatesVelocitiesRevision++;

  m_CoordinatesChargesSP.transferToDeviceAsync(cudaStreamLegacy);
  m_CoordinatesChargesDP.transferToDeviceAsync(cudaStreamLegacy);
  cudaCheck(cudaStreamSynchronize(cudaStreamLegacy));

  // The coordinates are stored as given. The next force calculation centers
  // the images and builds the neighbor list.
  this->markImages();

  this->finalizeSetupIfReady();

  return;
}

void CharmmContext::setCoordinates(
    const std::vector<std::vector<double>> &coordinates) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);

  std::vector<Double3> coords;
  coords.reserve(coordinates.size());

  for (const std::vector<double> &xyz : coordinates) {
    APOCHARMM_REQUIRE(xyz.size() == 3, ApoCharmmErrorCode::InvalidArgument,
                      "Each coordinate entry must contain exactly 3 values");

    coords.push_back(MakeDouble3(xyz[0], xyz[1], xyz[2]));
  }

  this->setCoordinates(coords);

  return;
}

void CharmmContext::setCoordinates(const std::vector<double> &coordinates) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);

  APOCHARMM_REQUIRE(
      coordinates.size() % 3 == 0, ApoCharmmErrorCode::InvalidArgument,
      "Coordinate array length must be a multiple of 3; observed " +
          std::to_string(coordinates.size()));

  const std::size_t natom = coordinates.size() / 3;
  std::vector<Double3> coords(natom);

  for (std::size_t i = 0; i < natom; i++) {
    coords[i] = MakeDouble3(coordinates[i * 3 + 0], coordinates[i * 3 + 1],
                            coordinates[i * 3 + 2]);
  }

  this->setCoordinates(coords);

  return;
}

void CharmmContext::setCoordinates(const std::shared_ptr<Coordinates> crd) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);

  APOCHARMM_REQUIRE(crd != nullptr, ApoCharmmErrorCode::InvalidArgument,
                    "Coordinates must not be null");

  this->setCoordinates(crd->getCoordinatesDP());

  return;
}

void CharmmContext::setCharges(const std::vector<double> &charges) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);
  this->makeDeviceCurrent();

  APOCHARMM_REQUIRE(m_NumAtoms > 0, ApoCharmmErrorCode::NotInitialized,
                    "Atom count must be set before assigning charges");

  APOCHARMM_REQUIRE(charges.size() == static_cast<std::size_t>(m_NumAtoms),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Charge count mismatch; expected " +
                        std::to_string(m_NumAtoms) + ", observed " +
                        std::to_string(charges.size()));

  // The upload sends whole elements, so the host mirrors first take the device
  // coordinates, which dynamics may have advanced.
  m_CoordinatesChargesSP.transferToHost(cudaStreamLegacy);
  m_CoordinatesChargesDP.transferToHost(cudaStreamLegacy);

  for (int i = 0; i < m_NumAtoms; i++) {
    m_CoordinatesChargesSP[i].w = static_cast<float>(charges[i]);
    m_CoordinatesChargesDP[i].w = charges[i];
  }

  m_CoordinatesChargesSP.transferToDeviceAsync(cudaStreamLegacy);
  m_CoordinatesChargesDP.transferToDeviceAsync(cudaStreamLegacy);
  cudaCheck(cudaStreamSynchronize(cudaStreamLegacy));

  return;
}

void CharmmContext::setVelocitiesInverseMasses(
    const std::vector<Double4> &velocitiesInverseMasses) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);
  this->makeDeviceCurrent();

  APOCHARMM_REQUIRE(
      m_NumAtoms > 0, ApoCharmmErrorCode::NotInitialized,
      "Atom count must be set before assigning velocities and inverse masses");

  APOCHARMM_REQUIRE(velocitiesInverseMasses.size() ==
                        static_cast<std::size_t>(m_NumAtoms),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Velocity and inverse-mass count mismatch; expected " +
                        std::to_string(m_NumAtoms) + ", observed " +
                        std::to_string(velocitiesInverseMasses.size()));

  for (int i = 0; i < m_NumAtoms; i++)
    m_VelocitiesInverseMasses[i] = velocitiesInverseMasses[i];

  m_CoordinatesVelocitiesRevision++;

  m_VelocitiesInverseMasses.transferToDeviceAsync(cudaStreamLegacy);
  cudaCheck(cudaStreamSynchronize(cudaStreamLegacy));

  return;
}

void CharmmContext::setVelocitiesInverseMasses(
    const std::vector<std::vector<double>> &velocitiesInverseMasses) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);

  std::vector<Double4> velMass;
  velMass.reserve(velocitiesInverseMasses.size());

  for (const std::vector<double> &xyzm : velocitiesInverseMasses) {
    APOCHARMM_REQUIRE(
        xyzm.size() == 4, ApoCharmmErrorCode::InvalidArgument,
        "Each velocity and inverse-mass entry must contain exactly 4 values");

    velMass.push_back(MakeDouble4(xyzm[0], xyzm[1], xyzm[2], xyzm[3]));
  }

  this->setVelocitiesInverseMasses(velMass);

  return;
}

void CharmmContext::setVelocitiesInverseMasses(
    const std::vector<double> &velocitiesInverseMasses) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);

  APOCHARMM_REQUIRE(velocitiesInverseMasses.size() % 4 == 0,
                    ApoCharmmErrorCode::InvalidArgument,
                    "Velocity and inverse-mass array length must be a multiple "
                    "of 4; observed " +
                        std::to_string(velocitiesInverseMasses.size()));

  const std::size_t natom = velocitiesInverseMasses.size() / 4;
  std::vector<Double4> velMass(natom);

  for (std::size_t i = 0; i < natom; i++) {
    velMass[i] = MakeDouble4(
        velocitiesInverseMasses[i * 4 + 0], velocitiesInverseMasses[i * 4 + 1],
        velocitiesInverseMasses[i * 4 + 2], velocitiesInverseMasses[i * 4 + 3]);
  }

  this->setVelocitiesInverseMasses(velMass);

  return;
}

void CharmmContext::setVelocities(const std::vector<Double3> &velocities) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);
  this->makeDeviceCurrent();

  APOCHARMM_REQUIRE(m_NumAtoms > 0, ApoCharmmErrorCode::NotInitialized,
                    "Atom count must be set before assigning velocities");

  APOCHARMM_REQUIRE(velocities.size() == static_cast<std::size_t>(m_NumAtoms),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Velocity count mismatch; expected " +
                        std::to_string(m_NumAtoms) + ", observed " +
                        std::to_string(velocities.size()));

  for (int i = 0; i < m_NumAtoms; i++) {
    m_VelocitiesInverseMasses[i].x = velocities[i].x;
    m_VelocitiesInverseMasses[i].y = velocities[i].y;
    m_VelocitiesInverseMasses[i].z = velocities[i].z;
  }

  m_CoordinatesVelocitiesRevision++;

  m_VelocitiesInverseMasses.transferToDeviceAsync(cudaStreamLegacy);
  cudaCheck(cudaStreamSynchronize(cudaStreamLegacy));

  return;
}

void CharmmContext::setVelocities(
    const std::vector<std::vector<double>> &velocities) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);

  std::vector<Double3> vels;
  vels.reserve(velocities.size());

  for (const std::vector<double> &xyz : velocities) {
    APOCHARMM_REQUIRE(xyz.size() == 3, ApoCharmmErrorCode::InvalidArgument,
                      "Each velocity entry must contain exactly 3 values");

    vels.push_back(MakeDouble3(xyz[0], xyz[1], xyz[2]));
  }

  this->setVelocities(vels);

  return;
}

void CharmmContext::setVelocities(const std::vector<double> &velocities) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);

  APOCHARMM_REQUIRE(velocities.size() % 3 == 0,
                    ApoCharmmErrorCode::InvalidArgument,
                    "Velocity array length must be a multiple of 3; observed " +
                        std::to_string(velocities.size()));

  const std::size_t natom = velocities.size() / 3;
  std::vector<Double3> vels(natom);

  for (std::size_t i = 0; i < natom; i++) {
    vels[i] = MakeDouble3(velocities[i * 3 + 0], velocities[i * 3 + 1],
                          velocities[i * 3 + 2]);
  }

  this->setVelocities(vels);

  return;
}

void CharmmContext::setVelocitiesFromCHARMMVelocityFile(
    const std::string &fileName) {
  const TimerProfile::Scope scope(TimerProfile::Row::InputFiles);
  this->makeDeviceCurrent();

  APOCHARMM_REQUIRE(m_NumAtoms > 0, ApoCharmmErrorCode::NotInitialized,
                    "Atom count must be set before loading velocities from a "
                    "CHARMM velocity file");
  APOCHARMM_REQUIRE(!fileName.empty(), ApoCharmmErrorCode::InvalidArgument,
                    "CHARMM velocity file name must not be empty");

  std::ifstream fin(fileName);
  APOCHARMM_REQUIRE(fin.is_open(), ApoCharmmErrorCode::Runtime,
                    "Could not open CHARMM velocity file \"" + fileName + "\"");

  std::string line;
  bool foundAtomCount = false;
  while (std::getline(fin, line)) {
    if (!line.empty() && line[0] != '*') {
      foundAtomCount = true;
      break;
    }
  }

  APOCHARMM_REQUIRE(foundAtomCount, ApoCharmmErrorCode::Runtime,
                    "Could not read atom count from CHARMM velocity file \"" +
                        fileName + "\"");

  int fileAtomCount = 0;
  std::stringstream atomCountStream(line);
  APOCHARMM_REQUIRE(static_cast<bool>(atomCountStream >> fileAtomCount),
                    ApoCharmmErrorCode::Runtime,
                    "Could not parse atom count from CHARMM velocity file \"" +
                        fileName + "\"");

  APOCHARMM_REQUIRE(fileAtomCount == m_NumAtoms,
                    ApoCharmmErrorCode::InvalidArgument,
                    "CHARMM velocity atom count mismatch; expected " +
                        std::to_string(m_NumAtoms) + ", observed " +
                        std::to_string(fileAtomCount));

  for (int i = 0; i < m_NumAtoms; i++) {
    APOCHARMM_REQUIRE(
        static_cast<bool>(std::getline(fin, line)), ApoCharmmErrorCode::Runtime,
        "Could not read velocity record " + std::to_string(i + 1) +
            " from CHARMM velocity file \"" + fileName + "\"");

    int atomId = 0;
    int residueId = 0;
    int residueIdInSegment = 0;
    std::string residueName = "";
    std::string atomName = "";
    std::string segmentName = "";
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double bFactor = 0.0;

    std::stringstream recordStream(line);
    APOCHARMM_REQUIRE(
        static_cast<bool>(recordStream >> atomId >> residueId >> residueName >>
                          atomName >> x >> y >> z >> segmentName >>
                          residueIdInSegment >> bFactor),
        ApoCharmmErrorCode::Runtime,
        "Could not parse velocity record " + std::to_string(i + 1) +
            " from CHARMM velocity file \"" + fileName + "\"");

    m_VelocitiesInverseMasses[i].x = x;
    m_VelocitiesInverseMasses[i].y = y;
    m_VelocitiesInverseMasses[i].z = z;
  }

  m_CoordinatesVelocitiesRevision++;

  m_VelocitiesInverseMasses.transferToDeviceAsync(cudaStreamLegacy);
  cudaCheck(cudaStreamSynchronize(cudaStreamLegacy));

  return;
}

void CharmmContext::markCoordinatesVelocitiesChanged(void) {
  m_CoordinatesVelocitiesRevision++;
  return;
}

void CharmmContext::setMasses(const std::vector<double> &masses) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);
  this->makeDeviceCurrent();

  APOCHARMM_REQUIRE(m_NumAtoms > 0, ApoCharmmErrorCode::NotInitialized,
                    "Atom count must be set before assigning masses");

  APOCHARMM_REQUIRE(masses.size() == static_cast<std::size_t>(m_NumAtoms),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Mass count mismatch; expected " +
                        std::to_string(m_NumAtoms) + ", observed " +
                        std::to_string(masses.size()));

  // The upload sends whole elements, so the host mirror first takes the device
  // velocities, which dynamics may have advanced.
  m_VelocitiesInverseMasses.transferToHost(cudaStreamLegacy);

  for (int i = 0; i < m_NumAtoms; i++)
    m_VelocitiesInverseMasses[i].w = 1.0 / masses[i];

  m_VelocitiesInverseMasses.transferToDeviceAsync(cudaStreamLegacy);
  cudaCheck(cudaStreamSynchronize(cudaStreamLegacy));

  return;
}

void CharmmContext::setPeriodicBoundaryCondition(const PBC pbc) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);
  this->makeDeviceCurrent();

  APOCHARMM_REQUIRE(
      (pbc == PBC::P1) || (pbc == PBC::P21),
      ApoCharmmErrorCode::InvalidArgument,
      "Periodic boundary condition must be PBC::P1 or PBC::P21; observed " +
          std::to_string(static_cast<int>(pbc)));

  // The manager checks the value against its subscribed forces before it
  // stores it, so a rejected change leaves the manager as it was.
  m_ForceManager->applyPeriodicBoundaryCondition(pbc);

  this->finalizeSetupIfReady();

  return;
}

void CharmmContext::setCrystalType(const CRYSTAL crystalType) {
  APOCHARMM_REQUIRE((crystalType == CRYSTAL::CUBIC) ||
                        (crystalType == CRYSTAL::TETRAGONAL) ||
                        (crystalType == CRYSTAL::ORTHORHOMBIC),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Crystal type must be CRYSTAL::CUBIC, CRYSTAL::TETRAGONAL, "
                    "or CRYSTAL::ORTHORHOMBIC; observed " +
                        std::to_string(static_cast<int>(crystalType)));

  // The type and the box are stored independently, so that they can be set in
  // either order. requireCrystalBox() checks the pair where it is used.
  m_CrystalType = crystalType;

  return;
}

void CharmmContext::setBoxDimensions(const std::vector<double> &boxDimensions) {
  this->makeDeviceCurrent();

  APOCHARMM_REQUIRE(hasValidBoxDimensions(boxDimensions),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Box dimensions must contain exactly 3 finite positive "
                    "values; observed " +
                        describeBoxDimensions(boxDimensions));

  // The manager stores the box and marks the images, which the next force
  // calculation centers in the new box. The crystal type is not consulted
  // here. requireCrystalBox() checks the pair where it is used.
  m_ForceManager->applyBoxDimensions(boxDimensions);

  this->finalizeSetupIfReady();

  return;
}

void CharmmContext::updateBoxDimensions(
    const std::vector<double> &boxDimensions) {
  // The integrators center the images on their own schedule, so this path
  // does not mark them.
  m_ForceManager->checkBoxDimensions(boxDimensions);
  m_ForceManager->updateBoxDimensions(boxDimensions);

  return;
}

void CharmmContext::markImages(void) {
  m_HasCoordinates = true;
  m_ForceManager->m_ImagesStale = true;
  return;
}

bool CharmmContext::registerIntegrator(
    const std::weak_ptr<CudaIntegrator> &integrator) {
  // An integrator that no std::shared_ptr owns has no weak pointer to keep.
  if (integrator.expired())
    return false;

  m_Integrators.push_back(integrator);

  return true;
}

bool CharmmContext::hasMarkedImages(void) const {
  return m_HasCoordinates && m_ForceManager->isInitialized() &&
         m_ForceManager->m_ImagesStale;
}

void CharmmContext::setRandomSeed(const std::uint64_t randomSeed) {
  m_RandomSeed = randomSeed;
  m_RandomGenerator.seed(randomSeed);
  return;
}

void CharmmContext::useHolonomicConstraints(
    const bool usingHolonomicConstraints) {
  m_UsingHolonomicConstraints = usingHolonomicConstraints;

  // The count needs the atoms of the PSF, so a flag that is set before them is
  // only stored. Once the force manager is initialized, every setter that
  // completes or changes the setup counts again.
  const std::shared_ptr<CharmmPSF> psf = m_ForceManager->getPsf();
  if (psf == nullptr || m_NumAtoms != psf->getNumAtoms())
    return;

  const std::vector<int> &fixed = m_FixedAtomFlags.getHostArray();

  // The integrators subtract the global motions they remove.
  int ndegf = 3 * (m_NumAtoms - m_NumFixedAtoms);

  // A constraint counts when it involves at least one free atom.
  if (m_UsingHolonomicConstraints) {
    for (const Int4 &water : this->getWaterMolecules()) {
      const bool oxygenFree = (fixed[water.x] == 0);
      const bool hydrogen1Free = (fixed[water.y] == 0);
      const bool hydrogen2Free = (fixed[water.z] == 0);
      ndegf -= static_cast<int>(oxygenFree || hydrogen1Free);
      ndegf -= static_cast<int>(oxygenFree || hydrogen2Free);
      ndegf -= static_cast<int>(hydrogen1Free || hydrogen2Free);
    }

    for (const Int4 &group : m_ForceManager->getShakeAtoms().getHostArray()) {
      const bool heavyAtomFree = (fixed[group.x] == 0);
      for (const int hydrogen : {group.y, group.z, group.w}) {
        if (hydrogen != -1 && (heavyAtomFree || fixed[hydrogen] == 0))
          ndegf--;
      }
    }
  }

  // At least one degree of freedom is reported, so temperatures stay finite and
  // positive.
  if (ndegf <= 0)
    ndegf = 1;

  m_NumDegreesOfFreedom = ndegf;

  return;
}

void CharmmContext::setFixedAtoms(const AtomSelection &selection) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);
  this->makeDeviceCurrent();

  APOCHARMM_REQUIRE(m_NumAtoms > 0, ApoCharmmErrorCode::NotInitialized,
                    "Atom count must be set before fixing atoms");

  APOCHARMM_REQUIRE(selection.getNumAtoms() == m_NumAtoms,
                    ApoCharmmErrorCode::InvalidArgument,
                    "Fixed-atom selection size mismatch; expected " +
                        std::to_string(m_NumAtoms) + " atoms, observed " +
                        std::to_string(selection.getNumAtoms()));

  std::vector<int> fixedAtomFlags(m_NumAtoms, 0);
  for (const int atomIndex : selection.getAtomIndices())
    fixedAtomFlags[atomIndex] = 1;

  this->setFixedAtomFlags(fixedAtomFlags);

  if (m_ForceManager->isInitialized())
    this->useHolonomicConstraints(m_UsingHolonomicConstraints);

  return;
}

void CharmmContext::setKappa(const float kappa) {
  m_ForceManager->setKappa(kappa);
  return;
}

void CharmmContext::setCutoff(const float cutoff) {
  m_ForceManager->setCutoff(cutoff);
  return;
}

void CharmmContext::setCtonnb(const float ctonnb) {
  m_ForceManager->setCtonnb(ctonnb);
  return;
}

void CharmmContext::setCtofnb(const float ctofnb) {
  m_ForceManager->setCtofnb(ctofnb);
  return;
}

void CharmmContext::setFFTGrid(const int nfftx, const int nffty,
                               const int nfftz) {
  m_ForceManager->setFFTGrid(nfftx, nffty, nfftz);
  return;
}

void CharmmContext::setPmeSplineOrder(const int pmeSplineOrder) {
  m_ForceManager->setPmeSplineOrder(pmeSplineOrder);
  return;
}

void CharmmContext::setVdwType(const int vdwType) {
  m_ForceManager->setVdwType(vdwType);
  return;
}

int CharmmContext::getNumAtoms(void) const { return m_NumAtoms; }

int CharmmContext::getNumDegreesOfFreedom(void) const {
  return m_NumDegreesOfFreedom;
}

const CudaContainer<Float4> &
CharmmContext::getCoordinatesChargesSP(void) const {
  return m_CoordinatesChargesSP;
}

const CudaContainer<Double4> &
CharmmContext::getCoordinatesChargesDP(void) const {
  return m_CoordinatesChargesDP;
}

const CudaContainer<Double4> &
CharmmContext::getVelocitiesInverseMasses(void) const {
  return m_VelocitiesInverseMasses;
}

PBC CharmmContext::getPeriodicBoundaryCondition(void) const {
  return m_ForceManager->getPeriodicBoundaryCondition();
}

CRYSTAL CharmmContext::getCrystalType(void) const { return m_CrystalType; }

const std::vector<double> &CharmmContext::getBoxDimensions(void) const {
  return m_ForceManager->getBoxDimensions();
}

std::uint64_t CharmmContext::getRandomSeed(void) const { return m_RandomSeed; }

bool CharmmContext::usingHolonomicConstraints(void) const {
  return m_UsingHolonomicConstraints;
}

AtomSelection CharmmContext::getFixedAtoms(void) const {
  APOCHARMM_REQUIRE(m_NumAtoms > 0, ApoCharmmErrorCode::NotInitialized,
                    "Atom count must be set before querying fixed atoms");

  AtomSelection selection(m_NumAtoms);
  const std::vector<int> &fixed = m_FixedAtomFlags.getHostArray();
  for (int i = 0; i < m_NumAtoms; i++) {
    if (fixed[i] != 0)
      selection.set(i);
  }

  return selection;
}

int CharmmContext::getNumFixedAtoms(void) const { return m_NumFixedAtoms; }

std::uint64_t CharmmContext::getFixedAtomsRevision(void) const {
  return m_FixedAtomsRevision;
}

std::uint64_t CharmmContext::getCoordinatesVelocitiesRevision(void) const {
  return m_CoordinatesVelocitiesRevision;
}

const CudaContainer<int> &CharmmContext::getFixedAtomFlags(void) const {
  return m_FixedAtomFlags;
}

double CharmmContext::getVolume(void) const {
  const std::vector<double> &boxDimensions = this->getBoxDimensions();

  APOCHARMM_REQUIRE(hasValidBoxDimensions(boxDimensions),
                    ApoCharmmErrorCode::NotInitialized,
                    "Box dimensions are not set");

  return (boxDimensions[0] * boxDimensions[1] * boxDimensions[2]);
}

const std::vector<Bond> &CharmmContext::getBonds(void) const {
  this->requirePsf();
  return m_ForceManager->getPsf()->getBonds();
}

const std::vector<Int4> &CharmmContext::getWaterMolecules(void) const {
  this->requirePsf();
  return m_ForceManager->getPsf()->getWaterMolecules();
}

const CudaContainer<Int2> &CharmmContext::getGroups(void) const {
  return m_Groups;
}

const CudaContainer<Int4> &CharmmContext::getShakeAtoms(void) const {
  this->requireInitializedForceManager();
  return m_ForceManager->getShakeAtoms();
}

const CudaContainer<Float4> &CharmmContext::getShakeParams(void) const {
  this->requireInitializedForceManager();
  return m_ForceManager->getShakeParams();
}

float CharmmContext::getKappa(void) const { return m_ForceManager->getKappa(); }

float CharmmContext::getCutoff(void) const {
  return m_ForceManager->getCutoff();
}

float CharmmContext::getCtonnb(void) const {
  return m_ForceManager->getCtonnb();
}

float CharmmContext::getCtofnb(void) const {
  return m_ForceManager->getCtofnb();
}

std::vector<int> CharmmContext::getFFTGrid(void) const {
  return m_ForceManager->getFFTGrid();
}

int CharmmContext::getPmeSplineOrder(void) const {
  return m_ForceManager->getPmeSplineOrder();
}

int CharmmContext::getVdwType(void) const {
  return m_ForceManager->getVdwType();
}

int CharmmContext::getForceStride(void) const {
  this->requireInitializedForceManager();
  return m_ForceManager->getForceStride();
}

CudaContainer<Float4> &CharmmContext::getCoordinatesChargesSP(void) {
  return m_CoordinatesChargesSP;
}

CudaContainer<Double4> &CharmmContext::getCoordinatesChargesDP(void) {
  return m_CoordinatesChargesDP;
}

CudaContainer<Double4> &CharmmContext::getVelocitiesInverseMasses(void) {
  return m_VelocitiesInverseMasses;
}

std::shared_ptr<CharmmPSF> CharmmContext::getPsf(void) {
  return m_ForceManager->getPsf();
}

std::shared_ptr<CharmmParameters> CharmmContext::getPrm(void) {
  return m_ForceManager->getPrm();
}

std::shared_ptr<ForceManager> CharmmContext::getForceManager(void) {
  // A constructor cannot store the manager's backlink, so a request for the
  // manager stores it. The manager's setters reach this context through it.
  if (!m_ForceManager->hasCharmmContext())
    this->linkBackForceManager();

  return m_ForceManager;
}

CudaContainer<double> &CharmmContext::getPotentialEnergy(void) {
  this->requireInitializedForceManager();
  return m_ForceManager->getPotentialEnergy();
}

float CharmmContext::getPotentialEnergies(void) {
  this->requireInitializedForceManager();
  return m_ForceManager->getPotentialEnergies();
}

std::shared_ptr<Force<double>> CharmmContext::getForces(void) {
  this->requireInitializedForceManager();
  return m_ForceManager->getForces();
}

CudaContainer<double> &CharmmContext::getVirial(void) {
  this->requireInitializedForceManager();
  return m_ForceManager->getVirial();
}

std::vector<Bond> &CharmmContext::getBonds(void) {
  this->requirePsf();
  return m_ForceManager->getPsf()->getBonds();
}

std::vector<Int4> &CharmmContext::getWaterMolecules(void) {
  this->requirePsf();
  return m_ForceManager->getPsf()->getWaterMolecules();
}

CudaContainer<Int4> &CharmmContext::getShakeAtoms(void) {
  this->requireInitializedForceManager();
  return m_ForceManager->getShakeAtoms();
}

CudaContainer<Float4> &CharmmContext::getShakeParams(void) {
  this->requireInitializedForceManager();
  return m_ForceManager->getShakeParams();
}

void CharmmContext::assignVelocitiesAtTemperature(const double temperature) {
  const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);
  this->makeDeviceCurrent();

  APOCHARMM_REQUIRE(
      m_NumAtoms > 0, ApoCharmmErrorCode::NotInitialized,
      "Atom count must be set before assigning velocities at a temperature");

  APOCHARMM_REQUIRE(std::isfinite(temperature) && (temperature >= 0.0),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Temperature must be finite and non-negative; observed " +
                        std::to_string(temperature));

  const double kbt = charmm::constants::kBoltz * temperature;

  const std::vector<int> &fixed = m_FixedAtomFlags.getHostArray();

  for (int i = 0; i < m_NumAtoms; i++) {
    const double sd = std::sqrt(kbt * m_VelocitiesInverseMasses[i].w);
    std::normal_distribution<double> dist(0, sd);

    m_VelocitiesInverseMasses[i].x = dist(m_RandomGenerator);
    m_VelocitiesInverseMasses[i].y = dist(m_RandomGenerator);
    m_VelocitiesInverseMasses[i].z = dist(m_RandomGenerator);

    // The components are drawn first so the velocities of free atoms do not
    // depend on which atoms are fixed.
    if (fixed[i] != 0) {
      m_VelocitiesInverseMasses[i].x = 0.0;
      m_VelocitiesInverseMasses[i].y = 0.0;
      m_VelocitiesInverseMasses[i].z = 0.0;
    }
  }

  m_CoordinatesVelocitiesRevision++;

  m_VelocitiesInverseMasses.transferToDeviceAsync(cudaStreamLegacy);
  cudaCheck(cudaStreamSynchronize(cudaStreamLegacy));

  return;
}

// One launch of the image-centering kernel reflects up to this many integrator
// arrays.
static constexpr int MAX_REFLECTED_ARRAYS = 8;

// The integrator arrays of one launch, which the kernel takes by value.
struct ReflectedArrays {
  Double4 *data[MAX_REFLECTED_ARRAYS];
};

// The whole number of box lengths between a center and its image closest to
// the origin. It is zero unless that image is strictly closer, so a center
// that lies exactly on a box face stays.
__device__ static long long int
NumBoxLengthsToClosestImage(const double center, const double boxLength) {
  const long long int numBoxLengths = llround(center / boxLength);
  const double imageCenter =
      center - static_cast<double>(numBoxLengths) * boxLength;

  return (fabs(imageCenter) < fabs(center)) ? numBoxLengths : 0;
}

/**
 * @brief Moves each PSF group to its image closest to the origin.
 *
 * Each `Int2` group is an inclusive atom-index range. The kernel takes the
 * center of the group's bounding box, in double precision from the
 * double-precision coordinates, and along each axis the whole number of box
 * lengths nearest to it. The group moves along an axis by that many box
 * lengths only when the move brings its center strictly closer to the origin.
 * One call therefore brings a group back from any distance, and a center that
 * lies exactly on a box face stays. The single-precision coordinates of a
 * moved group are converted from its new double-precision ones.
 *
 * For `PBC::P21`, a move by an odd number of box lengths along X is a screw
 * operation. It also reflects the Y and Z coordinates of the group, before
 * its moves along Y and Z are chosen, the Y and Z components of its velocities
 * and forces, and those of the arrays in `reflectedArrays`, which hold the
 * displacements that the registered integrators keep.
 *
 * One launch takes `MAX_REFLECTED_ARRAYS` of those arrays. A caller with more
 * passes the others in launches before the last one, with `movesGroups`
 * false. Such a launch only reflects its arrays. It makes the test of the last
 * launch, on the coordinates that only the last launch changes.
 *
 * The caller launches this kernel on the default stream and performs a
 * device-wide synchronization. Host mirrors are intentionally not updated.
 */
__global__ static void ImageCenteringKernel(
    Double4 *__restrict__ coordinatesChargesDP,
    Float4 *__restrict__ coordinatesChargesSP,
    Double4 *__restrict__ velocitiesInverseMasses, double *__restrict__ forces,
    const int forceStride, const ReflectedArrays reflectedArrays,
    const int numReflectedArrays, const Int2 *__restrict__ groups,
    const int numGroups, const double boxX, const double boxY,
    const double boxZ, const PBC pbc, const bool movesGroups) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numGroups; i += stride) {
    const Int2 group = groups[i];

    // An empty range has no bounding box.
    if (group.y < group.x)
      continue;

    Double4 lower = coordinatesChargesDP[group.x];
    Double4 upper = lower;
    for (int j = group.x + 1; j <= group.y; j++) {
      const Double4 coordsCharges = coordinatesChargesDP[j];
      lower.x = fmin(lower.x, coordsCharges.x);
      lower.y = fmin(lower.y, coordsCharges.y);
      lower.z = fmin(lower.z, coordsCharges.z);
      upper.x = fmax(upper.x, coordsCharges.x);
      upper.y = fmax(upper.y, coordsCharges.y);
      upper.z = fmax(upper.z, coordsCharges.z);
    }

    const double centerX = 0.5 * (upper.x + lower.x);
    double centerY = 0.5 * (upper.y + lower.y);
    double centerZ = 0.5 * (upper.z + lower.z);

    const long long int numBoxesX = NumBoxLengthsToClosestImage(centerX, boxX);

    // The screw axis reflects the whole group, and with it its center.
    const bool reflects = (pbc == PBC::P21) && (numBoxesX % 2 != 0);
    if (reflects) {
      centerY = -centerY;
      centerZ = -centerZ;
    }

    const long long int numBoxesY = NumBoxLengthsToClosestImage(centerY, boxY);
    const long long int numBoxesZ = NumBoxLengthsToClosestImage(centerZ, boxZ);

    if (numBoxesX == 0 && numBoxesY == 0 && numBoxesZ == 0)
      continue;

    const double shiftX = static_cast<double>(numBoxesX) * boxX;
    const double shiftY = static_cast<double>(numBoxesY) * boxY;
    const double shiftZ = static_cast<double>(numBoxesZ) * boxZ;
    const double sign = reflects ? -1.0 : 1.0;

    for (int j = group.x; j <= group.y; j++) {
      if (reflects) {
        for (int k = 0; k < numReflectedArrays; k++) {
          Double4 *array = reflectedArrays.data[k];
          array[j].y = -array[j].y;
          array[j].z = -array[j].z;
        }
      }

      // A launch before the last one only reflects its arrays.
      if (!movesGroups)
        continue;

      Double4 coordsCharges = coordinatesChargesDP[j];
      coordsCharges.x -= shiftX;
      coordsCharges.y = sign * coordsCharges.y - shiftY;
      coordsCharges.z = sign * coordsCharges.z - shiftZ;
      coordinatesChargesDP[j] = coordsCharges;

      coordinatesChargesSP[j].x = static_cast<float>(coordsCharges.x);
      coordinatesChargesSP[j].y = static_cast<float>(coordsCharges.y);
      coordinatesChargesSP[j].z = static_cast<float>(coordsCharges.z);

      if (reflects) {
        velocitiesInverseMasses[j].y = -velocitiesInverseMasses[j].y;
        velocitiesInverseMasses[j].z = -velocitiesInverseMasses[j].z;
        forces[1 * forceStride + j] = -forces[1 * forceStride + j];
        forces[2 * forceStride + j] = -forces[2 * forceStride + j];
      }
    }
  }

  return;
}

void CharmmContext::imageCentering(void) {
  this->makeDeviceCurrent();

  this->requireInitializedForceManager();
  this->requirePsf();
  const std::vector<double> &boxDimensions = this->getBoxDimensions();
  APOCHARMM_REQUIRE(hasValidBoxDimensions(boxDimensions),
                    ApoCharmmErrorCode::NotInitialized,
                    "Box dimensions are not set");

  double *forces = this->getForces()->xyz();
  const int forceStride = this->getForceStride();

  const int numGroups = m_Groups.size();

  if (numGroups == 0)
    return;

  // A screw operation also reflects the displacements that the registered
  // integrators keep. The device pointers are asked for at every centering
  // under P21, so none is stored, and an integrator that was destroyed leaves
  // the list.
  const PBC pbc = this->getPeriodicBoundaryCondition();
  std::vector<Double4 *> arrays;
  for (auto entry = m_Integrators.begin(); entry != m_Integrators.end();) {
    const std::shared_ptr<CudaIntegrator> integrator = entry->lock();
    if (integrator == nullptr) {
      entry = m_Integrators.erase(entry);
      continue;
    }

    if (pbc == PBC::P21) {
      for (Double4 *array : integrator->getImageCenteringArrays())
        arrays.push_back(array);
    }
    ++entry;
  }

  constexpr int numThreads = 128;
  const int numBlocks = (numGroups + numThreads - 1) / numThreads;

  // One launch reflects MAX_REFLECTED_ARRAYS arrays. With more, the launches
  // before the last one reflect their arrays, and the last one also moves the
  // groups.
  const int numArrays = static_cast<int>(arrays.size());
  int numArraysPassed = 0;
  do {
    ReflectedArrays reflectedArrays{};
    int numReflectedArrays = 0;
    while (numReflectedArrays < MAX_REFLECTED_ARRAYS &&
           numArraysPassed < numArrays) {
      reflectedArrays.data[numReflectedArrays++] = arrays[numArraysPassed++];
    }

    cudaCheckLaunch(ImageCenteringKernel<<<numBlocks, numThreads>>>(
        m_CoordinatesChargesDP.getDeviceArray().data(),
        m_CoordinatesChargesSP.getDeviceArray().data(),
        m_VelocitiesInverseMasses.getDeviceArray().data(), forces, forceStride,
        reflectedArrays, numReflectedArrays, m_Groups.getDeviceArray().data(),
        numGroups, boxDimensions[0], boxDimensions[1], boxDimensions[2], pbc,
        numArraysPassed == numArrays));
  } while (numArraysPassed < numArrays);

  cudaCheck(cudaDeviceSynchronize());

  return;
}

void CharmmContext::resetNeighborList(void) {
  this->requireInitializedForceManager();

  this->imageCentering();

  m_ForceManager->resetNeighborList(
      m_CoordinatesChargesSP.getDeviceArray().data());
  m_ForceManager->m_ImagesStale = false;

  return;
}

void CharmmContext::calculatePotentialEnergy(const bool reset,
                                             const bool print) {
  this->makeDeviceCurrent();

  this->requireInitializedForceManager();

  // A setter or a restart load only marks the images. They are centered, and
  // the neighbor list is built, here, as part of the set-up. The integrators
  // and the minimizers center before they calculate forces, so only a direct
  // call gets here.
  if (this->hasMarkedImages()) {
    const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);
    this->resetNeighborList();
  }

  APOCHARMM_REQUIRE(
      !print || !m_ForceManager->isComposite(),
      ApoCharmmErrorCode::NotImplemented,
      "Energy-table printing is not implemented for composite ForceManagers");

  m_ForceManager->calcForce(m_CoordinatesChargesSP.getDeviceArray().data(),
                            reset, true, true);
  this->zeroFixedAtomForces();

  if (print)
    this->printEnergyTable();

  return;
}

void CharmmContext::calculateForces(const bool reset, const bool calcEnergy,
                                    const bool calcVirial) {
  this->makeDeviceCurrent();

  this->requireInitializedForceManager();

  // A setter or a restart load only marks the images. They are centered, and
  // the neighbor list is built, here, as part of the set-up. The integrators
  // and the minimizers center before they calculate forces, so only a direct
  // call gets here.
  if (this->hasMarkedImages()) {
    const TimerProfile::Scope scope(TimerProfile::Row::ContextSetup);
    this->resetNeighborList();
  }

  m_ForceManager->calcForce(m_CoordinatesChargesSP.getDeviceArray().data(),
                            reset, calcEnergy, calcVirial);
  this->zeroFixedAtomForces();

  return;
}

void CharmmContext::writeCoordinates(
    const std::filesystem::path &filePath) const {
  this->makeDeviceCurrent();

  APOCHARMM_REQUIRE(!filePath.empty(), ApoCharmmErrorCode::InvalidArgument,
                    "Coordinate file path must not be empty");

  this->requirePsf();

  APOCHARMM_REQUIRE(m_HasCoordinates, ApoCharmmErrorCode::NotInitialized,
                    "Coordinates must be set before they are written");

  m_CoordinatesChargesDP.transferToHost(cudaStreamLegacy);
  const std::vector<Double4> &xyzq = m_CoordinatesChargesDP.getHostArray();

  const std::shared_ptr<CharmmPSF> psf = m_ForceManager->getPsf();
  const std::vector<std::string> &segmentIdentifiers =
      psf->getSegmentIdentifiers();
  const std::vector<int> &residueIdentifiers = psf->getResidueIdentifiers();
  const std::vector<std::string> &residueNames = psf->getResidueNames();
  const std::vector<std::string> &atomNames = psf->getAtomNames();

  // The card holds the title, the atom count followed by EXT, and one
  // (2I10,2X,A8,2X,A8,3F20.10,2X,A8,2X,A8,F20.10) record per atom. An A8 field
  // holds the first eight characters, left-justified.
  std::ostringstream output;
  output << "* GENERATED BY APOCHARMM\n*\n"
         << std::setw(10) << std::to_string(m_NumAtoms) << "  EXT\n";

  int residueNumber = 0;
  for (int i = 0; i < m_NumAtoms; i++) {
    if (i == 0 || segmentIdentifiers[i] != segmentIdentifiers[i - 1] ||
        residueIdentifiers[i] != residueIdentifiers[i - 1])
      residueNumber++;

    output << std::setw(10) << std::to_string(i + 1) << std::setw(10)
           << std::to_string(residueNumber) << "  " << std::left << std::setw(8)
           << residueNames[i].substr(0, 8) << "  " << std::setw(8)
           << atomNames[i].substr(0, 8) << std::right
           << apo::format_fortran_fixed(xyzq[i].x, 20, 10)
           << apo::format_fortran_fixed(xyzq[i].y, 20, 10)
           << apo::format_fortran_fixed(xyzq[i].z, 20, 10) << "  " << std::left
           << std::setw(8) << segmentIdentifiers[i].substr(0, 8) << "  "
           << std::setw(8) << std::to_string(residueIdentifiers[i]).substr(0, 8)
           << std::right << apo::format_fortran_fixed(0.0, 20, 10) << '\n';
  }

  std::ofstream file(filePath);
  APOCHARMM_REQUIRE(file.is_open(), ApoCharmmErrorCode::Runtime,
                    "Failed to open coordinate file for writing: " +
                        filePath.string());

  file << output.str();
  file.flush();

  APOCHARMM_REQUIRE(file.good(), ApoCharmmErrorCode::Runtime,
                    "Failed to write coordinate file: " + filePath.string());

  return;
}

void CharmmContext::linkBackForceManager(void) {
  std::shared_ptr<CharmmContext> self = this->weak_from_this().lock();
  if (self == nullptr)
    return;

  m_ForceManager->setContext(self);

  return;
}

void CharmmContext::requireCrystalBox(void) const {
  APOCHARMM_REQUIRE((m_CrystalType == CRYSTAL::CUBIC) ||
                        (m_CrystalType == CRYSTAL::TETRAGONAL) ||
                        (m_CrystalType == CRYSTAL::ORTHORHOMBIC),
                    ApoCharmmErrorCode::NotInitialized,
                    "Crystal type must be configured before this operation");

  // A box is either unset or valid, so an invalid one was never set.
  const std::vector<double> &boxDimensions = this->getBoxDimensions();

  APOCHARMM_REQUIRE(
      hasValidBoxDimensions(boxDimensions), ApoCharmmErrorCode::NotInitialized,
      "Crystal box requires exactly 3 finite positive dimensions; observed "
      "none");

  APOCHARMM_REQUIRE(
      hasCompatibleCrystalDimensions(boxDimensions, m_CrystalType),
      ApoCharmmErrorCode::InvalidArgument,
      "Box dimensions " + describeBoxDimensions(boxDimensions) +
          " are incompatible with the " + describeCrystalType(m_CrystalType) +
          " crystal type");

  return;
}

void CharmmContext::makeDeviceCurrent(void) const {
  cudaCheck(cudaSetDevice(m_Device));
  return;
}

void CharmmContext::acquireDevice(void) {
  DeviceRegistry &registry = DeviceRegistry::getInstance();

  int currentDevice = 0;
  cudaCheck(cudaGetDevice(&currentDevice));
  m_Device = registry.acquireDevice(currentDevice);

  try {
    // Threads that drive several GPUs wait by sleeping instead of spinning, so
    // they leave the CPU to each other. One GPU keeps CUDA's default.
    if (registry.getNumDevicesInUse() >= 2) {
      for (int device = 0; device < registry.getNumDevices(); device++) {
        if (registry.getNumContexts(device) == 0)
          continue;
        cudaCheck(cudaSetDevice(device));
        cudaCheck(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
      }
    }

    this->makeDeviceCurrent();

    // The PCI bus id names the physical GPU, as nvidia-smi does, even when
    // CUDA_VISIBLE_DEVICES renumbers the devices.
    const cudaDeviceProp &properties = registry.getProperties(m_Device);
    char pciBusId[16];
    cudaCheck(cudaDeviceGetPCIBusId(pciBusId, sizeof(pciBusId), m_Device));

    std::ostringstream report;
    report << " GPU> CharmmContext uses CUDA device " << m_Device << " of "
           << registry.getNumDevices() << ": " << properties.name << '\n'
           << " GPU> PCI " << pciBusId << ", compute capability "
           << properties.major << '.' << properties.minor << ", "
           << properties.totalGlobalMem / (1024 * 1024)
           << " MiB, contexts on it: " << registry.getNumContexts(m_Device)
           << '\n';
    std::cout << report.str() << std::flush;
  } catch (...) {
    registry.releaseDevice(m_Device);
    m_Device = -1;
    throw;
  }

  return;
}

/**
 * @brief Implements the CHARMM energy table and its print history.
 *
 * The table comes from apo::WriteEnergyTable(), the layout of CHARMM's PRINTE.
 * The helper transfers total potential energy to host, synchronizes and
 * extracts forces, and computes GRMS as the square root of the sum of squared
 * force components divided by three times the number of free atoms, the count
 * that CHARMM's PRINTE divides by. The forces of fixed atoms are zero by
 * then, and GRMS is zero when every atom is fixed.
 *
 * The first printed delta is zero. Later deltas are measured relative to the
 * previous table printed by this context, not relative to the previous force
 * evaluation.
 */
void CharmmContext::printEnergyTable(void) {
  CudaContainer<double> &potentialEnergy = m_ForceManager->getPotentialEnergy();
  potentialEnergy.transferToHost(cudaStreamLegacy);

  const std::shared_ptr<Force<double>> forces = m_ForceManager->getForces();
  const std::size_t numAtoms = static_cast<std::size_t>(m_NumAtoms);

  std::vector<double> forceX(numAtoms);
  std::vector<double> forceY(numAtoms);
  std::vector<double> forceZ(numAtoms);

  forces->getXYZ(forceX.data(), forceY.data(), forceZ.data());

  double squaredGradientNorm = 0.0;
  for (std::size_t i = 0; i < numAtoms; i++) {
    squaredGradientNorm +=
        forceX[i] * forceX[i] + forceY[i] * forceY[i] + forceZ[i] * forceZ[i];
  }

  apo::EnergyProperties properties;
  properties.potentialEnergy = potentialEnergy[0];
  properties.energyChange =
      m_HasPreviousPrintedPotentialEnergy
          ? properties.potentialEnergy - m_PreviousPrintedPotentialEnergy
          : 0.0;
  const double numComponents =
      3.0 * static_cast<double>(m_NumAtoms - m_NumFixedAtoms);
  properties.gradientRms = (numComponents > 0.0)
                               ? std::sqrt(squaredGradientNorm / numComponents)
                               : 0.0;

  std::ostringstream output;
  apo::WriteEnergyTable(output, apo::EnergyTableType::ENER, true,
                        m_EnergyTableEvaluationCount, 0.0, properties,
                        m_ForceManager->getEnergyComponents());

  std::cout << output.str() << std::flush;

  m_PreviousPrintedPotentialEnergy = properties.potentialEnergy;
  m_HasPreviousPrintedPotentialEnergy = true;
  m_EnergyTableEvaluationCount++;

  return;
}

void CharmmContext::syncStateFromForceManager(void) {
  const std::shared_ptr<CharmmPSF> psf = m_ForceManager->getPsf();
  if (psf != nullptr) {
    const bool needToInitializeAtoms = (m_NumAtoms != psf->getNumAtoms());

    m_Groups.set(psf->getGroups());
    this->setNumAtoms(psf->getNumAtoms());

    if (needToInitializeAtoms) {
      this->setCharges(psf->getCharges());
      this->setMasses(psf->getMasses());
      this->setFixedAtomFlags(psf->getFixedAtomFlags());
    }
  }

  return;
}

bool CharmmContext::hasCompleteForceManagerState(void) const {
  return ((m_ForceManager->getPsf() != nullptr) &&
          (m_ForceManager->getPrm() != nullptr) &&
          hasValidBoxDimensions(m_ForceManager->getBoxDimensions()));
}

void CharmmContext::initializeForceManagerIfReady(void) {
  if (m_ForceManager->isInitialized()) {
    // A manager without a backlink can be initialized on its own, with a PSF
    // whose atom data the context has not imported.
    const std::shared_ptr<CharmmPSF> psf = m_ForceManager->getPsf();
    if (psf != nullptr && m_NumAtoms != psf->getNumAtoms())
      this->syncStateFromForceManager();

    return;
  }

  if (!this->hasCompleteForceManagerState())
    return;

  m_ForceManager->initialize();
  this->syncStateFromForceManager();

  return;
}

void CharmmContext::requirePsf(void) const {
  APOCHARMM_REQUIRE(m_ForceManager->getPsf() != nullptr,
                    ApoCharmmErrorCode::NotInitialized, "CharmmPSF is not set");
  return;
}

void CharmmContext::requireInitializedForceManager(void) const {
  APOCHARMM_REQUIRE(m_ForceManager->isInitialized(),
                    ApoCharmmErrorCode::NotInitialized,
                    "ForceManager is not initialized");

  return;
}

/**
 * @brief Implements the context-to-force-manager setup transition.
 *
 * The manager first receives a weak backlink when possible. Complete
 * state then triggers one initialization transition, and every initialized
 * state recomputes degree-of-freedom accounting. The images are centered, and
 * the neighbor list is built, by the next force calculation.
 */
void CharmmContext::finalizeSetupIfReady(void) {
  if (!m_ForceManager->hasCharmmContext())
    this->linkBackForceManager();

  this->initializeForceManagerIfReady();

  if (m_ForceManager->isInitialized())
    this->useHolonomicConstraints(m_UsingHolonomicConstraints);

  return;
}

void CharmmContext::setFixedAtomFlags(const std::vector<int> &fixedAtomFlags) {
  APOCHARMM_REQUIRE(
      fixedAtomFlags.size() == static_cast<std::size_t>(m_NumAtoms),
      ApoCharmmErrorCode::InvalidArgument,
      "Fixed-atom flag count mismatch; expected " + std::to_string(m_NumAtoms) +
          ", observed " + std::to_string(fixedAtomFlags.size()));

  std::vector<int> flags(fixedAtomFlags.size(), 0);
  int numFixedAtoms = 0;
  for (std::size_t i = 0; i < fixedAtomFlags.size(); i++) {
    if (fixedAtomFlags[i] != 0) {
      flags[i] = 1;
      numFixedAtoms++;
    }
  }

  m_FixedAtomFlags.set(flags);
  m_NumFixedAtoms = numFixedAtoms;
  m_FixedAtomsRevision++;

  return;
}

__global__ static void
ZeroFixedAtomForcesKernel(double *__restrict__ forces, const int forceStride,
                          const int *__restrict__ fixedAtomFlags,
                          const int numAtoms) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    if (fixedAtomFlags[i] != 0) {
      forces[0 * forceStride + i] = 0.0;
      forces[1 * forceStride + i] = 0.0;
      forces[2 * forceStride + i] = 0.0;
    }
  }

  return;
}

void CharmmContext::zeroFixedAtomForces(void) {
  if (m_NumFixedAtoms == 0)
    return;

  constexpr int numThreads = 256;
  const int numBlocks = (m_NumAtoms + numThreads - 1) / numThreads;

  cudaCheckLaunch(
      ZeroFixedAtomForcesKernel<<<numBlocks, numThreads, 0, cudaStreamLegacy>>>(
          m_ForceManager->getForces()->xyz(), this->getForceStride(),
          m_FixedAtomFlags.getDeviceArray().data(), m_NumAtoms));
  cudaCheck(cudaStreamSynchronize(cudaStreamLegacy));

  return;
}
