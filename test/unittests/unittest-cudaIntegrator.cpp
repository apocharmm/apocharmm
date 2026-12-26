// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "ApoCharmmError.h"
#include "CharmmContext.h"
#include "CharmmCrd.h"
#include "CharmmPSF.h"
#include "CharmmParameters.h"
#include "CudaIntegrator.h"
#include "CudaLeapFrogIntegrator.h"
#include "CudaVelocityVerletIntegrator.h"
#include "ForceManager.h"
#include "Subscriber.h"
#include "apo_test_helpers.h"
#include "catch.hpp"

#include <filesystem>
#include <limits>
#include <memory>
#include <string>

namespace {

constexpr int RANDOM_SEED = 314159;
constexpr double TIME_STEP = 0.002;
constexpr double TEMPERATURE = 300.0;

class CudaIntegratorProbe final : public CudaIntegrator {
public:
  // Propagation needs a center-of-mass interval; the probe removes nothing.
  explicit CudaIntegratorProbe(const double timeStep)
      : CudaIntegrator(timeStep) {
    this->setRemoveCenterOfMassFrequency(1000);
  }

  int getInitializeCount(void) const { return m_InitializeCount; }

  int getPropagateOneStepCount(void) const { return m_PropagateOneStepCount; }

  int getRunStartPressureCount(void) const { return m_RunStartPressureCount; }

  int getRunStartEnergyCount(void) const { return m_RunStartEnergyCount; }

  void setCompletedStepForTest(const unsigned long long int step) {
    m_TotNumSteps = step;
    return;
  }

public:
  int failOnAttempt = 0;
  unsigned long long int restartCompletedSteps = 0;
  std::vector<unsigned long long int> completedBeforeStep;
  std::vector<bool> energiesDue;
  std::vector<bool> pressureDue;

protected:
  void initializeImpl(void) override {
    m_InitializeCount++;
    return;
  }

  void initializeFromRestartFileImpl(
      const std::filesystem::path &rstFilePath) override {
    static_cast<void>(rstFilePath);
    m_TotNumSteps = restartCompletedSteps;
    return;
  }

  void propagateOneStepImpl(void) override {
    completedBeforeStep.push_back(this->getTotNumSteps());
    energiesDue.push_back(this->areEnergiesDueAfterStep());
    pressureDue.push_back(this->isPressureDueAfterStep());
    if (failOnAttempt == m_PropagateOneStepCount + 1) {
      APOCHARMM_THROW(ApoCharmmErrorCode::Runtime,
                      "Deliberate propagation failure");
    }
    m_PropagateOneStepCount++;
    return;
  }

  void computeRunStartState(const bool energiesNeeded,
                            const bool pressureNeeded) override {
    if (energiesNeeded)
      m_RunStartEnergyCount++;
    if (pressureNeeded)
      m_RunStartPressureCount++;
    return;
  }

private:
  int m_InitializeCount = 0;
  int m_PropagateOneStepCount = 0;
  int m_RunStartPressureCount = 0;
  int m_RunStartEnergyCount = 0;
};

class CudaIntegratorPartialProbe final : public CudaIntegrator {
public:
  using CudaIntegrator::CudaIntegrator;

protected:
  void initializeImpl(void) override { return; }
};

std::shared_ptr<CharmmContext> MakeInitializedContext(void) {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto context = std::make_shared<CharmmContext>(psf, prm);
  context->setBoxDimensions({50.0, 50.0, 50.0});
  context->setCoordinates(crd);
  context->useHolonomicConstraints(false);
  context->setRandomSeed(RANDOM_SEED);
  context->assignVelocitiesAtTemperature(TEMPERATURE);

  return context;
}

// A waterbox in a cubic box, with holonomic constraints and velocities.
// waterbox.crd is the P1 configuration, whose own box is 50 A, and
// waterbox_p21.crd the one minimized under P21 in the 50.2 A box, which has
// almost no water at its x faces. Every atom is therefore moved by 10 A
// along x, which leaves a periodic system the same, under P21 as well
// because x is the screw axis, and puts the x faces into the liquid, so that
// waters cross them within a few steps.
std::shared_ptr<CharmmContext> MakeWaterContext(const std::string &crdName,
                                                const double boxLength,
                                                const PBC pbc) {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "waterbox.psf");
  auto crd = std::make_shared<CharmmCrd>(apo_test::GetDataDir() / crdName);

  std::vector<Double3> coordinates = crd->getCoordinatesDP();
  for (Double3 &coordinate : coordinates)
    coordinate.x += 10.0;

  auto context = std::make_shared<CharmmContext>(psf, prm);
  context->setPeriodicBoundaryCondition(pbc);
  context->setBoxDimensions({boxLength, boxLength, boxLength});
  context->setCoordinates(coordinates);
  context->setRandomSeed(RANDOM_SEED);
  context->assignVelocitiesAtTemperature(TEMPERATURE);

  return context;
}

// A leapfrog or a velocity Verlet integrator with a time step of 1 fs.
std::shared_ptr<CudaIntegrator>
MakeDynamicsIntegrator(const bool useVelocityVerlet) {
  std::shared_ptr<CudaIntegrator> integrator;
  if (useVelocityVerlet)
    integrator = std::make_shared<CudaVelocityVerletIntegrator>(0.001);
  else
    integrator = std::make_shared<CudaLeapFrogIntegrator>(0.001);
  integrator->setRemoveCenterOfMassFrequency(1000);

  return integrator;
}

// The displacement arrays of an integrator, which image centering reflects
// under P21, copied to the host.
std::vector<std::vector<Double4>>
CopyDisplacements(const std::shared_ptr<CudaIntegrator> &integrator) {
  std::vector<std::vector<Double4>> displacements;

  const std::shared_ptr<CudaLeapFrogIntegrator> leapFrog =
      std::dynamic_pointer_cast<CudaLeapFrogIntegrator>(integrator);
  const std::shared_ptr<CudaVelocityVerletIntegrator> velocityVerlet =
      std::dynamic_pointer_cast<CudaVelocityVerletIntegrator>(integrator);
  if (leapFrog != nullptr) {
    displacements.push_back(
        apo_test::CopyToHost<Double4>(leapFrog->getCoordsDelta()));
    displacements.push_back(
        apo_test::CopyToHost<Double4>(leapFrog->getCoordsDeltaOld()));
  }
  if (velocityVerlet != nullptr) {
    displacements.push_back(
        apo_test::CopyToHost<Double4>(velocityVerlet->getCoordsDelta()));
  }

  return displacements;
}

// Moves the sodium of the ion pair by one box length along x, beyond the x
// face of its 50 A box, and centers the images. Under P21 the sodium comes
// back through the screw operation, and the chloride stays.
void CenterSodiumThroughTheScrewAxis(
    const std::shared_ptr<CharmmContext> &context) {
  const std::vector<Double4> coordinates =
      apo_test::CopyToHost<Double4>(context->getCoordinatesChargesDP());

  context->setCoordinates(std::vector<double>{
      coordinates[0].x + 50.0, coordinates[0].y, coordinates[0].z,
      coordinates[1].x, coordinates[1].y, coordinates[1].z});
  context->imageCentering();

  return;
}

// Checks that the screw operation reflected the y and z components of the
// sodium's displacements and left the chloride's as they were.
void CheckSodiumDisplacementsReflected(
    const std::vector<std::vector<Double4>> &before,
    const std::vector<std::vector<Double4>> &after) {
  REQUIRE(after.size() == before.size());

  for (std::size_t k = 0; k < before.size(); k++) {
    INFO("displacement array: " << k);
    REQUIRE(before[k][0].y != 0.0);
    REQUIRE(before[k][0].z != 0.0);
    CHECK(after[k][0].x == before[k][0].x);
    CHECK(after[k][0].y == -before[k][0].y);
    CHECK(after[k][0].z == -before[k][0].z);
    CHECK(after[k][1].x == before[k][1].x);
    CHECK(after[k][1].y == before[k][1].y);
    CHECK(after[k][1].z == before[k][1].z);
  }

  return;
}

// Compares a waterbox before and after one image centering under P21. A water
// whose oxygen moved by a box length along x went through the screw
// operation, so the y and z components of each of its vectors changed sign.
// Every other value is unchanged. Each entry of the two vector lists holds
// one vector per atom, such as the velocities or a displacement array.
// Returns the number of waters that went through the screw operation.
int CheckScrewReflections(
    const std::vector<Double4> &coordinatesBefore,
    const std::vector<Double4> &coordinatesAfter,
    const std::vector<std::vector<Double4>> &vectorsBefore,
    const std::vector<std::vector<Double4>> &vectorsAfter,
    const double boxLength) {
  REQUIRE(coordinatesAfter.size() == coordinatesBefore.size());
  REQUIRE(vectorsAfter.size() == vectorsBefore.size());

  int numReflected = 0;
  int numDifferent = 0;

  // Each water is three atoms, the oxygen first.
  for (std::size_t first = 0; first + 2 < coordinatesBefore.size();
       first += 3) {
    const double shift = coordinatesAfter[first].x - coordinatesBefore[first].x;
    const bool isReflected =
        shift > 0.5 * boxLength || shift < -0.5 * boxLength;
    const double sign = isReflected ? -1.0 : 1.0;
    if (isReflected)
      numReflected++;

    for (std::size_t atom = first; atom < first + 3; atom++) {
      for (std::size_t k = 0; k < vectorsBefore.size(); k++) {
        const Double4 &before = vectorsBefore[k][atom];
        const Double4 &after = vectorsAfter[k][atom];
        if (after.x != before.x || after.y != sign * before.y ||
            after.z != sign * before.z) {
          numDifferent++;
        }
      }
    }
  }
  CHECK(numDifferent == 0);

  return numReflected;
}

// The largest component of a difference vector, after each component is
// reduced by whole cell lengths to at most half a cell length. Images of one
// atom in centered systems differ by a few cell lengths at most, so each
// component is reduced by up to four.
double PeriodicDeviation(const double dx, const double dy, const double dz,
                         const std::vector<double> &cell) {
  const double differences[3] = {dx, dy, dz};

  double deviation = 0.0;
  for (int axis = 0; axis < 3; axis++) {
    double difference = differences[axis];
    for (int k = 0; k < 4 && difference > 0.5 * cell[axis]; k++)
      difference -= cell[axis];
    for (int k = 0; k < 4 && difference < -0.5 * cell[axis]; k++)
      difference += cell[axis];
    if (difference < 0.0)
      difference = -difference;
    if (difference > deviation)
      deviation = difference;
  }

  return deviation;
}

// The largest difference between a squared bond length of a water and its
// constrained value, the squares of TIP3P's 0.9572 A O-H and 1.5139 A H-H
// bonds.
double
LargestWaterBondDeviation(const std::shared_ptr<CharmmContext> &context) {
  const std::vector<Double4> coordinates =
      apo_test::CopyToHost<Double4>(context->getCoordinatesChargesDP());
  const double constrained[3] = {0.91623184, 0.91623184, 2.29189321};

  double largest = 0.0;
  for (const Int4 &water : context->getWaterMolecules()) {
    const int pairs[3][2] = {
        {water.x, water.y}, {water.x, water.z}, {water.y, water.z}};
    for (int bond = 0; bond < 3; bond++) {
      const Double4 &a = coordinates[pairs[bond][0]];
      const Double4 &b = coordinates[pairs[bond][1]];
      double deviation = (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) +
                         (a.z - b.z) * (a.z - b.z) - constrained[bond];
      if (deviation < 0.0)
        deviation = -deviation;
      if (deviation > largest)
        largest = deviation;
    }
  }

  return largest;
}

class CountingSubscriber : public Subscriber {
public:
  explicit CountingSubscriber(const int reportFrequency) : Subscriber() {
    this->setReportFrequency(reportFrequency);
  }

  void onPropagationStart(const unsigned long long int startStep,
                          const int numSteps) override {
    startSteps.push_back(startStep);
    requestedLengths.push_back(numSteps);
    if (failOnStart) {
      APOCHARMM_THROW(ApoCharmmErrorCode::Runtime,
                      "Deliberate subscriber start failure");
    }
    return;
  }

  bool needsEnergies(void) const override { return needsEnergiesFlag; }

  bool needsPressure(void) const override { return needsPressureFlag; }

  void update(void) override {
    updateCount++;
    completedSteps.push_back(m_Integrator->getTotNumSteps());
    if (failOnUpdate) {
      APOCHARMM_THROW(ApoCharmmErrorCode::Runtime,
                      "Deliberate subscriber update failure");
    }
    return;
  }

  void onPropagationEnd(void) override {
    endSteps.push_back(m_Integrator->getTotNumSteps());
    return;
  }

  int updateCount = 0;
  bool failOnStart = false;
  bool failOnUpdate = false;
  bool needsEnergiesFlag = false;
  bool needsPressureFlag = false;
  std::vector<unsigned long long int> startSteps;
  std::vector<unsigned long long int> completedSteps;
  std::vector<unsigned long long int> endSteps;
  std::vector<int> requestedLengths;
};

} // namespace

TEST_CASE("CudaIntegratorBaseConstructionAndTimeStep") {
  SECTION("DefaultConstructor") {
    CudaIntegrator integrator;

    CHECK(integrator.getTimeStep() == Approx(0.0));
    CHECK(integrator.getCharmmContext() == nullptr);
    CHECK(integrator.getSubscribers().empty() == true);
    CHECK(integrator.getCurrentPropagatedStep() == 0);
    CHECK(integrator.getTotNumSteps() == 0);
    CHECK(integrator.getNumSteps() == 0);
    CHECK(integrator.getNonbondedListUpdateFrequency() == -1);
    CHECK(integrator.getImageUpdateFrequency() == 50);
    CHECK(integrator.getRemoveCenterOfMassFrequency() == 0);
    CHECK(integrator.getPressureFrequency() == 0);
    CHECK(integrator.getEnergyChangeTolerance() == 0.0);
    CHECK(integrator.getReferenceTemperature() == Approx(298.15));
    CHECK(integrator.usingLegacyTemperature() == false);
    CHECK(integrator.getNumDegreesOfFreedom() == 0);
    CHECK(integrator.getAverageTemperatureWindowSize() == 0);
    CHECK(integrator.getAveragePressureWindowSize() == 0);
    CHECK(std::string(integrator.getIntegratorName()) == "CudaIntegrator");
    CHECK(integrator.getPropagationWallTime() == 0.0);
    CHECK(integrator.getTotalPropagationWallTime() == 0.0);
  }

  SECTION("TimeStepConstructor") {
    CudaIntegrator integrator(TIME_STEP);

    CHECK(integrator.getTimeStep() == Approx(TIME_STEP));
  }

  SECTION("SetTimeStep") {
    CudaIntegrator integrator;

    integrator.setTimeStep(TIME_STEP);
    CHECK(integrator.getTimeStep() == Approx(TIME_STEP));

    integrator.setTimeStep(0.001);
    CHECK(integrator.getTimeStep() == Approx(0.001));
  }

  SECTION("RejectsInvalidTimeStep") {
    const double infinity = std::numeric_limits<double>::infinity();

    apo_test::CheckApoCharmmError(
        []() { static_cast<void>(CudaIntegrator(0.0)); },
        ApoCharmmErrorCode::InvalidArgument,
        "Time step must be positive; observed 0.000000");

    apo_test::CheckApoCharmmError(
        [infinity]() { static_cast<void>(CudaIntegrator(infinity)); },
        ApoCharmmErrorCode::InvalidArgument,
        "Time step must be finite; observed " + std::to_string(infinity));

    CudaIntegrator integrator;

    apo_test::CheckApoCharmmError(
        [&]() { integrator.setTimeStep(0.0); },
        ApoCharmmErrorCode::InvalidArgument,
        "Time step must be positive; observed 0.000000");

    apo_test::CheckApoCharmmError([&]() { integrator.setTimeStep(infinity); },
                                  ApoCharmmErrorCode::InvalidArgument,
                                  "Time step must be finite; observed " +
                                      std::to_string(infinity));
  }

  SECTION("ValidatesFrequencies") {
    CudaIntegrator integrator;

    CHECK_NOTHROW(integrator.setNonbondedListUpdateFrequency(5));
    CHECK_NOTHROW(integrator.setImageUpdateFrequency(-1));
    CHECK_NOTHROW(integrator.setRemoveCenterOfMassFrequency(100));
    CHECK_NOTHROW(integrator.setPressureFrequency(0));
    CHECK_NOTHROW(integrator.setPressureFrequency(4));

    CHECK(integrator.getNonbondedListUpdateFrequency() == 5);
    CHECK(integrator.getImageUpdateFrequency() == -1);
    CHECK(integrator.getRemoveCenterOfMassFrequency() == 100);
    CHECK(integrator.getPressureFrequency() == 4);

    // A negative interval selects the heuristic, and zero turns removal off.
    CHECK_NOTHROW(integrator.setNonbondedListUpdateFrequency(-2));
    CHECK_NOTHROW(integrator.setRemoveCenterOfMassFrequency(0));
    CHECK(integrator.getNonbondedListUpdateFrequency() == -2);
    CHECK(integrator.getRemoveCenterOfMassFrequency() == 0);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.setNonbondedListUpdateFrequency(0); },
        ApoCharmmErrorCode::InvalidArgument,
        "Nonbonded-list update frequency must be nonzero; observed 0");

    apo_test::CheckApoCharmmError(
        [&]() { integrator.setImageUpdateFrequency(0); },
        ApoCharmmErrorCode::InvalidArgument,
        "Image update frequency must be nonzero; observed 0");

    apo_test::CheckApoCharmmError(
        [&]() { integrator.setRemoveCenterOfMassFrequency(-1); },
        ApoCharmmErrorCode::InvalidArgument,
        "Center-of-mass removal frequency must be non-negative; observed -1");

    apo_test::CheckApoCharmmError(
        [&]() { integrator.setPressureFrequency(-1); },
        ApoCharmmErrorCode::InvalidArgument,
        "Pressure frequency must be non-negative; observed -1");

    CHECK(integrator.getPressureFrequency() == 4);
  }

  SECTION("ValidatesEnergyChangeTolerance") {
    CudaIntegrator integrator;

    CHECK_NOTHROW(integrator.setEnergyChangeTolerance(20.0));
    CHECK(integrator.getEnergyChangeTolerance() == 20.0);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.setEnergyChangeTolerance(-1.0); },
        ApoCharmmErrorCode::InvalidArgument,
        "Energy-change tolerance must be non-negative; observed -1.000000");

    const double infinity = std::numeric_limits<double>::infinity();
    apo_test::CheckApoCharmmError(
        [&]() { integrator.setEnergyChangeTolerance(infinity); },
        ApoCharmmErrorCode::InvalidArgument,
        "Energy-change tolerance must be finite; observed " +
            std::to_string(infinity));

    CHECK(integrator.getEnergyChangeTolerance() == 20.0);
  }

  SECTION("NamesTheIntegratorClass") {
    CudaLeapFrogIntegrator leapFrog(TIME_STEP);
    CudaVelocityVerletIntegrator velocityVerlet(TIME_STEP);

    // The name comes from the concrete class, also through the base.
    const CudaIntegrator &leapFrogBase = leapFrog;
    const CudaIntegrator &velocityVerletBase = velocityVerlet;
    CHECK(std::string(leapFrogBase.getIntegratorName()) ==
          "CudaLeapFrogIntegrator");
    CHECK(std::string(velocityVerletBase.getIntegratorName()) ==
          "CudaVelocityVerletIntegrator");
  }
}

TEST_CASE("CudaIntegratorBaseInvalidOperations") {
  CudaIntegrator integrator(TIME_STEP);

  SECTION("InitializeRequiresContext") {
    apo_test::CheckApoCharmmError(
        [&]() { integrator.initialize(); }, ApoCharmmErrorCode::NotInitialized,
        "CharmmContext must be set before initialization");
  }

  SECTION("RestartInitializationRequiresContext") {
    const std::filesystem::path filePath = "restart.rst";

    apo_test::CheckApoCharmmError(
        [&]() { integrator.initializeFromRestartFile(filePath); },
        ApoCharmmErrorCode::NotInitialized,
        "CharmmContext must be set before initializing from a restart file");
  }

  SECTION("TemperatureAndSurfaceTensionRequireContext") {
    apo_test::CheckApoCharmmError(
        [&]() { static_cast<void>(integrator.getInstantaneousTemperature()); },
        ApoCharmmErrorCode::NotInitialized,
        "CharmmContext must be set before computing instantaneous temperature");

    apo_test::CheckApoCharmmError(
        [&]() {
          static_cast<void>(integrator.getInstantaneousSurfaceTension());
        },
        ApoCharmmErrorCode::NotInitialized,
        "CharmmContext must be set before computing instantaneous surface "
        "tension");
  }

  SECTION("PressureGettersRequireAComputedPressure") {
    const std::string noPressure =
        "No pressure has been computed since the integrator was last "
        "initialized; set a pressure frequency or attach a subscriber that "
        "needs pressure";
    const std::string noAverage =
        "No pressure has been averaged since the averages were last reset";

    apo_test::CheckApoCharmmError(
        [&]() {
          static_cast<void>(integrator.getInstantaneousPressureTensor());
        },
        ApoCharmmErrorCode::NotInitialized, noPressure);

    apo_test::CheckApoCharmmError(
        [&]() {
          static_cast<void>(integrator.getInstantaneousPressureScalar());
        },
        ApoCharmmErrorCode::NotInitialized, noPressure);

    apo_test::CheckApoCharmmError(
        [&]() { static_cast<void>(integrator.getInternalVirial()); },
        ApoCharmmErrorCode::NotInitialized, noPressure);

    apo_test::CheckApoCharmmError(
        [&]() { static_cast<void>(integrator.getAveragePressureTensor()); },
        ApoCharmmErrorCode::NotInitialized, noAverage);

    apo_test::CheckApoCharmmError(
        [&]() { static_cast<void>(integrator.getAveragePressureScalar()); },
        ApoCharmmErrorCode::NotInitialized, noAverage);
  }

  SECTION("DefaultRestartAndStepHooksAreNotImplemented") {
    const std::filesystem::path filePath = "restart.rst";

    CudaIntegratorPartialProbe probe(TIME_STEP);
    probe.setRemoveCenterOfMassFrequency(1000);
    probe.setCharmmContext(MakeInitializedContext());

    apo_test::CheckApoCharmmError(
        [&]() { probe.initializeFromRestartFile(filePath); },
        ApoCharmmErrorCode::NotImplemented,
        "CudaIntegrator::initializeFromRestartFile is not implemented by the "
        "base class");

    apo_test::CheckApoCharmmError(
        [&]() { probe.propagate(1); }, ApoCharmmErrorCode::NotImplemented,
        "CudaIntegrator::propagateOneStep is not implemented by the base "
        "class");
  }
}

TEST_CASE("CudaIntegratorBaseContextValidation") {
  SECTION("RejectsNullCharmmContext") {
    CudaIntegratorProbe integrator(TIME_STEP);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.setCharmmContext(nullptr); },
        ApoCharmmErrorCode::InvalidArgument, "CharmmContext must not be null");

    CHECK(integrator.getCharmmContext() == nullptr);
  }

  SECTION("RejectsUninitializedAtomCountWithoutPoisoningIntegrator") {
    CudaIntegratorProbe integrator(TIME_STEP);
    auto incompleteContext = std::make_shared<CharmmContext>();

    apo_test::CheckApoCharmmError(
        [&]() { integrator.setCharmmContext(incompleteContext); },
        ApoCharmmErrorCode::NotInitialized,
        "CharmmContext atom count is not initialized; observed -1");

    CHECK(integrator.getCharmmContext() == nullptr);

    auto initializedContext = MakeInitializedContext();
    CHECK_NOTHROW(integrator.setCharmmContext(initializedContext));
    CHECK(integrator.getCharmmContext() == initializedContext);
  }

  SECTION("InitializationFailureRollsBackAttachment") {
    CudaIntegrator integrator(TIME_STEP);
    auto context = MakeInitializedContext();

    apo_test::CheckApoCharmmError(
        [&]() { integrator.setCharmmContext(context); },
        ApoCharmmErrorCode::NotImplemented,
        "CudaIntegrator::initialize is not implemented by the base class");

    CHECK(integrator.getCharmmContext() == nullptr);
  }

  SECTION("RejectsSecondCharmmContext") {
    CudaIntegratorProbe integrator(TIME_STEP);
    auto context = MakeInitializedContext();
    integrator.setCharmmContext(context);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.setCharmmContext(context); },
        ApoCharmmErrorCode::InvalidArgument,
        "A CharmmContext object was already set for this CudaIntegrator.");

    CHECK(integrator.getCharmmContext() == context);
  }
}

TEST_CASE("CudaIntegratorBasePropagationValidation") {
  SECTION("RejectsZeroSteps") {
    CudaIntegratorProbe integrator(TIME_STEP);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.propagate(0); }, ApoCharmmErrorCode::InvalidArgument,
        "Number of propagation steps must be positive; observed 0");
    CHECK(integrator.getNumSteps() == 0);
    CHECK(integrator.getTotNumSteps() == 0ULL);
  }

  SECTION("RejectsNegativeSteps") {
    CudaIntegratorProbe integrator(TIME_STEP);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.propagate(-1); },
        ApoCharmmErrorCode::InvalidArgument,
        "Number of propagation steps must be positive; observed -1");
    CHECK(integrator.getNumSteps() == 0);
    CHECK(integrator.getTotNumSteps() == 0ULL);
  }

  SECTION("RequiresCharmmContext") {
    CudaIntegratorProbe integrator(TIME_STEP);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.propagate(1); }, ApoCharmmErrorCode::NotInitialized,
        "CharmmContext must be set before propagation");
  }

  SECTION("RequiresInitializedForceManager") {
    auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                  "toppar_water_ions.str");
    auto psf =
        std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
    auto context = std::make_shared<CharmmContext>(psf, prm);
    context->useHolonomicConstraints(false);
    REQUIRE(context->getForceManager() != nullptr);
    REQUIRE(context->getForceManager()->isInitialized() == false);

    CudaIntegratorProbe integrator(TIME_STEP);
    integrator.setCharmmContext(context);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.propagate(1); }, ApoCharmmErrorCode::NotInitialized,
        "ForceManager must be initialized before propagation");
  }

  SECTION("RequiresCenterOfMassInterval") {
    CudaIntegratorProbe integrator(TIME_STEP);
    integrator.setCharmmContext(MakeInitializedContext());
    integrator.setRemoveCenterOfMassFrequency(0);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.propagate(1); }, ApoCharmmErrorCode::NotInitialized,
        "Dynamics with particle-mesh Ewald needs a positive center-of-mass "
        "removal frequency; set one with setRemoveCenterOfMassFrequency()");
    CHECK(integrator.getPropagateOneStepCount() == 0);
  }

  SECTION("HeuristicRequiresBuffer") {
    auto context = MakeInitializedContext();
    context->setCutoff(12.5f);
    context->setCtofnb(12.0f);
    CudaIntegratorProbe integrator(TIME_STEP);
    integrator.setCharmmContext(context);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.propagate(1); }, ApoCharmmErrorCode::NotInitialized,
        "The nonbonded-list heuristic needs a buffer of at least 1 angstrom "
        "between the cutoff and ctofnb; observed 0.500000 angstroms. Set a "
        "positive nonbonded-list update frequency or a larger cutoff");

    // A fixed interval does not need the buffer.
    integrator.setNonbondedListUpdateFrequency(20);
    CHECK_NOTHROW(integrator.propagate(1));
  }

  SECTION("RemovedMotionsSetTheDegreesOfFreedom") {
    auto context = MakeInitializedContext();
    CudaIntegratorProbe integrator(TIME_STEP);
    integrator.setCharmmContext(context);

    // Under P1 without fixed atoms or restraints, the net translation along
    // x, y, and z is removed.
    CHECK(integrator.getNumDegreesOfFreedom() ==
          context->getNumDegreesOfFreedom() - 3);

    // A condition set on the manager reaches the context, which the integrator
    // reads: under P21 only the net translation along x is removed.
    context->getForceManager()->setPeriodicBoundaryCondition(PBC::P21);
    integrator.initialize();
    CHECK(integrator.getNumDegreesOfFreedom() ==
          context->getNumDegreesOfFreedom() - 1);
  }

  SECTION("PositiveStepCountPropagates") {
    auto context = MakeInitializedContext();
    CudaIntegratorProbe integrator(TIME_STEP);
    integrator.setCharmmContext(context);

    CHECK(integrator.getInitializeCount() == 1);
    CHECK(integrator.getPropagateOneStepCount() == 0);

    CHECK_NOTHROW(integrator.propagate(3));

    CHECK(integrator.getNumSteps() == 3);
    CHECK(integrator.getTotNumSteps() == 3ULL);
    CHECK(integrator.getCurrentPropagatedStep() == 3);
    CHECK(integrator.getPropagateOneStepCount() == 3);
    CHECK((integrator.completedBeforeStep ==
           std::vector<unsigned long long int>{0ULL, 1ULL, 2ULL}));

    CHECK_NOTHROW(integrator.propagate(2));
    CHECK(integrator.getTotNumSteps() == 5ULL);
    CHECK(integrator.getNumSteps() == 2);
  }

  SECTION("FailurePreservesOnlyCompletedSteps") {
    auto context = MakeInitializedContext();
    CudaIntegratorProbe integrator(TIME_STEP);
    integrator.setCharmmContext(context);
    integrator.failOnAttempt = 3;

    apo_test::CheckApoCharmmError([&]() { integrator.propagate(5); },
                                  ApoCharmmErrorCode::Runtime,
                                  "Deliberate propagation failure");
    CHECK(integrator.getTotNumSteps() == 2ULL);
    CHECK(integrator.getCurrentPropagatedStep() == 2);
    CHECK(integrator.getNumSteps() == 5);

    integrator.failOnAttempt = 0;
    CHECK_NOTHROW(integrator.propagate(1));
    CHECK(integrator.getTotNumSteps() == 3ULL);
    CHECK(integrator.getNumSteps() == 1);
  }

  SECTION("WallTimesCountCompletedCalls") {
    auto context = MakeInitializedContext();
    CudaIntegratorProbe integrator(TIME_STEP);
    integrator.setCharmmContext(context);

    integrator.propagate(3);
    const double firstWallTime = integrator.getPropagationWallTime();
    CHECK(firstWallTime > 0.0);
    CHECK(integrator.getTotalPropagationWallTime() == firstWallTime);

    integrator.propagate(2);
    const double secondWallTime = integrator.getPropagationWallTime();
    CHECK(secondWallTime > 0.0);
    CHECK(integrator.getTotalPropagationWallTime() ==
          Approx(firstWallTime + secondWallTime));

    // A call that fails partway counts nothing.
    integrator.failOnAttempt = integrator.getPropagateOneStepCount() + 2;
    apo_test::CheckApoCharmmError([&]() { integrator.propagate(3); },
                                  ApoCharmmErrorCode::Runtime,
                                  "Deliberate propagation failure");
    CHECK(integrator.getPropagationWallTime() == secondWallTime);
    CHECK(integrator.getTotalPropagationWallTime() ==
          Approx(firstWallTime + secondWallTime));
  }

  SECTION("WrappedGetterDerivesFromFullCount") {
    auto context = MakeInitializedContext();
    CudaIntegratorProbe integrator(TIME_STEP);
    integrator.setCharmmContext(context);
    const auto maximum =
        static_cast<unsigned long long int>(std::numeric_limits<int>::max());
    integrator.setCompletedStepForTest(maximum - 1ULL);
    CHECK(integrator.getCurrentPropagatedStep() ==
          std::numeric_limits<int>::max() - 1);

    integrator.propagate(1);
    CHECK(integrator.getTotNumSteps() == maximum);
    CHECK(integrator.getCurrentPropagatedStep() ==
          std::numeric_limits<int>::max());
    integrator.propagate(1);
    CHECK(integrator.getTotNumSteps() == maximum + 1ULL);
    CHECK(integrator.getCurrentPropagatedStep() == 0);
    integrator.propagate(1);
    CHECK(integrator.getTotNumSteps() == maximum + 2ULL);
    CHECK(integrator.getCurrentPropagatedStep() == 1);
  }

  SECTION("RejectsCompletedCounterOverflowBeforeSteps") {
    auto context = MakeInitializedContext();
    CudaIntegratorProbe integrator(TIME_STEP);
    integrator.setCharmmContext(context);
    const auto maximum = std::numeric_limits<unsigned long long int>::max();
    integrator.setCompletedStepForTest(maximum);
    apo_test::CheckApoCharmmError(
        [&]() { integrator.propagate(1); }, ApoCharmmErrorCode::InvalidArgument,
        "Requested propagation exceeds the completed-step counter range");
    CHECK(integrator.getTotNumSteps() == maximum);
    CHECK(integrator.getPropagateOneStepCount() == 0);
    CHECK(integrator.getNumSteps() == 0);
  }

  SECTION("SubscribersObserveRunAnnouncementsAndCompletedSteps") {
    auto context = MakeInitializedContext();
    context->getPotentialEnergy().setToValue(0.0);
    auto integrator = std::make_shared<CudaIntegratorProbe>(TIME_STEP);
    integrator->setCharmmContext(context);
    auto subscriber = std::make_shared<CountingSubscriber>(2);
    integrator->subscribe(subscriber);

    integrator->propagate(5);
    CHECK(
        (subscriber->startSteps == std::vector<unsigned long long int>{0ULL}));
    CHECK((subscriber->requestedLengths == std::vector<int>{5}));
    CHECK((subscriber->completedSteps ==
           std::vector<unsigned long long int>{2ULL, 4ULL}));
    CHECK((subscriber->endSteps == std::vector<unsigned long long int>{5ULL}));

    // CHARMM counts ISTEP from the start of the run, not from each call: the
    // frequency-2 subscriber reports at step 6 although this call has one step.
    integrator->propagate(1);
    CHECK((subscriber->startSteps ==
           std::vector<unsigned long long int>{0ULL, 5ULL}));
    CHECK((subscriber->requestedLengths == std::vector<int>{5, 1}));
    CHECK((subscriber->completedSteps ==
           std::vector<unsigned long long int>{2ULL, 4ULL, 6ULL}));
    CHECK((subscriber->endSteps ==
           std::vector<unsigned long long int>{5ULL, 6ULL}));
    CHECK(integrator->getTotNumSteps() == 6ULL);
    CHECK(subscriber->getStartStep().value() == 0ULL);

    // A subscriber added later begins its own run at the step count it first
    // observes, as a restarted CHARMM run would.
    auto lateSubscriber = std::make_shared<CountingSubscriber>(4);
    integrator->subscribe(lateSubscriber);
    CHECK_FALSE(lateSubscriber->getStartStep().has_value());
    integrator->propagate(3);
    CHECK(lateSubscriber->getStartStep().value() == 6ULL);
    CHECK(lateSubscriber->completedSteps.empty());
    integrator->propagate(1);
    CHECK((lateSubscriber->completedSteps ==
           std::vector<unsigned long long int>{10ULL}));
    CHECK((subscriber->completedSteps ==
           std::vector<unsigned long long int>{2ULL, 4ULL, 6ULL, 8ULL, 10ULL}));
  }

  SECTION("FrequencyChangeTakesEffectBetweenCalls") {
    auto context = MakeInitializedContext();
    context->getPotentialEnergy().setToValue(0.0);
    auto integrator = std::make_shared<CudaIntegratorProbe>(TIME_STEP);
    integrator->setCharmmContext(context);
    auto subscriber = std::make_shared<CountingSubscriber>(4);
    integrator->subscribe(subscriber);

    integrator->propagate(4);
    CHECK((subscriber->completedSteps ==
           std::vector<unsigned long long int>{4ULL}));

    // The schedule reads the frequency whenever it checks, and it still
    // counts from the start of the subscriber's run: every third step from
    // step 0.
    subscriber->setReportFrequency(3);
    integrator->propagate(5);
    CHECK((subscriber->completedSteps ==
           std::vector<unsigned long long int>{4ULL, 6ULL, 9ULL}));
    CHECK(subscriber->getStartStep().value() == 0ULL);
  }

  SECTION("SubscriberStartFailureDoesNotAdvanceClock") {
    auto context = MakeInitializedContext();
    auto integrator = std::make_shared<CudaIntegratorProbe>(TIME_STEP);
    integrator->setCharmmContext(context);
    auto subscriber = std::make_shared<CountingSubscriber>(1);
    integrator->subscribe(subscriber);
    subscriber->failOnStart = true;
    apo_test::CheckApoCharmmError([&]() { integrator->propagate(3); },
                                  ApoCharmmErrorCode::Runtime,
                                  "Deliberate subscriber start failure");
    CHECK(integrator->getTotNumSteps() == 0ULL);
    CHECK(integrator->getNumSteps() == 3);
    CHECK(integrator->getPropagateOneStepCount() == 0);
  }

  SECTION("SubscriberUpdateFailureKeepsCompletedStep") {
    auto context = MakeInitializedContext();
    context->getPotentialEnergy().setToValue(0.0);
    auto integrator = std::make_shared<CudaIntegratorProbe>(TIME_STEP);
    integrator->setCharmmContext(context);
    auto subscriber = std::make_shared<CountingSubscriber>(1);
    integrator->subscribe(subscriber);
    subscriber->failOnUpdate = true;
    apo_test::CheckApoCharmmError([&]() { integrator->propagate(3); },
                                  ApoCharmmErrorCode::Runtime,
                                  "Deliberate subscriber update failure");
    CHECK(integrator->getTotNumSteps() == 1ULL);
    CHECK((subscriber->completedSteps ==
           std::vector<unsigned long long int>{1ULL}));

    // A failed propagation does not reach the end-of-run hook.
    CHECK(subscriber->endSteps.empty());
  }

  SECTION("RestartImportStartsANewRunForAttachedSubscribers") {
    auto context = MakeInitializedContext();
    context->getPotentialEnergy().setToValue(0.0);
    auto integrator = std::make_shared<CudaIntegratorProbe>(TIME_STEP);
    integrator->setCharmmContext(context);
    auto subscriber = std::make_shared<CountingSubscriber>(4);
    integrator->subscribe(subscriber);
    integrator->propagate(3);
    CHECK(subscriber->getStartStep().value() == 0ULL);
    CHECK(subscriber->completedSteps.empty());

    // Resuming at NPRIV=1005 begins a new CHARMM-style run: the next report is
    // due at step 1009, not at the lifetime multiple 1008.
    integrator->restartCompletedSteps = 1005ULL;
    integrator->initializeFromRestartFile("unused.rst");
    CHECK_FALSE(subscriber->getStartStep().has_value());
    integrator->propagate(4);
    CHECK(subscriber->getStartStep().value() == 1005ULL);
    CHECK((subscriber->startSteps ==
           std::vector<unsigned long long int>{0ULL, 1005ULL}));
    CHECK((subscriber->completedSteps ==
           std::vector<unsigned long long int>{1009ULL}));
  }
}

TEST_CASE("CudaIntegratorBaseOnDemandEnergiesAndPressure") {
  auto context = MakeInitializedContext();
  context->getPotentialEnergy().setToValue(0.0);
  auto integrator = std::make_shared<CudaIntegratorProbe>(TIME_STEP);
  integrator->setCharmmContext(context);

  SECTION("WithoutSubscribersNothingIsDue") {
    integrator->propagate(3);

    CHECK((integrator->energiesDue == std::vector<bool>{false, false, false}));
    CHECK((integrator->pressureDue == std::vector<bool>{false, false, false}));
    CHECK(integrator->getRunStartPressureCount() == 0);
    CHECK(integrator->getRunStartEnergyCount() == 0);
  }

  SECTION("SubscriberNeedsFollowTheirSchedules") {
    auto energySubscriber = std::make_shared<CountingSubscriber>(3);
    energySubscriber->needsEnergiesFlag = true;
    auto pressureSubscriber = std::make_shared<CountingSubscriber>(3);
    pressureSubscriber->needsPressureFlag = true;
    integrator->subscribe(energySubscriber);
    integrator->subscribe(pressureSubscriber);

    integrator->propagate(6);

    // The step before a report also computes the energies, which the
    // high-frequency correction of the report uses.
    CHECK((integrator->energiesDue ==
           std::vector<bool>{false, true, true, false, true, true}));
    CHECK((integrator->pressureDue ==
           std::vector<bool>{false, false, true, false, false, true}));
    CHECK(integrator->getRunStartPressureCount() == 1);
    CHECK(integrator->getRunStartEnergyCount() == 1);

    // A continuing run does not report its starting state again.
    integrator->propagate(1);
    CHECK(integrator->getRunStartPressureCount() == 1);
    CHECK(integrator->getRunStartEnergyCount() == 1);
  }

  SECTION("EnergyChangeToleranceComputesEveryStep") {
    integrator->setEnergyChangeTolerance(20.0);

    integrator->propagate(3);

    CHECK((integrator->energiesDue == std::vector<bool>{true, true, true}));
    CHECK((integrator->pressureDue == std::vector<bool>{false, false, false}));
  }

  SECTION("PressureFrequencySelectsSteps") {
    integrator->setPressureFrequency(3);

    integrator->propagate(5);

    // The completed-step count after a step selects it.
    CHECK((integrator->pressureDue ==
           std::vector<bool>{false, false, true, false, false}));
    CHECK((integrator->energiesDue ==
           std::vector<bool>{false, false, false, false, false}));
    CHECK(integrator->getRunStartPressureCount() == 0);
  }

  SECTION("RestartImportRequestsANewRunStartPressure") {
    auto pressureSubscriber = std::make_shared<CountingSubscriber>(4);
    pressureSubscriber->needsPressureFlag = true;
    integrator->subscribe(pressureSubscriber);

    integrator->propagate(2);
    CHECK(integrator->getRunStartPressureCount() == 1);

    integrator->restartCompletedSteps = 10ULL;
    integrator->initializeFromRestartFile("unused.rst");
    integrator->propagate(1);
    CHECK(integrator->getRunStartPressureCount() == 2);
  }
}

TEST_CASE("CudaIntegratorBaseSubscriberManagement") {
  auto integrator = std::make_shared<CudaIntegrator>(TIME_STEP);

  auto sub2 = std::make_shared<CountingSubscriber>(2);
  auto sub3 = std::make_shared<CountingSubscriber>(3);

  SECTION("SubscribeNullSubscriberThrows") {
    apo_test::CheckApoCharmmError([&]() { integrator->subscribe(nullptr); },
                                  ApoCharmmErrorCode::InvalidArgument,
                                  "Subscriber must not be null");

    CHECK(integrator->getSubscribers().empty() == true);
  }

  SECTION("SubscribeRequiresSharedOwnership") {
    CudaIntegrator stackIntegrator(TIME_STEP);

    apo_test::CheckApoCharmmError(
        [&]() { stackIntegrator.subscribe(sub2); },
        ApoCharmmErrorCode::NotInitialized,
        "CudaIntegrator must be owned by std::shared_ptr before subscribing");

    CHECK(stackIntegrator.getSubscribers().empty() == true);
  }

  SECTION("SubscribeSingleSubscriber") {
    integrator->subscribe(sub2);

    REQUIRE(integrator->getSubscribers().size() == 1);

    CHECK(integrator->getSubscribers()[0] == sub2);
  }

  SECTION("SubscribeDuplicateSubscriberThrowsWithoutAddingIt") {
    integrator->subscribe(sub2);

    apo_test::CheckApoCharmmError(
        [&]() { integrator->subscribe(sub2); },
        ApoCharmmErrorCode::InvalidArgument,
        "Subscriber is already subscribed to this CudaIntegrator");

    REQUIRE(integrator->getSubscribers().size() == 1);
    CHECK(integrator->getSubscribers()[0] == sub2);
  }

  SECTION("SubscribeSubscriberList") {
    integrator->subscribe(std::vector<std::shared_ptr<Subscriber>>{sub2, sub3});

    REQUIRE(integrator->getSubscribers().size() == 2);

    CHECK(integrator->getSubscribers()[0] == sub2);
    CHECK(integrator->getSubscribers()[1] == sub3);
  }

  SECTION("UnsubscribeSingleSubscriber") {
    integrator->subscribe(std::vector<std::shared_ptr<Subscriber>>{sub2, sub3});

    integrator->unsubscribe(sub2);

    REQUIRE(integrator->getSubscribers().size() == 1);

    CHECK(integrator->getSubscribers()[0] == sub3);
  }

  SECTION("UnsubscribeSubscriberList") {
    integrator->subscribe(std::vector<std::shared_ptr<Subscriber>>{sub2, sub3});

    integrator->unsubscribe(
        std::vector<std::shared_ptr<Subscriber>>{sub2, sub3});

    CHECK(integrator->getSubscribers().empty() == true);
  }

  SECTION("UnsubscribeTheIntegratorsOwnList") {
    integrator->subscribe(std::vector<std::shared_ptr<Subscriber>>{sub2, sub3});

    // Each removal shrinks the vector that getSubscribers() returns.
    integrator->unsubscribe(integrator->getSubscribers());

    CHECK(integrator->getSubscribers().empty() == true);
  }

  SECTION("UnsubscribeNullSubscriberThrows") {
    apo_test::CheckApoCharmmError([&]() { integrator->unsubscribe(nullptr); },
                                  ApoCharmmErrorCode::InvalidArgument,
                                  "Subscriber must not be null");

    CHECK(integrator->getSubscribers().empty() == true);
  }

  SECTION("UnsubscribeMissingSubscriberThrows") {
    apo_test::CheckApoCharmmError([&]() { integrator->unsubscribe(sub2); },
                                  ApoCharmmErrorCode::InvalidArgument,
                                  "Subscriber not found (file \"\")");
  }
}

TEST_CASE("CudaIntegratorBaseImageCenteringRegistry") {
  // The integrators of the ion pair are attached, and take their steps, under
  // P1. Image centering reads the periodic boundary condition when it runs, so
  // the screw operation applies once the context is switched to P21.
  SECTION("EveryAttachedIntegratorIsReflected") {
    auto context = MakeInitializedContext();

    // Two integrators on one context. A velocity Verlet start-up without
    // constraints leaves no displacement, so one step makes one.
    auto leapFrog = MakeDynamicsIntegrator(false);
    auto velocityVerlet = MakeDynamicsIntegrator(true);
    leapFrog->setCharmmContext(context);
    velocityVerlet->setCharmmContext(context);
    velocityVerlet->propagate(1);
    context->setPeriodicBoundaryCondition(PBC::P21);

    const std::vector<std::vector<Double4>> leapFrogBefore =
        CopyDisplacements(leapFrog);
    const std::vector<std::vector<Double4>> velocityVerletBefore =
        CopyDisplacements(velocityVerlet);
    REQUIRE(leapFrogBefore.size() == 2);
    REQUIRE(velocityVerletBefore.size() == 1);

    CenterSodiumThroughTheScrewAxis(context);

    CheckSodiumDisplacementsReflected(leapFrogBefore,
                                      CopyDisplacements(leapFrog));
    CheckSodiumDisplacementsReflected(velocityVerletBefore,
                                      CopyDisplacements(velocityVerlet));
  }

  SECTION("ADestroyedIntegratorIsDropped") {
    auto context = MakeInitializedContext();

    auto kept = MakeDynamicsIntegrator(false);
    kept->setCharmmContext(context);
    {
      auto dropped = MakeDynamicsIntegrator(false);
      dropped->setCharmmContext(context);
    }
    context->setPeriodicBoundaryCondition(PBC::P21);

    // The context holds its integrators weakly, so the second one is gone. The
    // centering drops its entry and reflects the one that is left.
    const std::vector<std::vector<Double4>> before = CopyDisplacements(kept);
    CHECK_NOTHROW(CenterSodiumThroughTheScrewAxis(context));
    CheckSodiumDisplacementsReflected(before, CopyDisplacements(kept));
  }

  SECTION("AnIntegratorOfAnotherContextIsLeftAlone") {
    auto context = MakeInitializedContext();
    auto other = MakeInitializedContext();

    auto integrator = MakeDynamicsIntegrator(false);
    auto otherIntegrator = MakeDynamicsIntegrator(false);
    integrator->setCharmmContext(context);
    otherIntegrator->setCharmmContext(other);
    context->setPeriodicBoundaryCondition(PBC::P21);
    other->setPeriodicBoundaryCondition(PBC::P21);

    const std::vector<std::vector<Double4>> before =
        CopyDisplacements(integrator);
    const std::vector<std::vector<Double4>> otherBefore =
        CopyDisplacements(otherIntegrator);

    CenterSodiumThroughTheScrewAxis(context);

    CheckSodiumDisplacementsReflected(before, CopyDisplacements(integrator));

    const std::vector<std::vector<Double4>> otherAfter =
        CopyDisplacements(otherIntegrator);
    REQUIRE(otherAfter.size() == otherBefore.size());
    for (std::size_t k = 0; k < otherBefore.size(); k++)
      apo_test::CheckVectorsEqual<Double4>(otherAfter[k], otherBefore[k]);
  }

  SECTION("MoreArraysThanOneLaunchTakes") {
    auto context = MakeInitializedContext();

    // One launch of the centering kernel takes eight arrays. Five leapfrog
    // integrators hold ten, so the centering needs a launch that only
    // reflects arrays before the launch that also moves the sodium.
    std::vector<std::shared_ptr<CudaIntegrator>> integrators;
    for (int i = 0; i < 5; i++) {
      integrators.push_back(MakeDynamicsIntegrator(false));
      integrators.back()->setCharmmContext(context);
    }
    context->setPeriodicBoundaryCondition(PBC::P21);

    std::vector<std::vector<std::vector<Double4>>> before;
    for (const std::shared_ptr<CudaIntegrator> &integrator : integrators)
      before.push_back(CopyDisplacements(integrator));
    const std::vector<Double4> coordinatesBefore =
        apo_test::CopyToHost<Double4>(context->getCoordinatesChargesDP());
    const std::vector<Double4> velocitiesBefore =
        apo_test::CopyToHost<Double4>(context->getVelocitiesInverseMasses());
    REQUIRE(velocitiesBefore[0].y != 0.0);
    REQUIRE(velocitiesBefore[0].z != 0.0);

    CenterSodiumThroughTheScrewAxis(context);

    // Every array is reflected once, in whichever launch it went.
    for (std::size_t i = 0; i < integrators.size(); i++) {
      INFO("integrator: " << i);
      CheckSodiumDisplacementsReflected(before[i],
                                        CopyDisplacements(integrators[i]));
    }

    // The sodium comes back by the one box length, and its velocity is
    // reflected once: a launch that only reflects arrays changes neither.
    const std::vector<Double4> coordinatesAfter =
        apo_test::CopyToHost<Double4>(context->getCoordinatesChargesDP());
    const std::vector<Double4> velocitiesAfter =
        apo_test::CopyToHost<Double4>(context->getVelocitiesInverseMasses());
    CHECK(coordinatesAfter[0].x == (coordinatesBefore[0].x + 50.0) - 50.0);
    CHECK(velocitiesAfter[0].x == velocitiesBefore[0].x);
    CHECK(velocitiesAfter[0].y == -velocitiesBefore[0].y);
    CHECK(velocitiesAfter[0].z == -velocitiesBefore[0].z);
  }

  SECTION("PropagationUnderP21NeedsSharedOwnership") {
    // An integrator on the stack cannot register with its context. Under P1
    // nothing is reflected, so it propagates.
    auto context = MakeInitializedContext();
    CudaLeapFrogIntegrator stackIntegrator(0.001);
    stackIntegrator.setRemoveCenterOfMassFrequency(1000);
    stackIntegrator.setCharmmContext(context);
    CHECK_NOTHROW(stackIntegrator.propagate(1));

    // The check is made when the integrator is used, so the condition can be
    // set after the context was attached, or before.
    context->setPeriodicBoundaryCondition(PBC::P21);
    apo_test::CheckApoCharmmError(
        [&](void) { stackIntegrator.propagate(1); },
        ApoCharmmErrorCode::NotInitialized,
        "CudaIntegrator must be owned by std::shared_ptr before its context is "
        "attached to propagate under PBC::P21");
    CHECK(stackIntegrator.getTotNumSteps() == 1ULL);

    auto p21Context = MakeWaterContext("waterbox_p21.crd", 50.2, PBC::P21);
    CudaVelocityVerletIntegrator lateIntegrator(0.001);
    lateIntegrator.setRemoveCenterOfMassFrequency(1000);
    CHECK_NOTHROW(lateIntegrator.setCharmmContext(p21Context));
    apo_test::CheckApoCharmmError(
        [&](void) { lateIntegrator.propagate(1); },
        ApoCharmmErrorCode::NotInitialized,
        "CudaIntegrator must be owned by std::shared_ptr before its context is "
        "attached to propagate under PBC::P21");
    CHECK(lateIntegrator.getTotNumSteps() == 0ULL);

    // An integrator that a std::shared_ptr owns propagates under P21.
    auto sharedIntegrator = MakeDynamicsIntegrator(false);
    sharedIntegrator->setCharmmContext(p21Context);
    CHECK_NOTHROW(sharedIntegrator->propagate(1));
  }
}

TEST_CASE("CudaIntegratorCenteringByTheContextReflectsDisplacements") {
  constexpr double boxLength = 50.2;

  for (const bool useVelocityVerlet : {false, true}) {
    INFO("velocity Verlet: " << useVelocityVerlet);

    // Two equal runs under P21 without image updates, so that waters drift
    // across the x faces.
    auto context = MakeWaterContext("waterbox_p21.crd", boxLength, PBC::P21);
    auto twin = MakeWaterContext("waterbox_p21.crd", boxLength, PBC::P21);
    auto integrator = MakeDynamicsIntegrator(useVelocityVerlet);
    auto twinIntegrator = MakeDynamicsIntegrator(useVelocityVerlet);
    integrator->setImageUpdateFrequency(1000);
    twinIntegrator->setImageUpdateFrequency(1000);
    integrator->setCharmmContext(context);
    twinIntegrator->setCharmmContext(twin);
    integrator->propagate(60);
    twinIntegrator->propagate(60);

    // A box set between two runs marks the images, and the energy calculation
    // that follows centers them. The context starts this centering, and it
    // reflects the integrator's displacements with the velocities.
    const std::vector<Double4> coordinatesBefore =
        apo_test::CopyToHost<Double4>(context->getCoordinatesChargesDP());
    std::vector<std::vector<Double4>> vectorsBefore =
        CopyDisplacements(integrator);
    vectorsBefore.push_back(
        apo_test::CopyToHost<Double4>(context->getVelocitiesInverseMasses()));

    context->setBoxDimensions({boxLength, boxLength, boxLength});
    context->calculatePotentialEnergy();

    std::vector<std::vector<Double4>> vectorsAfter =
        CopyDisplacements(integrator);
    vectorsAfter.push_back(
        apo_test::CopyToHost<Double4>(context->getVelocitiesInverseMasses()));
    CHECK(CheckScrewReflections(
              coordinatesBefore,
              apo_test::CopyToHost<Double4>(context->getCoordinatesChargesDP()),
              vectorsBefore, vectorsAfter, boxLength) > 0);

    // The twin's images are centered by its integrator, at the start of the
    // next run. Both runs then continue the same trajectory.
    integrator->propagate(10);
    twinIntegrator->propagate(10);

    const std::vector<Double4> continued =
        apo_test::CopyToHost<Double4>(context->getCoordinatesChargesDP());
    const std::vector<Double4> twinContinued =
        apo_test::CopyToHost<Double4>(twin->getCoordinatesChargesDP());
    REQUIRE(twinContinued.size() == continued.size());

    // A difference that is not a number never compares larger, so those are
    // counted.
    double largestDifference = 0.0;
    int numNotANumber = 0;
    for (std::size_t i = 0; i < continued.size(); i++) {
      const double differences[3] = {continued[i].x - twinContinued[i].x,
                                     continued[i].y - twinContinued[i].y,
                                     continued[i].z - twinContinued[i].z};
      for (double difference : differences) {
        if (difference != difference)
          numNotANumber++;
        if (difference < 0.0)
          difference = -difference;
        if (difference > largestDifference)
          largestDifference = difference;
      }
    }
    CHECK(numNotANumber == 0);
    CHECK(largestDifference < 1.0e-6);

    // A switch from P1 to P21 between two runs. The P1 run leaves waters
    // beyond the x faces of its box, and the first centering under P21 takes
    // them through the screw operation.
    auto switched = MakeWaterContext("waterbox.crd", 50.0, PBC::P1);
    auto switchedIntegrator = MakeDynamicsIntegrator(useVelocityVerlet);
    switchedIntegrator->setImageUpdateFrequency(1000);
    switchedIntegrator->setCharmmContext(switched);
    switchedIntegrator->propagate(60);

    const std::vector<Double4> switchedBefore =
        apo_test::CopyToHost<Double4>(switched->getCoordinatesChargesDP());
    std::vector<std::vector<Double4>> switchedVectorsBefore =
        CopyDisplacements(switchedIntegrator);
    switchedVectorsBefore.push_back(
        apo_test::CopyToHost<Double4>(switched->getVelocitiesInverseMasses()));

    switched->setPeriodicBoundaryCondition(PBC::P21);
    switched->calculatePotentialEnergy();

    std::vector<std::vector<Double4>> switchedVectorsAfter =
        CopyDisplacements(switchedIntegrator);
    switchedVectorsAfter.push_back(
        apo_test::CopyToHost<Double4>(switched->getVelocitiesInverseMasses()));
    CHECK(
        CheckScrewReflections(
            switchedBefore,
            apo_test::CopyToHost<Double4>(switched->getCoordinatesChargesDP()),
            switchedVectorsBefore, switchedVectorsAfter, 50.0) > 0);
  }
}

TEST_CASE("CudaIntegratorP21RunFollowsTheDoubledP1Cell") {
  constexpr int numSteps = 100;
  constexpr double boxLength = 50.2;
  const std::vector<double> doubledBox = {2.0 * boxLength, boxLength,
                                          boxLength};

  for (const bool useVelocityVerlet : {false, true}) {
    INFO("velocity Verlet: " << useVelocityVerlet);

    // The P21 system. Its images are centered first, so that the doubled cell
    // is built from the atoms that the run starts with.
    auto context = MakeWaterContext("waterbox_p21.crd", boxLength, PBC::P21);
    context->imageCentering();

    const std::vector<Double4> coordinates =
        apo_test::CopyToHost<Double4>(context->getCoordinatesChargesDP());
    const std::vector<Double4> velocities =
        apo_test::CopyToHost<Double4>(context->getVelocitiesInverseMasses());
    const std::size_t numAtoms = coordinates.size();

    // The doubled cell is the same physics as one P1 system: every atom is
    // followed by its screw image, at (x + Lx, -y, -z) with the velocity
    // (vx, -vy, -vz), in a box of twice the length along x.
    auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                  "toppar_water_ions.str");
    auto doubledPsf = std::make_shared<CharmmPSF>(apo_test::GetDataDir() /
                                                  "waterbox_doubled.psf");
    REQUIRE(static_cast<std::size_t>(doubledPsf->getNumAtoms()) ==
            2 * numAtoms);

    std::vector<double> doubledCoordinates(6 * numAtoms);
    std::vector<double> doubledVelocities(6 * numAtoms);
    for (std::size_t i = 0; i < numAtoms; i++) {
      const std::size_t atom = 3 * i;
      const std::size_t image = 3 * (numAtoms + i);
      doubledCoordinates[atom + 0] = coordinates[i].x;
      doubledCoordinates[atom + 1] = coordinates[i].y;
      doubledCoordinates[atom + 2] = coordinates[i].z;
      doubledCoordinates[image + 0] = coordinates[i].x + boxLength;
      doubledCoordinates[image + 1] = -coordinates[i].y;
      doubledCoordinates[image + 2] = -coordinates[i].z;
      doubledVelocities[atom + 0] = velocities[i].x;
      doubledVelocities[atom + 1] = velocities[i].y;
      doubledVelocities[atom + 2] = velocities[i].z;
      doubledVelocities[image + 0] = velocities[i].x;
      doubledVelocities[image + 1] = -velocities[i].y;
      doubledVelocities[image + 2] = -velocities[i].z;
    }

    auto doubled = std::make_shared<CharmmContext>(doubledPsf, prm);
    doubled->setBoxDimensions(doubledBox);
    doubled->setCoordinates(doubledCoordinates);
    doubled->setVelocities(doubledVelocities);

    // The images are updated every 10 steps, so that waters which cross an x
    // face go through the screw operation during the run.
    auto integrator = MakeDynamicsIntegrator(useVelocityVerlet);
    auto doubledIntegrator = MakeDynamicsIntegrator(useVelocityVerlet);
    for (const std::shared_ptr<CudaIntegrator> &each :
         {integrator, doubledIntegrator}) {
      each->setImageUpdateFrequency(10);
      each->setEnergyChangeTolerance(20.0);
    }
    integrator->setCharmmContext(context);
    doubledIntegrator->setCharmmContext(doubled);

    integrator->propagate(numSteps);
    doubledIntegrator->propagate(numSteps);

    // The doubled cell repeats by (2 Lx, Ly, Lz). Each P21 atom is the atom of
    // the doubled cell or the screw image of that atom.
    const std::vector<Double4> finalCoordinates =
        apo_test::CopyToHost<Double4>(context->getCoordinatesChargesDP());
    const std::vector<Double4> doubledFinalCoordinates =
        apo_test::CopyToHost<Double4>(doubled->getCoordinatesChargesDP());

    double largestDeviation = 0.0;
    int numScrewImages = 0;
    for (std::size_t i = 0; i < numAtoms; i++) {
      const Double4 &p = finalCoordinates[i];
      const Double4 &q = doubledFinalCoordinates[i];
      const double same =
          PeriodicDeviation(p.x - q.x, p.y - q.y, p.z - q.z, doubledBox);
      const double screw = PeriodicDeviation(p.x - q.x - boxLength, p.y + q.y,
                                             p.z + q.z, doubledBox);
      if (screw < same)
        numScrewImages++;

      const double deviation = (screw < same) ? screw : same;
      if (deviation > largestDeviation)
        largestDeviation = deviation;
    }
    CHECK(largestDeviation < 0.01);

    // Waters crossed an x face during the run, so the comparison covers the
    // screw operation.
    CHECK(numScrewImages > 0);

    // The P21 system has half the energy of the doubled cell.
    CHECK(
        integrator->getHighFrequencyCorrectedTotalEnergy() ==
        Approx(0.5 * doubledIntegrator->getHighFrequencyCorrectedTotalEnergy())
            .epsilon(0.0)
            .margin(0.5));
  }
}

TEST_CASE("CudaIntegratorFollowsAConstraintSettingMadeAfterAttaching") {
  for (const bool useVelocityVerlet : {false, true}) {
    INFO("velocity Verlet: " << useVelocityVerlet);

    auto context = MakeWaterContext("waterbox.crd", 50.0, PBC::P1);
    context->useHolonomicConstraints(false);
    auto integrator = MakeDynamicsIntegrator(useVelocityVerlet);
    integrator->setCharmmContext(context);

    const int numAtoms = context->getNumAtoms();
    const int numWaters = static_cast<int>(context->getWaterMolecules().size());
    REQUIRE(numWaters > 0);

    // Attached without constraints, the integrator has three degrees of
    // freedom per atom, less the three net translations that it removes, and
    // the bonds of the waters move.
    integrator->propagate(2);
    CHECK(integrator->getNumDegreesOfFreedom() == 3 * numAtoms - 3);
    CHECK(LargestWaterBondDeviation(context) > 1.0e-4);

    // The setting changes after the attachment. The next run builds the
    // constraints and starts again from the context's coordinates and
    // velocities, so every water has the constrained geometry.
    context->useHolonomicConstraints(true);
    integrator->propagate(5);
    CHECK(integrator->getNumDegreesOfFreedom() ==
          3 * numAtoms - 3 * numWaters - 3);
    CHECK(LargestWaterBondDeviation(context) < 1.0e-8);
    CHECK(integrator->getTotNumSteps() == 7ULL);

    // Switched off again, the next run releases the bonds.
    context->useHolonomicConstraints(false);
    integrator->propagate(5);
    CHECK(integrator->getNumDegreesOfFreedom() == 3 * numAtoms - 3);
    CHECK(LargestWaterBondDeviation(context) > 1.0e-6);
  }
}
