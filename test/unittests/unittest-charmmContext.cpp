// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "AtomSelection.h"
#include "CharmmContext.h"
#include "CharmmCrd.h"
#include "CharmmPSF.h"
#include "CharmmParameters.h"
#include "Crystal.h"
#include "DeviceRegistry.h"
#include "ForceManager.h"
#include "PBC.h"
#include "apo_test_helpers.h"
#include "catch.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <streambuf>
#include <string>
#include <type_traits>
#include <vector>

namespace {

constexpr double TOLERANCE = 0.0;

const std::vector<double> BOX_DIMENSIONS = {40.0, 41.0, 42.0};

class CoutCapture {
public:
  CoutCapture(void) : m_PreviousBuffer(std::cout.rdbuf(m_Output.rdbuf())) {}

  ~CoutCapture(void) noexcept { std::cout.rdbuf(m_PreviousBuffer); }

  CoutCapture(const CoutCapture &) = delete;
  CoutCapture &operator=(const CoutCapture &) = delete;

  std::string str(void) const { return m_Output.str(); }

private:
  std::ostringstream m_Output;
  std::streambuf *m_PreviousBuffer;
};

} // namespace

TEST_CASE("CharmmContextForceManagerConstructorMirrorsBackendState") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");

  auto fm = std::make_shared<ForceManager>(psf, prm);
  fm->setBoxDimensions(BOX_DIMENSIONS);

  auto ctx = std::make_shared<CharmmContext>(fm);

  CHECK(ctx->getForceManager() == fm);
  CHECK(ctx->getPsf() == psf);
  CHECK(ctx->getPrm() == prm);

  apo_test::CheckVectorsClose<double>("CharmmContext box dimensions",
                                      ctx->getBoxDimensions(), BOX_DIMENSIONS,
                                      TOLERANCE);

  apo_test::CheckVectorsClose<double>("ForceManager box dimensions",
                                      fm->getBoxDimensions(), BOX_DIMENSIONS,
                                      TOLERANCE);

  CHECK(ctx->getPeriodicBoundaryCondition() ==
        fm->getPeriodicBoundaryCondition());

  CHECK(fm->isInitialized() == true);
}

TEST_CASE("CharmmContextStagedStateConfiguresForceManagerOnAttach") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");

  auto ctx = std::make_shared<CharmmContext>();
  ctx->setPsf(psf);
  ctx->setPrm(prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);
  ctx->setPeriodicBoundaryCondition(PBC::P21);

  auto fm = std::make_shared<ForceManager>();
  ctx->setForceManager(fm);

  CHECK(ctx->getForceManager() == fm);

  CHECK(ctx->getPsf() == psf);
  CHECK(ctx->getPrm() == prm);
  CHECK(fm->getPsf() == psf);
  CHECK(fm->getPrm() == prm);

  apo_test::CheckVectorsClose<double>("CharmmContext staged box dimensions",
                                      ctx->getBoxDimensions(), BOX_DIMENSIONS,
                                      TOLERANCE);

  apo_test::CheckVectorsClose<double>("ForceManager staged box dimensions",
                                      fm->getBoxDimensions(), BOX_DIMENSIONS,
                                      TOLERANCE);

  CHECK(ctx->getPeriodicBoundaryCondition() == PBC::P21);
  CHECK(fm->getPeriodicBoundaryCondition() == PBC::P21);
}

TEST_CASE("CharmmContextStagedStateCanLoadCoordinatesAfterBackendInitialize") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>();
  ctx->setPsf(psf);
  ctx->setPrm(prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);
  ctx->setPeriodicBoundaryCondition(PBC::P1);

  auto fm = std::make_shared<ForceManager>();
  ctx->setForceManager(fm);

  CHECK(fm->isInitialized() == true);

  CHECK_NOTHROW(ctx->setCoordinates(crd));

  CHECK(ctx->getNumAtoms() == psf->getNumAtoms());

  auto &coordinatesCharges = ctx->getCoordinatesChargesDP();
  auto &velocitiesInverseMasses = ctx->getVelocitiesInverseMasses();

  CHECK(coordinatesCharges.size() ==
        static_cast<std::size_t>(psf->getNumAtoms()));
  CHECK(velocitiesInverseMasses.size() ==
        static_cast<std::size_t>(psf->getNumAtoms()));

  coordinatesCharges.transferFromDevice();
  velocitiesInverseMasses.transferFromDevice();

  const std::vector<double> charges = psf->getCharges();
  const std::vector<double> masses = psf->getMasses();

  REQUIRE(charges.empty() == false);
  REQUIRE(masses.empty() == false);

  CHECK(coordinatesCharges[0].w == Approx(charges[0]).margin(TOLERANCE));
  CHECK(velocitiesInverseMasses[0].w ==
        Approx(1.0 / masses[0]).margin(TOLERANCE));
}

TEST_CASE("CharmmContextRejectsInvalidPeriodicBoundaryConditions") {
  CharmmContext context;

  apo_test::CheckApoCharmmError(
      [&context](void) { context.setPeriodicBoundaryCondition(PBC::UNSET); },
      ApoCharmmErrorCode::InvalidArgument,
      "Periodic boundary condition must be PBC::P1 or PBC::P21; observed 0");
  CHECK(context.getPeriodicBoundaryCondition() == PBC::P1);

  apo_test::CheckApoCharmmError(
      [&context](void) {
        context.setPeriodicBoundaryCondition(static_cast<PBC>(99));
      },
      ApoCharmmErrorCode::InvalidArgument,
      "Periodic boundary condition must be PBC::P1 or PBC::P21; observed 99");
  CHECK(context.getPeriodicBoundaryCondition() == PBC::P1);
}

TEST_CASE("CharmmContextRejectsInvalidStagedBoxDimensions") {
  CharmmContext ctx;

  const std::string message =
      "Box dimensions must contain exactly 3 finite positive values; observed ";

  apo_test::CheckApoCharmmError(
      [&ctx](void) { ctx.setBoxDimensions({40.0, 40.0}); },
      ApoCharmmErrorCode::InvalidArgument, message + "(40.000000, 40.000000)");
  apo_test::CheckApoCharmmError(
      [&ctx](void) { ctx.setBoxDimensions({40.0, 40.0, 40.0, 40.0}); },
      ApoCharmmErrorCode::InvalidArgument,
      message + "(40.000000, 40.000000, 40.000000, 40.000000)");
  apo_test::CheckApoCharmmError(
      [&ctx](void) { ctx.setBoxDimensions({40.0, 0.0, 40.0}); },
      ApoCharmmErrorCode::InvalidArgument,
      message + "(40.000000, 0.000000, 40.000000)");
  apo_test::CheckApoCharmmError(
      [&ctx](void) { ctx.setBoxDimensions({40.0, -1.0, 40.0}); },
      ApoCharmmErrorCode::InvalidArgument,
      message + "(40.000000, -1.000000, 40.000000)");

  for (const double value : {std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()}) {
    apo_test::CheckApoCharmmError(
        [&ctx, value](void) { ctx.setBoxDimensions({40.0, value, 40.0}); },
        ApoCharmmErrorCode::InvalidArgument,
        message + "(40.000000, " + std::to_string(value) + ", 40.000000)");
  }
}

TEST_CASE("CharmmContextOwnsExplicitCrystalType") {
  static_assert(!std::is_copy_assignable<CharmmContext>::value,
                "A context owns its GPU slot, so it cannot be assigned");
  static_assert(!std::is_copy_constructible<CharmmContext>::value,
                "A context owns its GPU slot and its force manager, so it "
                "cannot be copied");

  CharmmContext context;
  CHECK(context.getCrystalType() == CRYSTAL::UNSET);
  apo_test::CheckApoCharmmError(
      [&context](void) { context.requireCrystalBox(); },
      ApoCharmmErrorCode::NotInitialized,
      "Crystal type must be configured before this operation");
  for (const CRYSTAL type : {CRYSTAL::UNSET, static_cast<CRYSTAL>(99)}) {
    apo_test::CheckApoCharmmError(
        [&context, type](void) { context.setCrystalType(type); },
        ApoCharmmErrorCode::InvalidArgument,
        "Crystal type must be CRYSTAL::CUBIC, CRYSTAL::TETRAGONAL, or "
        "CRYSTAL::ORTHORHOMBIC; observed " +
            std::to_string(static_cast<int>(type)));
  }

  context.setCrystalType(CRYSTAL::CUBIC);
  CHECK(context.getCrystalType() == CRYSTAL::CUBIC);
  apo_test::CheckApoCharmmError(
      [&context](void) { context.requireCrystalBox(); },
      ApoCharmmErrorCode::NotInitialized,
      "Crystal box requires exactly 3 finite positive dimensions; observed "
      "none");

  context.setBoxDimensions({40.0, 40.0, 40.0});
  CHECK_NOTHROW(context.requireCrystalBox());
  CHECK_NOTHROW(context.setCrystalType(CRYSTAL::CUBIC));
  CHECK_NOTHROW(context.setCrystalType(CRYSTAL::ORTHORHOMBIC));
  CHECK(context.getCrystalType() == CRYSTAL::ORTHORHOMBIC);
  CHECK((context.getBoxDimensions() == std::vector<double>{40.0, 40.0, 40.0}));
  CHECK_NOTHROW(context.setCrystalType(CRYSTAL::ORTHORHOMBIC));
  context.setBoxDimensions({40.0, 41.0, 42.0});

  // The type and the box are stored independently. The check of the pair
  // reports a cubic type with unequal lengths.
  CHECK_NOTHROW(context.setCrystalType(CRYSTAL::CUBIC));
  CHECK(context.getCrystalType() == CRYSTAL::CUBIC);
  CHECK((context.getBoxDimensions() == std::vector<double>{40.0, 41.0, 42.0}));
  apo_test::CheckApoCharmmError(
      [&context](void) { context.requireCrystalBox(); },
      ApoCharmmErrorCode::InvalidArgument,
      "Box dimensions (40.000000, 41.000000, 42.000000) are incompatible with "
      "the cubic (X == Y == Z) crystal type");
  CHECK_NOTHROW(context.setCrystalType(CRYSTAL::ORTHORHOMBIC));
  CHECK_NOTHROW(context.requireCrystalBox());
  apo_test::CheckApoCharmmError(
      [&context](void) { context.setCrystalType(CRYSTAL::UNSET); },
      ApoCharmmErrorCode::InvalidArgument,
      "Crystal type must be CRYSTAL::CUBIC, CRYSTAL::TETRAGONAL, or "
      "CRYSTAL::ORTHORHOMBIC; observed 0");
  CHECK(context.getCrystalType() == CRYSTAL::ORTHORHOMBIC);
}

TEST_CASE("CharmmContextValidatesCrystalBoxCompatibility") {
  SECTION("SelectionAfterLengthsDoesNotInferType") {
    CharmmContext context;
    context.setBoxDimensions({40.0, 41.0, 42.0});
    CHECK(context.getCrystalType() == CRYSTAL::UNSET);

    // The setter stores the type, and the check of the pair reports it.
    context.setCrystalType(CRYSTAL::CUBIC);
    CHECK(context.getCrystalType() == CRYSTAL::CUBIC);
    apo_test::CheckApoCharmmError(
        [&context](void) { context.requireCrystalBox(); },
        ApoCharmmErrorCode::InvalidArgument,
        "Box dimensions (40.000000, 41.000000, 42.000000) are incompatible "
        "with the cubic (X == Y == Z) crystal type");
    context.setCrystalType(CRYSTAL::ORTHORHOMBIC);
    CHECK_NOTHROW(context.requireCrystalBox());
  }

  SECTION("CubicAndTetragonalLengthUpdates") {
    for (const CRYSTAL type : {CRYSTAL::CUBIC, CRYSTAL::TETRAGONAL}) {
      CharmmContext context;
      context.setCrystalType(type);
      context.setBoxDimensions({40.0, 40.0, 40.0});
      CHECK_NOTHROW(context.requireCrystalBox());
      const std::string crystal = (type == CRYSTAL::CUBIC)
                                      ? "cubic (X == Y == Z)"
                                      : "tetragonal (X == Y)";

      // The box setter stores any lengths, and the check of the pair reports
      // the ones that do not fit the type.
      context.setBoxDimensions({40.0, 41.0, 40.0});
      CHECK((context.getBoxDimensions() ==
             std::vector<double>{40.0, 41.0, 40.0}));
      apo_test::CheckApoCharmmError(
          [&context](void) { context.requireCrystalBox(); },
          ApoCharmmErrorCode::InvalidArgument,
          "Box dimensions (40.000000, 41.000000, 40.000000) are incompatible "
          "with the " +
              crystal + " crystal type");

      context.setBoxDimensions({40.0, 40.0, 42.0});
      if (type == CRYSTAL::CUBIC) {
        apo_test::CheckApoCharmmError(
            [&context](void) { context.requireCrystalBox(); },
            ApoCharmmErrorCode::InvalidArgument,
            "Box dimensions (40.000000, 40.000000, 42.000000) are incompatible "
            "with the cubic (X == Y == Z) crystal type");
      } else {
        CHECK_NOTHROW(context.requireCrystalBox());
      }
    }
  }

  SECTION("ManagerWithoutABacklinkIsRevalidated") {
    // A context on the stack cannot give its manager a backlink, so the
    // manager stores a box itself, and the crystal type is checked later.
    CharmmContext context;
    context.setCrystalType(CRYSTAL::CUBIC);
    context.setBoxDimensions({40.0, 40.0, 40.0});
    const std::shared_ptr<ForceManager> manager = context.getForceManager();
    CHECK(manager->hasCharmmContext() == false);
    manager->setBoxDimensions({40.0, 41.0, 40.0});
    CHECK(
        (context.getBoxDimensions() == std::vector<double>{40.0, 41.0, 40.0}));
    apo_test::CheckApoCharmmError(
        [&context](void) { context.requireCrystalBox(); },
        ApoCharmmErrorCode::InvalidArgument,
        "Box dimensions (40.000000, 41.000000, 40.000000) are incompatible "
        "with the cubic (X == Y == Z) crystal type");
  }

  SECTION("UnconfiguredManagerCanBeStaged") {
    auto manager = std::make_shared<ForceManager>();
    CharmmContext context;
    context.setCrystalType(CRYSTAL::CUBIC);
    CHECK_NOTHROW(context.setForceManager(manager));
    CHECK(context.getForceManager() == manager);
    CHECK(context.getCrystalType() == CRYSTAL::CUBIC);
  }

  SECTION("ManagerImportCannotOverrideSelectedType") {
    auto manager = std::make_shared<ForceManager>();
    manager->setBoxDimensions({40.0, 41.0, 42.0});
    CharmmContext context;
    context.setCrystalType(CRYSTAL::CUBIC);

    // The manager is taken with its box, the type stays, and the check of the
    // pair reports the conflict.
    CHECK_NOTHROW(context.setForceManager(manager));
    CHECK(context.getForceManager() == manager);
    CHECK(context.getCrystalType() == CRYSTAL::CUBIC);
    apo_test::CheckApoCharmmError(
        [&context](void) { context.requireCrystalBox(); },
        ApoCharmmErrorCode::InvalidArgument,
        "Box dimensions (40.000000, 41.000000, 42.000000) are incompatible "
        "with the cubic (X == Y == Z) crystal type");
  }
}

TEST_CASE("ForceManagerContextBackPointerDoesNotOwnCharmmContext") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto fm = std::make_shared<ForceManager>(psf, prm);
  fm->setBoxDimensions(BOX_DIMENSIONS);

  {
    auto ctx = std::make_shared<CharmmContext>(fm);
    ctx->setCoordinates(crd);

    CHECK(fm->hasCharmmContext() == true);
    CHECK(fm->getContext() == ctx);
  }

  CHECK(fm->hasCharmmContext() == false);
  CHECK(fm->getContext() == nullptr);
}

TEST_CASE("CharmmContextAlwaysHasAForceManager") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");

  SECTION("DefaultConstructionCreatesAnEmptyManager") {
    auto ctx = std::make_shared<CharmmContext>();
    const std::shared_ptr<ForceManager> fm = ctx->getForceManager();
    REQUIRE(fm != nullptr);
    CHECK(fm->isInitialized() == false);
    CHECK(ctx->getPsf() == nullptr);
    CHECK(ctx->getPrm() == nullptr);

    // getForceManager() stores the backlink that the constructor could not.
    CHECK(fm->getContext() == ctx);

    // The four values live in the manager, where the context reads them.
    ctx->setPsf(psf);
    ctx->setPrm(prm);
    ctx->setPeriodicBoundaryCondition(PBC::P21);
    ctx->setBoxDimensions(BOX_DIMENSIONS);
    CHECK(fm->getPsf() == psf);
    CHECK(fm->getPrm() == prm);
    CHECK(fm->getPeriodicBoundaryCondition() == PBC::P21);
    CHECK(&ctx->getBoxDimensions() == &fm->getBoxDimensions());
    CHECK(fm->isInitialized() == true);
  }

  SECTION("ReplacementCarriesTheValuesOver") {
    auto ctx = std::make_shared<CharmmContext>(psf, prm);
    ctx->setPeriodicBoundaryCondition(PBC::P21);
    ctx->setBoxDimensions(BOX_DIMENSIONS);
    const std::shared_ptr<ForceManager> first = ctx->getForceManager();
    REQUIRE(first->getContext() == ctx);

    auto second = std::make_shared<ForceManager>();
    ctx->setForceManager(second);

    CHECK(ctx->getForceManager() == second);
    CHECK(second->getPsf() == psf);
    CHECK(second->getPrm() == prm);
    CHECK(second->getPeriodicBoundaryCondition() == PBC::P21);
    apo_test::CheckVectorsClose<double>("replacement box dimensions",
                                        second->getBoxDimensions(),
                                        BOX_DIMENSIONS, TOLERANCE);
    CHECK(second->isInitialized() == true);
    CHECK(second->getContext() == ctx);
    CHECK(first->getContext() == nullptr);
  }

  SECTION("FreshContextKeepsTheConditionOfItsManager") {
    auto fm = std::make_shared<ForceManager>(psf, prm);
    fm->setPeriodicBoundaryCondition(PBC::P21);
    fm->setBoxDimensions(BOX_DIMENSIONS);

    // A context that never set a condition leaves the manager's in place.
    auto ctx = std::make_shared<CharmmContext>(fm);
    CHECK(ctx->getPeriodicBoundaryCondition() == PBC::P21);
    CHECK(fm->getPeriodicBoundaryCondition() == PBC::P21);
  }

  SECTION("OnlyAConditionThatWasSetIsCarriedOver") {
    // A context on the stack gives its manager no backlink. The manager still
    // records that its condition was set, so the next manager receives it.
    CharmmContext context;
    context.getForceManager()->setPeriodicBoundaryCondition(PBC::P21);
    auto next = std::make_shared<ForceManager>();
    context.setForceManager(next);
    CHECK(next->getPeriodicBoundaryCondition() == PBC::P21);

    // The P1 of a manager whose condition was never set is not carried over.
    CharmmContext other;
    other.setForceManager(std::make_shared<ForceManager>());
    auto last = std::make_shared<ForceManager>();
    last->setPeriodicBoundaryCondition(PBC::P21);
    other.setForceManager(last);
    CHECK(last->getPeriodicBoundaryCondition() == PBC::P21);
  }

  SECTION("ManagerWithoutABacklinkStillMarksTheImages") {
    // A context on the stack gives its manager no backlink. The manager marks
    // the images itself, so the next force calculation centers them.
    CharmmContext context(psf, prm);
    context.setBoxDimensions(BOX_DIMENSIONS);
    context.setCoordinates(
        std::vector<double>{18.0, 0.0, 0.0, 2.82, 2.82, 2.82});
    context.calculateForces(false, true, false);
    const std::shared_ptr<ForceManager> fm = context.getForceManager();
    REQUIRE(fm->hasCharmmContext() == false);

    fm->setBoxDimensions({30.0, 41.0, 42.0});
    context.calculateForces(false, true, false);
    CHECK(
        apo_test::CopyToHost<Double4>(context.getCoordinatesChargesDP())[0].x ==
        -12.0);
  }

  SECTION("NewInitializationBuildsANewNeighborList") {
    auto ctx = std::make_shared<CharmmContext>(psf, prm);
    ctx->setBoxDimensions(BOX_DIMENSIONS);
    ctx->setCoordinates(std::vector<double>{0.0, 0.0, 0.0, 2.82, 2.82, 2.82});
    ctx->calculatePotentialEnergy();
    const double energy = apo_test::CopyScalarToHost(ctx->getPotentialEnergy());

    // Setting the PSF again initializes the manager again, which leaves it
    // without a neighbor list. The next force calculation builds one.
    ctx->setPsf(psf);
    REQUIRE(ctx->getForceManager()->isInitialized());
    ctx->calculatePotentialEnergy();
    CHECK(apo_test::CopyScalarToHost(ctx->getPotentialEnergy()) ==
          Approx(energy).epsilon(0.0).margin(1.0e-8));
  }

  SECTION("ManagerInitializedOnItsOwnIsImported") {
    // A context on the stack gives its manager no backlink, so the manager
    // can be completed and initialized without the context. The next context
    // setter imports the atom data of the manager's PSF.
    CharmmContext context;
    const std::shared_ptr<ForceManager> fm = context.getForceManager();
    fm->setPsf(psf);
    fm->setPrm(prm);
    fm->setBoxDimensions(BOX_DIMENSIONS);
    fm->initialize();
    CHECK(context.getNumAtoms() == -1);

    context.setPeriodicBoundaryCondition(PBC::P1);
    CHECK(context.getNumAtoms() == 2);
    CHECK(context.getNumDegreesOfFreedom() == 6);
  }
}

TEST_CASE("CharmmContextSetupDoesNotDependOnSetterOrder") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");

  // The sodium lies outside the 24 A box. Wrapped into it, x = 25 becomes 1.
  // Wrapped into a 40 A box first, it would become -15 and then 9.
  const std::vector<double> coordinates = {25.0, 1.0, 2.0, 2.82, 2.82, 2.82};
  const std::vector<double> box = {24.0, 24.0, 24.0};

  std::vector<double> energies;
  std::vector<double> sodiumX;
  for (int order = 0; order < 4; order++) {
    auto ctx = std::make_shared<CharmmContext>(psf, prm);
    const std::shared_ptr<ForceManager> fm = ctx->getForceManager();

    switch (order) {
    case 0:
      // Distances, box, coordinates.
      ctx->setCutoff(11.0f);
      ctx->setCtofnb(10.0f);
      ctx->setCtonnb(9.0f);
      ctx->setBoxDimensions(box);
      ctx->setCoordinates(coordinates);
      break;
    case 1:
      // The box first, while the default cutoff of 14 A does not fit it.
      ctx->setBoxDimensions(box);
      ctx->setCoordinates(coordinates);
      ctx->setCutoff(11.0f);
      ctx->setCtofnb(10.0f);
      ctx->setCtonnb(9.0f);
      break;
    case 2:
      // Coordinates first, then another box, then the final box.
      ctx->setCoordinates(coordinates);
      ctx->setBoxDimensions({40.0, 40.0, 40.0});
      ctx->setCtonnb(9.0f);
      ctx->setCtofnb(10.0f);
      ctx->setCutoff(11.0f);
      ctx->setBoxDimensions(box);
      break;
    default:
      // The same through the manager.
      fm->setBoxDimensions(box);
      ctx->setCoordinates(coordinates);
      fm->setCutoff(11.0f);
      fm->setCtofnb(10.0f);
      fm->setCtonnb(9.0f);
      break;
    }

    // Before the first force calculation the coordinates are the ones that
    // were set.
    CHECK(apo_test::CopyToHost<Double4>(ctx->getCoordinatesChargesDP())[0].x ==
          25.0);

    ctx->calculatePotentialEnergy();
    energies.push_back(apo_test::CopyScalarToHost(ctx->getPotentialEnergy()));
    sodiumX.push_back(
        apo_test::CopyToHost<Double4>(ctx->getCoordinatesChargesDP())[0].x);

    apo_test::CheckVectorsEqual<int>("automatic FFT grid", ctx->getFFTGrid(),
                                     std::vector<int>{24, 24, 24});
  }

  for (std::size_t i = 0; i < energies.size(); i++) {
    CHECK(sodiumX[i] == 1.0);
    CHECK(energies[i] == Approx(energies[0]).epsilon(0.0).margin(1.0e-8));
  }

  // A force calculation that reports the cutoff leaves nothing behind: once
  // the distances fit, the next one gives the same energy.
  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions(box);
  ctx->setCoordinates(coordinates);
  apo_test::CheckApoCharmmError(
      [&ctx](void) { ctx->calculatePotentialEnergy(); },
      ApoCharmmErrorCode::InvalidArgument,
      "Cutoff must be positive and not exceed half the X box dimension; "
      "cutoff 14.000000, X box dimension 24.000000");
  ctx->setCutoff(11.0f);
  ctx->setCtofnb(10.0f);
  ctx->setCtonnb(9.0f);
  ctx->calculatePotentialEnergy();
  CHECK(apo_test::CopyScalarToHost(ctx->getPotentialEnergy()) ==
        Approx(energies[0]).epsilon(0.0).margin(1.0e-8));
}

TEST_CASE("CharmmContextCanAttachForceManagerBeforeStagingState") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");

  auto ctx = std::make_shared<CharmmContext>();
  auto fm = std::make_shared<ForceManager>();

  ctx->setForceManager(fm);

  CHECK(fm->isInitialized() == false);

  ctx->setPsf(psf);
  CHECK(fm->isInitialized() == false);

  ctx->setPrm(prm);
  CHECK(fm->isInitialized() == false);

  ctx->setBoxDimensions(BOX_DIMENSIONS);

  CHECK(fm->isInitialized() == true);
  CHECK(ctx->getPsf() == psf);
  CHECK(ctx->getPrm() == prm);
  CHECK(fm->getPsf() == psf);
  CHECK(fm->getPrm() == prm);

  apo_test::CheckVectorsClose<double>("CharmmContext box dimensions",
                                      ctx->getBoxDimensions(), BOX_DIMENSIONS,
                                      TOLERANCE);
  apo_test::CheckVectorsClose<double>("ForceManager box dimensions",
                                      fm->getBoxDimensions(), BOX_DIMENSIONS,
                                      TOLERANCE);
}

TEST_CASE("CharmmContextConstructsFromPsfAndParameters") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);

  REQUIRE(ctx->getForceManager() != nullptr);
  CHECK(ctx->getPsf() == psf);
  CHECK(ctx->getPrm() == prm);
  CHECK(ctx->getForceManager()->getPsf() == psf);
  CHECK(ctx->getForceManager()->getPrm() == prm);

  CHECK(ctx->getForceManager()->isInitialized() == false);

  ctx->setBoxDimensions(BOX_DIMENSIONS);

  CHECK(ctx->getForceManager()->isInitialized() == true);

  apo_test::CheckVectorsClose<double>("CharmmContext box dimensions",
                                      ctx->getBoxDimensions(), BOX_DIMENSIONS,
                                      TOLERANCE);

  apo_test::CheckVectorsClose<double>(
      "ForceManager box dimensions", ctx->getForceManager()->getBoxDimensions(),
      BOX_DIMENSIONS, TOLERANCE);

  ctx->setCoordinates(crd);

  CHECK(ctx->getNumAtoms() == psf->getNumAtoms());
  CHECK(ctx->getCoordinatesChargesDP().size() ==
        static_cast<std::size_t>(psf->getNumAtoms()));
  CHECK(ctx->getVelocitiesInverseMasses().size() ==
        static_cast<std::size_t>(psf->getNumAtoms()));
}

TEST_CASE("CharmmContextConstructorsEnableHolonomicConstraints") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "waterbox.psf");
  const std::vector<double> boxDimensions = {50.0, 50.0, 50.0};

  const int numAtoms = psf->getNumAtoms();
  const int numWaters = static_cast<int>(psf->getWaterMolecules().size());
  const int numDegreesOfFreedom = 3 * numAtoms - 3 * numWaters;

  auto psfContext = std::make_shared<CharmmContext>(psf, prm);
  psfContext->setBoxDimensions(boxDimensions);

  auto fm = std::make_shared<ForceManager>(psf, prm);
  fm->setBoxDimensions(boxDimensions);
  auto fmContext = std::make_shared<CharmmContext>(fm);

  auto stagedContext = std::make_shared<CharmmContext>();
  stagedContext->setPsf(psf);
  stagedContext->setPrm(prm);
  stagedContext->setBoxDimensions(boxDimensions);
  stagedContext->setForceManager(std::make_shared<ForceManager>());

  // Every constructor enables the constraints, so each context subtracts the
  // three constraints of every water.
  CHECK(psfContext->usingHolonomicConstraints() == true);
  CHECK(fmContext->usingHolonomicConstraints() == true);
  CHECK(stagedContext->usingHolonomicConstraints() == true);

  CHECK(psfContext->getNumDegreesOfFreedom() == numDegreesOfFreedom);
  CHECK(fmContext->getNumDegreesOfFreedom() == numDegreesOfFreedom);
  CHECK(stagedContext->getNumDegreesOfFreedom() == numDegreesOfFreedom);
}

TEST_CASE("CharmmContextConstraintSettingCanPrecedeThePsf") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "waterbox.psf");
  const std::vector<double> boxDimensions = {50.0, 50.0, 50.0};

  const int numAtoms = psf->getNumAtoms();
  const int numWaters = static_cast<int>(psf->getWaterMolecules().size());

  // Without a PSF the setting is stored, and nothing is counted yet.
  auto early = std::make_shared<CharmmContext>();
  CHECK_NOTHROW(early->useHolonomicConstraints(false));
  CHECK(early->usingHolonomicConstraints() == false);
  CHECK(early->getNumDegreesOfFreedom() == -1);

  early->setPsf(psf);
  early->setPrm(prm);
  early->setBoxDimensions(boxDimensions);

  // The same setting made after the setup.
  auto late = std::make_shared<CharmmContext>(psf, prm);
  late->setBoxDimensions(boxDimensions);
  late->useHolonomicConstraints(false);

  CHECK(early->getNumDegreesOfFreedom() == 3 * numAtoms);
  CHECK(late->getNumDegreesOfFreedom() == 3 * numAtoms);

  early->useHolonomicConstraints(true);
  late->useHolonomicConstraints(true);
  CHECK(early->getNumDegreesOfFreedom() == 3 * numAtoms - 3 * numWaters);
  CHECK(late->getNumDegreesOfFreedom() == 3 * numAtoms - 3 * numWaters);
}

TEST_CASE("CharmmContextForwardsForceManagerConfiguration") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  auto fm = ctx->getForceManager();

  ctx->setKappa(0.45f);
  ctx->setCutoff(9.0f);
  ctx->setCtonnb(7.5f);
  ctx->setCtofnb(8.5f);
  ctx->setFFTGrid(32, 34, 36);
  ctx->setPmeSplineOrder(6);
  ctx->setVdwType(VDW_DBEXP);

  CHECK(ctx->getKappa() == Approx(0.45f));
  CHECK(ctx->getCutoff() == Approx(9.0f));
  CHECK(ctx->getCtonnb() == Approx(7.5f));
  CHECK(ctx->getCtofnb() == Approx(8.5f));
  apo_test::CheckVectorsEqual<int>("context FFT grid", ctx->getFFTGrid(),
                                   std::vector<int>{32, 34, 36});
  CHECK(ctx->getPmeSplineOrder() == 6);
  CHECK(ctx->getVdwType() == VDW_DBEXP);

  CHECK(fm->getKappa() == Approx(0.45f));
  CHECK(fm->getCutoff() == Approx(9.0f));
  CHECK(fm->getCtonnb() == Approx(7.5f));
  CHECK(fm->getCtofnb() == Approx(8.5f));
  apo_test::CheckVectorsEqual<int>("context FFT grid", fm->getFFTGrid(),
                                   std::vector<int>{32, 34, 36});
  CHECK(fm->getPmeSplineOrder() == 6);
  CHECK(fm->getVdwType() == VDW_DBEXP);
}

TEST_CASE("CharmmContextCarriesNonbondedSettingsToANewManager") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");

  SECTION("SettingsEndTheSameBeforeAndAfterTheManager") {
    // The settings first, then the manager.
    auto before = std::make_shared<CharmmContext>(psf, prm);
    before->setKappa(0.45f);
    before->setCutoff(9.0f);
    before->setCtonnb(7.5f);
    before->setCtofnb(8.5f);
    before->setFFTGrid(32, 34, 36);
    before->setPmeSplineOrder(6);
    before->setVdwType(VDW_DBEXP);
    auto first = std::make_shared<ForceManager>();
    before->setForceManager(first);

    // The manager first, then the settings.
    auto after = std::make_shared<CharmmContext>(psf, prm);
    auto second = std::make_shared<ForceManager>();
    after->setForceManager(second);
    after->setKappa(0.45f);
    after->setCutoff(9.0f);
    after->setCtonnb(7.5f);
    after->setCtofnb(8.5f);
    after->setFFTGrid(32, 34, 36);
    after->setPmeSplineOrder(6);
    after->setVdwType(VDW_DBEXP);

    for (const std::shared_ptr<ForceManager> &fm : {first, second}) {
      CHECK(fm->getKappa() == Approx(0.45f));
      CHECK(fm->getCutoff() == Approx(9.0f));
      CHECK(fm->getCtonnb() == Approx(7.5f));
      CHECK(fm->getCtofnb() == Approx(8.5f));
      apo_test::CheckVectorsEqual<int>("carried FFT grid", fm->getFFTGrid(),
                                       std::vector<int>{32, 34, 36});
      CHECK(fm->getPmeSplineOrder() == 6);
      CHECK(fm->getVdwType() == VDW_DBEXP);
    }
    CHECK(before->getForceManager() == first);
    CHECK(after->getForceManager() == second);
  }

  SECTION("OnlyASettingThatWasSetIsCarried") {
    auto ctx = std::make_shared<CharmmContext>(psf, prm);
    ctx->setCutoff(9.0f);

    auto fm = std::make_shared<ForceManager>();
    fm->setKappa(0.41f);
    fm->setCutoff(11.0f);
    fm->setPmeSplineOrder(8);
    fm->setFFTGrid(40, 40, 40);
    ctx->setForceManager(fm);

    // The cutoff that was set on the context replaces the one the manager
    // was given itself. The settings that the context never set stay as the
    // manager has them.
    CHECK(fm->getCutoff() == Approx(9.0f));
    CHECK(fm->getKappa() == Approx(0.41f));
    CHECK(fm->getPmeSplineOrder() == 8);
    apo_test::CheckVectorsEqual<int>("manager FFT grid", fm->getFFTGrid(),
                                     std::vector<int>{40, 40, 40});
    CHECK(fm->getCtonnb() == Approx(10.0f));
    CHECK(fm->getCtofnb() == Approx(12.0f));
    CHECK(fm->getVdwType() == VDW_VFSW);
  }

  SECTION("AValueSetOnTheManagerIsCarriedOn") {
    // The default cutoff, set explicitly and on the manager, counts as set.
    auto ctx = std::make_shared<CharmmContext>(psf, prm);
    ctx->getForceManager()->setCutoff(14.0f);

    auto second = std::make_shared<ForceManager>();
    second->setCutoff(11.0f);
    ctx->setForceManager(second);
    CHECK(second->getCutoff() == Approx(14.0f));

    // The carried value is set on the new manager, which hands it on.
    auto third = std::make_shared<ForceManager>();
    third->setCutoff(12.5f);
    ctx->setForceManager(third);
    CHECK(third->getCutoff() == Approx(14.0f));
  }

  SECTION("ACopiedManagerKeepsWhatWasSet") {
    ForceManager original;
    original.setKappa(0.4f);
    auto copy = std::make_shared<ForceManager>(original);

    CharmmContext context;
    context.setForceManager(copy);
    auto next = std::make_shared<ForceManager>();
    context.setForceManager(next);
    CHECK(next->getKappa() == Approx(0.4f));
  }
}

TEST_CASE("CharmmContextPrintsCharmmStyleEnergyTable") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);
  ctx->setCoordinates(crd);

  std::string observedOutput;
  {
    CoutCapture capture;
    ctx->calculatePotentialEnergy(false, true);
    observedOutput = capture.str();
  }

  const std::shared_ptr<ForceManager> fm = ctx->getForceManager();
  REQUIRE(fm != nullptr);

  const std::map<std::string, double> energyComponents =
      fm->getEnergyComponents();

  CHECK(energyComponents.size() == 16);

  CudaContainer<double> &potentialEnergy = fm->getPotentialEnergy();
  potentialEnergy.transferFromDevice();

  REQUIRE(potentialEnergy.size() == 1);
  const double totalEnergy = potentialEnergy[0];

  const double componentTotal =
      energyComponents.at("bond") + energyComponents.at("angle") +
      energyComponents.at("ureyb") + energyComponents.at("dihe") +
      energyComponents.at("imdihe") + energyComponents.at("cmap") +
      energyComponents.at("ewks") + energyComponents.at("ewse") +
      energyComponents.at("ewex") + energyComponents.at("elec") +
      energyComponents.at("vdw") + energyComponents.at("harm") +
      energyComponents.at("resd") + energyComponents.at("hmcm") +
      energyComponents.at("geo") + energyComponents.at("user");

  CHECK(totalEnergy == Approx(componentTotal).margin(1.0e-8));

  const std::shared_ptr<Force<double>> forces = fm->getForces();
  REQUIRE(forces != nullptr);

  const std::size_t numAtoms = static_cast<std::size_t>(ctx->getNumAtoms());

  std::vector<double> forceX(numAtoms);
  std::vector<double> forceY(numAtoms);
  std::vector<double> forceZ(numAtoms);

  forces->getXYZ(forceX.data(), forceY.data(), forceZ.data());

  double squaredGradientNorm = 0.0;
  for (std::size_t i = 0; i < numAtoms; i++) {
    squaredGradientNorm +=
        forceX[i] * forceX[i] + forceY[i] * forceY[i] + forceZ[i] * forceZ[i];
  }

  const double gradientRms =
      std::sqrt(squaredGradientNorm / static_cast<double>(3 * numAtoms));

  const auto component =
      [&energyComponents](const std::string &name) -> double {
    return energyComponents.at(name);
  };

  std::ostringstream expectedOutput;

  // The ions have no bonded or CMAP terms, so, as in CHARMM, the table has no
  // INTERN or CROSS line.
  expectedOutput << "ENER ENR:  Eval#     ENERgy      Delta-E         GRMS\n"
                 << "ENER EXTERN:        VDWaals         ELEC       HBONds"
                    "          ASP         USER\n"
                 << "ENER EWALD:          EWKSum       EWSElf       EWEXcl"
                    "       EWQCor       EWUTil\n"
                 << " ----------       ---------    ---------    ---------"
                    "    ---------    ---------\n";

  expectedOutput << std::fixed << std::setprecision(5) << std::right;

  expectedOutput << "ENER>" << std::setw(9) << 0 << std::setw(13) << totalEnergy
                 << std::setw(13) << 0.0 << std::setw(13) << gradientRms
                 << '\n';

  expectedOutput << std::left << std::setw(14) << "ENER EXTERN>" << std::right
                 << std::setw(13) << component("vdw") << std::setw(13)
                 << component("elec") << std::setw(13) << 0.0 << std::setw(13)
                 << 0.0 << std::setw(13) << component("user") << '\n';

  expectedOutput << std::left << std::setw(14) << "ENER EWALD>" << std::right
                 << std::setw(13) << component("ewks") << std::setw(13)
                 << component("ewse") << std::setw(13) << component("ewex")
                 << std::setw(13) << 0.0 << std::setw(13) << 0.0 << '\n';

  expectedOutput << " ----------       ---------    ---------    ---------"
                    "    ---------    ---------\n";

  CHECK(observedOutput == expectedOutput.str());
}

TEST_CASE("CharmmContextEnergyTableTracksPrintedEvaluations") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);
  ctx->setCoordinates(crd);

  std::string silentOutput;
  {
    CoutCapture capture;
    ctx->calculatePotentialEnergy(false, false);
    silentOutput = capture.str();
  }

  CHECK(silentOutput.empty());

  std::string firstOutput;
  {
    CoutCapture capture;
    ctx->calculatePotentialEnergy(false, true);
    firstOutput = capture.str();
  }

  CudaContainer<double> &potentialEnergy =
      ctx->getForceManager()->getPotentialEnergy();
  potentialEnergy.transferFromDevice();

  REQUIRE(potentialEnergy.size() == 1);
  const double firstEnergy = potentialEnergy[0];

  std::vector<Double3> coordinates = crd->getCoordinatesDP();
  REQUIRE(coordinates.empty() == false);

  coordinates[0].x += 0.25;
  ctx->setCoordinates(coordinates);

  std::string secondOutput;
  {
    CoutCapture capture;
    ctx->calculatePotentialEnergy(false, true);
    secondOutput = capture.str();
  }

  potentialEnergy.transferFromDevice();
  const double secondEnergy = potentialEnergy[0];
  const double expectedDeltaEnergy = secondEnergy - firstEnergy;

  CHECK(std::abs(expectedDeltaEnergy) > 1.0e-6);

  std::istringstream firstTable(firstOutput);
  std::string firstRecordLine;

  // The record follows the header, whose lines depend on the nonzero terms.
  do {
    REQUIRE(static_cast<bool>(std::getline(firstTable, firstRecordLine)));
  } while (firstRecordLine.compare(0, 5, "ENER>") != 0);

  std::string firstTag;
  std::uint64_t firstEvaluation = 0;
  double printedFirstEnergy = 0.0;
  double firstDeltaEnergy = 0.0;
  double firstGradientRms = 0.0;

  std::istringstream firstRecord(firstRecordLine);
  REQUIRE(static_cast<bool>(firstRecord >> firstTag >> firstEvaluation >>
                            printedFirstEnergy >> firstDeltaEnergy >>
                            firstGradientRms));

  CHECK(firstTag == "ENER>");
  CHECK(firstEvaluation == 0);
  CHECK(printedFirstEnergy == Approx(firstEnergy).margin(1.0e-5));
  CHECK(firstDeltaEnergy == Approx(0.0).margin(1.0e-5));
  CHECK(std::isfinite(firstGradientRms));
  CHECK(firstGradientRms >= 0.0);

  std::istringstream secondTable(secondOutput);
  std::string secondRecordLine;

  // The record follows the header, whose lines depend on the nonzero terms.
  do {
    REQUIRE(static_cast<bool>(std::getline(secondTable, secondRecordLine)));
  } while (secondRecordLine.compare(0, 5, "ENER>") != 0);

  std::string secondTag;
  std::uint64_t secondEvaluation = 0;
  double printedSecondEnergy = 0.0;
  double secondDeltaEnergy = 0.0;
  double secondGradientRms = 0.0;

  std::istringstream secondRecord(secondRecordLine);
  REQUIRE(static_cast<bool>(secondRecord >> secondTag >> secondEvaluation >>
                            printedSecondEnergy >> secondDeltaEnergy >>
                            secondGradientRms));

  CHECK(secondTag == "ENER>");
  CHECK(secondEvaluation == 1);
  CHECK(printedSecondEnergy == Approx(secondEnergy).margin(1.0e-5));
  CHECK(secondDeltaEnergy == Approx(expectedDeltaEnergy).margin(1.0e-5));
  CHECK(std::isfinite(secondGradientRms));
  CHECK(secondGradientRms >= 0.0);
}

TEST_CASE("CharmmContextParameterReplacementRebuildsAffectedForceBackends") {
  auto originalParameters = std::make_shared<CharmmParameters>(
      apo_test::GetTopparDir() / "toppar_water_ions.str");
  auto replacementParameters =
      std::make_shared<CharmmParameters>(*originalParameters);

  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto forceManager = std::make_shared<ForceManager>(psf, originalParameters);
  forceManager->setBoxDimensions(BOX_DIMENSIONS);

  auto context = std::make_shared<CharmmContext>(forceManager);
  context->setCoordinates(crd);

  struct ForceEvaluation {
    std::vector<double> forces;
    std::map<std::string, double> energyComponents;
  };

  const auto captureForceEvaluation =
      [](const std::shared_ptr<CharmmContext> &testContext) -> ForceEvaluation {
    testContext->calculatePotentialEnergy(false, false);

    const std::shared_ptr<Force<double>> force = testContext->getForces();
    REQUIRE(force != nullptr);

    const std::shared_ptr<ForceManager> testForceManager =
        testContext->getForceManager();
    REQUIRE(testForceManager != nullptr);

    const std::size_t numAtoms =
        static_cast<std::size_t>(testContext->getNumAtoms());

    ForceEvaluation evaluation;
    evaluation.forces.resize(3 * numAtoms);

    force->getXYZ(evaluation.forces.data(), evaluation.forces.data() + numAtoms,
                  evaluation.forces.data() + 2 * numAtoms);

    evaluation.energyComponents = testForceManager->getEnergyComponents();

    return evaluation;
  };

  const ForceEvaluation expected = captureForceEvaluation(context);

  const std::shared_ptr<cudaStream_t> bondedStream =
      forceManager->getBondedStream();
  const std::shared_ptr<cudaStream_t> reciprocalStream =
      forceManager->getReciprocalStream();
  const std::shared_ptr<cudaStream_t> directStream =
      forceManager->getDirectStream();

  const std::shared_ptr<Force<long long int>> bondedForceValues =
      forceManager->getBondedForcevalues();
  const std::shared_ptr<Force<long long int>> reciprocalForceValues =
      forceManager->getReciprocalForcevalues();
  const std::shared_ptr<Force<long long int>> directForceValues =
      forceManager->getDirectForcevalues();

  context->setPrm(replacementParameters);

  // Parameter replacement defers backend reconstruction but does not make the
  // configured manager unavailable.
  CHECK(forceManager->isInitialized());
  CHECK(context->getPrm() == replacementParameters);
  CHECK(forceManager->getPrm() == replacementParameters);

  const ForceEvaluation observed = captureForceEvaluation(context);

  apo_test::CheckVectorsClose<double>("reconfigured force values",
                                      observed.forces, expected.forces, 1.0e-6);

  REQUIRE(observed.energyComponents.size() == expected.energyComponents.size());

  for (const auto &entry : expected.energyComponents) {
    INFO("Energy component: " << entry.first);

    REQUIRE(observed.energyComponents.count(entry.first) == 1);

    CHECK(observed.energyComponents.at(entry.first) ==
          Approx(entry.second).margin(1.0e-6));
  }

  // Backend objects were reconstructed, but manager-owned component resources
  // must retain their identities.
  CHECK(forceManager->getBondedStream() == bondedStream);
  CHECK(forceManager->getReciprocalStream() == reciprocalStream);
  CHECK(forceManager->getDirectStream() == directStream);

  CHECK(forceManager->getBondedForcevalues() == bondedForceValues);
  CHECK(forceManager->getReciprocalForcevalues() == reciprocalForceValues);
  CHECK(forceManager->getDirectForcevalues() == directForceValues);
}

TEST_CASE("CharmmContextFixesAtoms") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "waterbox.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "waterbox.crd");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions({50.0, 50.0, 50.0});
  ctx->setCoordinates(crd);

  const int numAtoms = ctx->getNumAtoms();
  const int numWaters = static_cast<int>(psf->getWaterMolecules().size());

  // The context removes no global motion; the integrators do.
  CHECK(ctx->getNumFixedAtoms() == 0);
  CHECK(ctx->getFixedAtoms().getNumSelected() == 0);
  CHECK(ctx->getNumDegreesOfFreedom() == 3 * numAtoms - 3 * numWaters);

  AtomSelection firstWater(numAtoms);
  for (int i = 0; i < 3; i++)
    firstWater.set(i);

  const std::uint64_t revision = ctx->getFixedAtomsRevision();
  ctx->setFixedAtoms(firstWater);

  const std::vector<int> expectedFixedAtoms = {0, 1, 2};
  CHECK(ctx->getNumFixedAtoms() == 3);
  CHECK(ctx->getFixedAtoms().getAtomIndices() == expectedFixedAtoms);
  CHECK(ctx->getFixedAtomsRevision() > revision);

  // The fixed water's degrees of freedom and constraints no longer count.
  CHECK(ctx->getNumDegreesOfFreedom() ==
        3 * (numAtoms - 3) - 3 * (numWaters - 1));

  ctx->calculateForces(false, true, false);
  std::vector<double> forceX(static_cast<std::size_t>(numAtoms));
  std::vector<double> forceY(static_cast<std::size_t>(numAtoms));
  std::vector<double> forceZ(static_cast<std::size_t>(numAtoms));
  ctx->getForces()->getXYZ(forceX.data(), forceY.data(), forceZ.data());
  for (std::size_t i = 0; i < 3; i++) {
    CHECK(forceX[i] == 0.0);
    CHECK(forceY[i] == 0.0);
    CHECK(forceZ[i] == 0.0);
  }
  CHECK((forceX[3] != 0.0 || forceY[3] != 0.0 || forceZ[3] != 0.0));

  // The energy table takes GRMS over the three components of every free atom.
  std::string table;
  {
    CoutCapture capture;
    ctx->calculatePotentialEnergy(false, true);
    table = capture.str();
  }

  ctx->getForces()->getXYZ(forceX.data(), forceY.data(), forceZ.data());
  double squaredGradientNorm = 0.0;
  for (std::size_t i = 0; i < forceX.size(); i++) {
    squaredGradientNorm +=
        forceX[i] * forceX[i] + forceY[i] * forceY[i] + forceZ[i] * forceZ[i];
  }
  const double gradientRms =
      std::sqrt(squaredGradientNorm / static_cast<double>(3 * (numAtoms - 3)));

  std::istringstream tableStream(table);
  std::string recordLine;
  do {
    REQUIRE(static_cast<bool>(std::getline(tableStream, recordLine)));
  } while (recordLine.compare(0, 5, "ENER>") != 0);

  std::string tag;
  std::uint64_t evaluation = 0;
  double printedEnergy = 0.0;
  double deltaEnergy = 0.0;
  double printedGradientRms = 0.0;
  std::istringstream record(recordLine);
  REQUIRE(static_cast<bool>(record >> tag >> evaluation >> printedEnergy >>
                            deltaEnergy >> printedGradientRms));
  CHECK(printedGradientRms == Approx(gradientRms).epsilon(0.0).margin(1.0e-5));

  ctx->setRandomSeed(314159);
  ctx->assignVelocitiesAtTemperature(300.0);
  const std::vector<Double4> velocities =
      apo_test::CopyToHost<Double4>(ctx->getVelocitiesInverseMasses());
  for (std::size_t i = 0; i < 3; i++) {
    CHECK(velocities[i].x == 0.0);
    CHECK(velocities[i].y == 0.0);
    CHECK(velocities[i].z == 0.0);
  }
  CHECK((velocities[3].x != 0.0 || velocities[3].y != 0.0 ||
         velocities[3].z != 0.0));

  apo_test::CheckApoCharmmError(
      [&]() { ctx->setFixedAtoms(AtomSelection(numAtoms + 1)); },
      ApoCharmmErrorCode::InvalidArgument,
      "Fixed-atom selection size mismatch; expected " +
          std::to_string(numAtoms) + " atoms, observed " +
          std::to_string(numAtoms + 1));

  // An empty selection frees every atom.
  ctx->setFixedAtoms(AtomSelection(numAtoms));
  CHECK(ctx->getNumFixedAtoms() == 0);
  CHECK(ctx->getNumDegreesOfFreedom() == 3 * numAtoms - 3 * numWaters);
}

TEST_CASE("CharmmContextStartsFromThePsfFixedAtoms") {
  const std::filesystem::path psfPath = "tmp_charmm_context_fixed_atoms.psf";

  // Give the sodium the IMOVE value of a fixed atom.
  std::string psfText =
      apo_test::ReadTextFile(apo_test::GetDataDir() / "nacl_pair.psf");
  const std::string freeSodium = "22.9898           0";
  const std::size_t position = psfText.find(freeSodium);
  REQUIRE(position != std::string::npos);
  psfText.replace(position, freeSodium.size(), "22.9898           1");
  apo_test::WriteTextFile(psfPath, psfText);

  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf = std::make_shared<CharmmPSF>(psfPath);
  apo_test::RemoveIfExists(psfPath);

  auto ctx = std::make_shared<CharmmContext>(psf, prm);

  CHECK(ctx->getNumFixedAtoms() == 1);
  CHECK(ctx->getFixedAtoms().contains(0) == true);
  CHECK(ctx->getFixedAtoms().contains(1) == false);
  CHECK(ctx->getNumDegreesOfFreedom() == 3);

  // A context built from a ForceManager starts from the same fixed atoms and
  // degree-of-freedom count.
  auto fm = std::make_shared<ForceManager>(psf, prm);
  fm->setBoxDimensions(BOX_DIMENSIONS);
  auto fmContext = std::make_shared<CharmmContext>(fm);

  CHECK(fmContext->getNumFixedAtoms() == 1);
  CHECK(fmContext->getFixedAtoms().contains(0) == true);
  CHECK(fmContext->getFixedAtoms().contains(1) == false);
  CHECK(fmContext->getNumDegreesOfFreedom() == 3);
}

TEST_CASE("CharmmContextWritesExtendedCoordinateCards") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);

  const std::filesystem::path path = "tmp_charmm_context_coordinates.crd";
  apo_test::RemoveIfExists(path);

  apo_test::CheckApoCharmmError(
      [&]() { ctx->writeCoordinates(path); },
      ApoCharmmErrorCode::NotInitialized,
      "Coordinates must be set before they are written");
  apo_test::CheckApoCharmmError([&]() { ctx->writeCoordinates(""); },
                                ApoCharmmErrorCode::InvalidArgument,
                                "Coordinate file path must not be empty");

  ctx->setCoordinates(crd);
  ctx->writeCoordinates(path);

  CHECK(apo_test::ReadTextFile(path) ==
        "* GENERATED BY APOCHARMM\n"
        "*\n"
        "         2  EXT\n"
        "         1         1  SOD       SOD             0.0000000000"
        "        0.0000000000        0.0000000000  NACL      1       "
        "        0.0000000000\n"
        "         2         2  CLA       CLA             2.8200000000"
        "        2.8200000000        2.8200000000  NACL      2       "
        "        0.0000000000\n");

  // CharmmCrd reads the file back.
  CharmmCrd written(path);
  REQUIRE(written.getNumAtoms() == 2);
  CHECK(written.getCoordinatesDP()[1].x == 2.82);
  CHECK(written.getCoordinatesDP()[1].y == 2.82);
  CHECK(written.getCoordinatesDP()[1].z == 2.82);

  apo_test::RemoveIfExists(path);
}

TEST_CASE("CharmmContextVelocityAssignmentsContinueTheRandomSequence") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setRandomSeed(314159);

  ctx->assignVelocitiesAtTemperature(300.0);
  const std::vector<Double4> first =
      apo_test::CopyToHost<Double4>(ctx->getVelocitiesInverseMasses());

  // A second assignment continues the sequence instead of repeating it.
  ctx->assignVelocitiesAtTemperature(300.0);
  const std::vector<Double4> second =
      apo_test::CopyToHost<Double4>(ctx->getVelocitiesInverseMasses());
  CHECK(second[0].x != first[0].x);

  // Setting the seed again restarts the sequence.
  ctx->setRandomSeed(314159);
  ctx->assignVelocitiesAtTemperature(300.0);
  apo_test::CheckVectorsClose<Double4>(
      "velocities after the seed is set again",
      apo_test::CopyToHost<Double4>(ctx->getVelocitiesInverseMasses()), first,
      TOLERANCE);
}

TEST_CASE("CharmmContextCountsCoordinateAndVelocityChanges") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);

  std::uint64_t revision = ctx->getCoordinatesVelocitiesRevision();
  ctx->setCoordinates(crd);
  CHECK(ctx->getCoordinatesVelocitiesRevision() > revision);

  revision = ctx->getCoordinatesVelocitiesRevision();
  ctx->setVelocities(std::vector<double>(6, 0.0));
  CHECK(ctx->getCoordinatesVelocitiesRevision() > revision);

  revision = ctx->getCoordinatesVelocitiesRevision();
  ctx->assignVelocitiesAtTemperature(300.0);
  CHECK(ctx->getCoordinatesVelocitiesRevision() > revision);

  revision = ctx->getCoordinatesVelocitiesRevision();
  ctx->markCoordinatesVelocitiesChanged();
  CHECK(ctx->getCoordinatesVelocitiesRevision() > revision);

  // Force evaluations and image centering are not changes.
  revision = ctx->getCoordinatesVelocitiesRevision();
  ctx->calculateForces(false, true, false);
  ctx->imageCentering();
  CHECK(ctx->getCoordinatesVelocitiesRevision() == revision);
}

TEST_CASE("CharmmContextImagesGroupsIntoTheBox") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);

  // Each ion is its own group. The sodium lies beyond half of the X box
  // length, so it moves by one box length; the chloride stays.
  ctx->setCoordinates(std::vector<double>{24.0, 0.0, 0.0, 2.82, 2.82, 2.82});
  ctx->imageCentering();

  const std::vector<Double4> coordinatesDP =
      apo_test::CopyToHost<Double4>(ctx->getCoordinatesChargesDP());
  const std::vector<Float4> coordinatesSP =
      apo_test::CopyToHost<Float4>(ctx->getCoordinatesChargesSP());

  CHECK(coordinatesDP[0].x == -16.0);
  CHECK(coordinatesDP[1].x == 2.82);
  CHECK(coordinatesSP[0].x == -16.0f);
  CHECK(coordinatesSP[1].x == 2.82f);
}

TEST_CASE("CharmmContextCentersGroupsByTheirBoundingBox") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "waterbox.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "waterbox.crd");

  // Each water is one group: an oxygen followed by its two hydrogens. In a
  // 50 A box no water of the coordinate file has the center of its bounding
  // box beyond a face, so only the four waters placed below can move. The box
  // length and the placed coordinates are exact in binary, so the expected
  // coordinates are exact as well.
  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions({50.0, 50.0, 50.0});

  std::vector<Double3> coordinates = crd->getCoordinatesDP();
  const std::size_t numAtoms = coordinates.size();
  REQUIRE(numAtoms > 12);

  // The mean x of the first water, 25.083, lies beyond the face at 25, but
  // the center of its bounding box, 24.875, does not. The water stays.
  coordinates[0] = MakeDouble3(24.0, 1.0, 2.0);
  coordinates[1] = MakeDouble3(25.5, 1.0, 2.0);
  coordinates[2] = MakeDouble3(25.75, 1.0, 2.0);

  // The second water is 3.4 box lengths away along x and y and 2.4 along z.
  // One centering brings it back by three, three, and two box lengths.
  coordinates[3] = MakeDouble3(170.0, -170.25, 120.0);
  coordinates[4] = MakeDouble3(170.5, -170.0, 120.25);
  coordinates[5] = MakeDouble3(170.75, -169.5, 120.5);

  // The center of the third water lies exactly on the face at x = 25, where
  // the image is not closer, so the water stays along x while it moves along
  // y.
  coordinates[6] = MakeDouble3(24.5, 30.0, 0.5);
  coordinates[7] = MakeDouble3(25.5, 30.5, 0.5);
  coordinates[8] = MakeDouble3(25.25, 30.25, 0.5);

  // The center of the fourth water lies exactly on the face at z = -25.
  coordinates[9] = MakeDouble3(3.0, 3.0, -25.5);
  coordinates[10] = MakeDouble3(3.0, 3.0, -24.5);
  coordinates[11] = MakeDouble3(3.0, 3.0, -25.0);

  std::vector<Double3> expected = coordinates;
  expected[3] = MakeDouble3(20.0, -20.25, 20.0);
  expected[4] = MakeDouble3(20.5, -20.0, 20.25);
  expected[5] = MakeDouble3(20.75, -19.5, 20.5);
  expected[6].y = -20.0;
  expected[7].y = -19.5;
  expected[8].y = -19.75;

  ctx->setCoordinates(coordinates);

  // Centering twice shows that centered groups stay where they are.
  for (int pass = 0; pass < 2; pass++) {
    INFO("centering pass: " << pass);
    ctx->imageCentering();

    const std::vector<Double4> coordinatesDP =
        apo_test::CopyToHost<Double4>(ctx->getCoordinatesChargesDP());
    const std::vector<Float4> coordinatesSP =
        apo_test::CopyToHost<Float4>(ctx->getCoordinatesChargesSP());
    REQUIRE(coordinatesDP.size() == numAtoms);
    REQUIRE(coordinatesSP.size() == numAtoms);

    int numDifferent = 0;
    for (std::size_t i = 0; i < numAtoms; i++) {
      // The single-precision coordinates are the double-precision ones,
      // converted.
      if (coordinatesDP[i].x != expected[i].x ||
          coordinatesDP[i].y != expected[i].y ||
          coordinatesDP[i].z != expected[i].z ||
          coordinatesSP[i].x != static_cast<float>(expected[i].x) ||
          coordinatesSP[i].y != static_cast<float>(expected[i].y) ||
          coordinatesSP[i].z != static_cast<float>(expected[i].z)) {
        numDifferent++;
      }
    }
    CHECK(numDifferent == 0);
  }
}

TEST_CASE("CharmmContextCentersThroughTheScrewAxisUnderP21") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "waterbox.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "waterbox_p21.crd");
  const std::vector<double> boxDimensions = {50.2, 50.2, 50.2};

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setPeriodicBoundaryCondition(PBC::P21);
  ctx->setBoxDimensions(boxDimensions);
  ctx->setCoordinates(crd);

  const std::vector<Double3> stored = crd->getCoordinatesDP();
  const std::size_t numAtoms = stored.size();

  std::vector<double> assignedVelocities(3 * numAtoms);
  for (std::size_t i = 0; i < assignedVelocities.size(); i++)
    assignedVelocities[i] = 0.001 * static_cast<double>(i % 17 + 1);
  ctx->setVelocities(assignedVelocities);

  // The first force calculation centers the stored configuration, which was
  // minimized under P21. Four of its waters have the center of their bounding
  // box beyond a face: residue 3724 beyond an x face, residue 2878 beyond a y
  // face, and residues 907 and 3389 beyond a z face.
  ctx->calculatePotentialEnergy();

  std::vector<Double3> expected = stored;
  for (std::size_t atom = 3 * 3723; atom < 3 * 3724; atom++) {
    // Across an x face, the screw axis also reflects y and z.
    expected[atom] = MakeDouble3(stored[atom].x + boxDimensions[0],
                                 -stored[atom].y, -stored[atom].z);
  }
  for (std::size_t atom = 3 * 2877; atom < 3 * 2878; atom++)
    expected[atom].y = stored[atom].y - boxDimensions[1];
  for (std::size_t atom = 3 * 906; atom < 3 * 907; atom++)
    expected[atom].z = stored[atom].z - boxDimensions[2];
  for (std::size_t atom = 3 * 3388; atom < 3 * 3389; atom++)
    expected[atom].z = stored[atom].z + boxDimensions[2];

  const std::vector<Double4> centered =
      apo_test::CopyToHost<Double4>(ctx->getCoordinatesChargesDP());
  REQUIRE(centered.size() == numAtoms);

  int numDifferent = 0;
  for (std::size_t i = 0; i < numAtoms; i++) {
    if (centered[i].x != expected[i].x || centered[i].y != expected[i].y ||
        centered[i].z != expected[i].z) {
      numDifferent++;
    }
  }
  CHECK(numDifferent == 0);

  // A screw image is the same system, so the energy is still the one CHARMM
  // computed for the stored configuration.
  std::istringstream stream(apo_test::ReadTextFile(apo_test::GetDataDir() /
                                                   "waterbox_p21_charmm.ene"));
  std::map<std::string, double> charmm;
  std::string key;
  double value = 0.0;
  while (stream >> key >> value)
    charmm[key] = value;
  REQUIRE(charmm.count("ENER") == 1);
  CHECK(apo_test::CopyScalarToHost(ctx->getPotentialEnergy()) ==
        Approx(charmm.at("ENER")).epsilon(0.0).margin(0.1));

  // The screw operation also reflects the velocities and the forces. The
  // water of atoms 144 to 146 lies well inside the box. Put at its screw
  // image beyond the x face, it comes back with y and z reflected.
  const std::vector<Double4> velocities =
      apo_test::CopyToHost<Double4>(ctx->getVelocitiesInverseMasses());
  std::vector<double> gradientX(numAtoms);
  std::vector<double> gradientY(numAtoms);
  std::vector<double> gradientZ(numAtoms);
  ctx->getForces()->getXYZ(gradientX.data(), gradientY.data(),
                           gradientZ.data());

  std::vector<Double3> moved(numAtoms);
  for (std::size_t i = 0; i < numAtoms; i++)
    moved[i] = MakeDouble3(centered[i].x, centered[i].y, centered[i].z);
  for (std::size_t atom = 144; atom < 147; atom++) {
    moved[atom] = MakeDouble3(centered[atom].x + boxDimensions[0],
                              -centered[atom].y, -centered[atom].z);
  }
  ctx->setCoordinates(moved);
  ctx->imageCentering();

  const std::vector<Double4> returned =
      apo_test::CopyToHost<Double4>(ctx->getCoordinatesChargesDP());
  const std::vector<Float4> returnedSP =
      apo_test::CopyToHost<Float4>(ctx->getCoordinatesChargesSP());
  const std::vector<Double4> reflectedVelocities =
      apo_test::CopyToHost<Double4>(ctx->getVelocitiesInverseMasses());
  std::vector<double> reflectedGradientX(numAtoms);
  std::vector<double> reflectedGradientY(numAtoms);
  std::vector<double> reflectedGradientZ(numAtoms);
  ctx->getForces()->getXYZ(reflectedGradientX.data(), reflectedGradientY.data(),
                           reflectedGradientZ.data());

  numDifferent = 0;
  for (std::size_t i = 0; i < numAtoms; i++) {
    const bool isReflected = (i >= 144 && i < 147);
    const double sign = isReflected ? -1.0 : 1.0;
    const double expectedX =
        isReflected ? moved[i].x - boxDimensions[0] : centered[i].x;

    if (returned[i].x != expectedX || returned[i].y != centered[i].y ||
        returned[i].z != centered[i].z ||
        reflectedVelocities[i].x != velocities[i].x ||
        reflectedVelocities[i].y != sign * velocities[i].y ||
        reflectedVelocities[i].z != sign * velocities[i].z ||
        reflectedGradientX[i] != gradientX[i] ||
        reflectedGradientY[i] != sign * gradientY[i] ||
        reflectedGradientZ[i] != sign * gradientZ[i]) {
      numDifferent++;
    }
  }
  CHECK(numDifferent == 0);

  for (std::size_t atom = 144; atom < 147; atom++) {
    CHECK(returnedSP[atom].x == static_cast<float>(returned[atom].x));
    CHECK(returnedSP[atom].y == static_cast<float>(returned[atom].y));
    CHECK(returnedSP[atom].z == static_cast<float>(returned[atom].z));
    CHECK(gradientY[atom] != 0.0);
  }
}

TEST_CASE("CharmmContextsOnTwoGpusShareOnePsf") {
  int numDevices = 0;
  cudaCheck(cudaGetDeviceCount(&numDevices));
  if (numDevices < 2) {
    APOCHARMM_WARN("CharmmContextsOnTwoGpusShareOnePsf needs two visible "
                   "GPUs; observed " +
                   std::to_string(numDevices) + ", so it is skipped");
    return;
  }

  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "waterbox.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "waterbox.crd");

  // Each new context takes the GPU with the fewest live contexts, so two
  // live contexts run on two GPUs. The energy calculation images the groups
  // on each context's GPU.
  std::vector<std::shared_ptr<CharmmContext>> contexts;
  std::vector<int> devices;
  std::vector<double> energies;
  for (int i = 0; i < 2; i++) {
    auto ctx = std::make_shared<CharmmContext>(psf, prm);
    ctx->setBoxDimensions({50.0, 50.0, 50.0});
    ctx->setCoordinates(crd);
    ctx->calculatePotentialEnergy(false, false);
    energies.push_back(apo_test::CopyScalarToHost(ctx->getPotentialEnergy()));

    int device = -1;
    cudaCheck(cudaGetDevice(&device));
    devices.push_back(device);
    contexts.push_back(ctx);
  }

  CHECK(devices[1] != devices[0]);
  CHECK(energies[1] == Approx(energies[0]));
}

TEST_CASE("CharmmContextTakesAGpuAndGivesItBack") {
  DeviceRegistry &registry = DeviceRegistry::getInstance();
  const int numDevices = registry.getNumDevices();

  std::vector<int> numContexts(numDevices);
  for (int i = 0; i < numDevices; i++)
    numContexts[i] = registry.getNumContexts(i);

  int device = -1;
  {
    const CharmmContext context;

    // The constructor leaves the context's GPU current and counts the context
    // there.
    cudaCheck(cudaGetDevice(&device));
    CHECK(registry.getNumContexts(device) == numContexts[device] + 1);

    // makeDeviceCurrent() comes back to it from any other GPU.
    cudaCheck(cudaSetDevice((device + 1) % numDevices));
    context.makeDeviceCurrent();
    int currentDevice = -1;
    cudaCheck(cudaGetDevice(&currentDevice));
    CHECK(currentDevice == device);
  }

  // The destructor gives the slot back.
  CHECK(registry.getNumContexts(device) == numContexts[device]);
}

TEST_CASE("CharmmContextReportsItsGpu") {
  DeviceRegistry &registry = DeviceRegistry::getInstance();

  CoutCapture capture;
  const CharmmContext context;

  int device = -1;
  cudaCheck(cudaGetDevice(&device));
  const cudaDeviceProp &properties = registry.getProperties(device);
  char pciBusId[16];
  cudaCheck(cudaDeviceGetPCIBusId(pciBusId, sizeof(pciBusId), device));

  std::ostringstream expected;
  expected << " GPU> CharmmContext uses CUDA device " << device << " of "
           << registry.getNumDevices() << ": " << properties.name << '\n'
           << " GPU> PCI " << pciBusId << ", compute capability "
           << properties.major << '.' << properties.minor << ", "
           << properties.totalGlobalMem / (1024 * 1024)
           << " MiB, contexts on it: " << registry.getNumContexts(device)
           << '\n';
  CHECK(capture.str() == expected.str());
}

TEST_CASE("CharmmContextsOnTwoGpusWaitBySleeping") {
  int numDevices = 0;
  cudaCheck(cudaGetDeviceCount(&numDevices));
  if (numDevices < 2) {
    APOCHARMM_WARN("CharmmContextsOnTwoGpusWaitBySleeping needs two visible "
                   "GPUs; observed " +
                   std::to_string(numDevices) + ", so it is skipped");
    return;
  }

  const CharmmContext first;
  const CharmmContext second;

  // Each new context takes the GPU with the fewest live contexts. Once two
  // GPUs have contexts, both wait for their work by sleeping instead of
  // spinning.
  std::vector<int> devices;
  for (const CharmmContext *ctx : {&first, &second}) {
    ctx->makeDeviceCurrent();

    int device = -1;
    cudaCheck(cudaGetDevice(&device));
    devices.push_back(device);

    unsigned int flags = 0;
    cudaCheck(cudaGetDeviceFlags(&flags));
    CHECK((flags & cudaDeviceScheduleMask) == cudaDeviceScheduleBlockingSync);
  }

  CHECK(devices[1] != devices[0]);
}
