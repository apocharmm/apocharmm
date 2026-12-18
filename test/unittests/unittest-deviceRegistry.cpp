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
#include "DeviceRegistry.h"
#include "apo_test_helpers.h"
#include "catch.hpp"
#include "cuda_utils.h"

#include <type_traits>
#include <vector>

static_assert(!std::is_copy_constructible_v<DeviceRegistry>);
static_assert(!std::is_copy_assignable_v<DeviceRegistry>);

TEST_CASE("DeviceRegistryChoosesTheGpuWithTheFewestContexts") {
  // Three made-up GPUs. The choice uses only the context counts.
  DeviceRegistry registry(std::vector<cudaDeviceProp>(3));

  CHECK(registry.getNumDevices() == 3);
  CHECK(registry.getNumDevicesInUse() == 0);

  SECTION("TiesGoToTheCurrentGpu") {
    CHECK(registry.acquireDevice(2) == 2);
    CHECK(registry.getNumContexts(2) == 1);
    CHECK(registry.getNumDevicesInUse() == 1);
  }

  SECTION("OtherwiseToTheLowestIndex") {
    CHECK(registry.acquireDevice(0) == 0);
    CHECK(registry.acquireDevice(0) == 1);
    CHECK(registry.acquireDevice(0) == 2);
    CHECK(registry.getNumDevicesInUse() == 3);

    // Every GPU has one context again, so the current one wins.
    CHECK(registry.acquireDevice(1) == 1);
    CHECK(registry.getNumContexts(1) == 2);
  }

  SECTION("AReleasedSlotIsChosenAgain") {
    CHECK(registry.acquireDevice(0) == 0);
    CHECK(registry.acquireDevice(0) == 1);

    registry.releaseDevice(0);
    CHECK(registry.getNumContexts(0) == 0);
    CHECK(registry.getNumDevicesInUse() == 1);

    CHECK(registry.acquireDevice(1) == 0);
  }
}

TEST_CASE("DeviceRegistryRejectsInvalidGpus") {
  apo_test::CheckApoCharmmError(
      [](void) { (void)DeviceRegistry(std::vector<cudaDeviceProp>()); },
      ApoCharmmErrorCode::InvalidArgument,
      "DeviceRegistry needs at least one GPU; observed 0");

  DeviceRegistry registry(std::vector<cudaDeviceProp>(3));

  apo_test::CheckApoCharmmError(
      [&registry](void) { registry.getProperties(3); },
      ApoCharmmErrorCode::InvalidArgument,
      "GPU index must be in [0, 3); observed 3");
  apo_test::CheckApoCharmmError(
      [&registry](void) { registry.getNumContexts(-1); },
      ApoCharmmErrorCode::InvalidArgument,
      "GPU index must be in [0, 3); observed -1");

  // A current GPU outside the table counts as GPU 0, and giving back a slot
  // of an unknown GPU does nothing.
  CHECK(registry.acquireDevice(7) == 0);
  registry.releaseDevice(7);
  CHECK(registry.getNumContexts(0) == 1);
}

TEST_CASE("DeviceRegistryInstanceListsTheVisibleGpus") {
  int numDevices = 0;
  cudaCheck(cudaGetDeviceCount(&numDevices));

  CHECK(DeviceRegistry::getInstance().getNumDevices() == numDevices);
}
