// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "DeviceRegistry.h"

#include "ApoCharmmError.h"
#include "cuda_utils.h"

#include <string>

DeviceRegistry::DeviceRegistry(const std::vector<cudaDeviceProp> &properties)
    : m_Properties(properties), m_NumContexts(properties.size(), 0), m_Mutex() {
  APOCHARMM_REQUIRE(!m_Properties.empty(), ApoCharmmErrorCode::InvalidArgument,
                    "DeviceRegistry needs at least one GPU; observed 0");
}

DeviceRegistry &DeviceRegistry::getInstance(void) {
  // C++ initializes the function-local static once, even if several threads
  // make the first call at the same time. The registry is never destroyed, so a
  // context destroyed during static destruction still finds it.
  static DeviceRegistry *const instance = new DeviceRegistry([](void) {
    int numDevices = 0;
    cudaCheck(cudaGetDeviceCount(&numDevices));

    std::vector<cudaDeviceProp> table(numDevices);
    for (int device = 0; device < numDevices; device++)
      cudaCheck(cudaGetDeviceProperties(&table[device], device));

    return table;
  }());

  return *instance;
}

int DeviceRegistry::getNumDevices(void) const {
  return static_cast<int>(m_Properties.size());
}

const cudaDeviceProp &DeviceRegistry::getProperties(const int device) const {
  APOCHARMM_REQUIRE(device >= 0 && device < this->getNumDevices(),
                    ApoCharmmErrorCode::InvalidArgument,
                    "GPU index must be in [0, " +
                        std::to_string(this->getNumDevices()) + "); observed " +
                        std::to_string(device));

  return m_Properties[device];
}

int DeviceRegistry::getNumContexts(const int device) const {
  APOCHARMM_REQUIRE(device >= 0 && device < this->getNumDevices(),
                    ApoCharmmErrorCode::InvalidArgument,
                    "GPU index must be in [0, " +
                        std::to_string(this->getNumDevices()) + "); observed " +
                        std::to_string(device));

  const std::lock_guard<std::mutex> lock(m_Mutex);
  return m_NumContexts[device];
}

int DeviceRegistry::getNumDevicesInUse(void) const {
  const std::lock_guard<std::mutex> lock(m_Mutex);

  int numDevicesInUse = 0;
  for (const int numContexts : m_NumContexts) {
    if (numContexts > 0)
      numDevicesInUse++;
  }

  return numDevicesInUse;
}

int DeviceRegistry::acquireDevice(const int currentDevice) {
  const int numDevices = this->getNumDevices();

  const std::lock_guard<std::mutex> lock(m_Mutex);

  // Starting from the current GPU lets it win a tie. A GPU with fewer contexts
  // replaces it, and among several such GPUs the lowest index wins.
  int device =
      (currentDevice >= 0 && currentDevice < numDevices) ? currentDevice : 0;
  for (int i = 0; i < numDevices; i++) {
    if (m_NumContexts[i] < m_NumContexts[device])
      device = i;
  }

  m_NumContexts[device]++;

  return device;
}

void DeviceRegistry::releaseDevice(const int device) noexcept {
  if (device < 0 || device >= this->getNumDevices())
    return;

  const std::lock_guard<std::mutex> lock(m_Mutex);
  if (m_NumContexts[device] > 0)
    m_NumContexts[device]--;

  return;
}
