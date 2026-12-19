// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#pragma once

#include <cuda_runtime.h>
#include <mutex>
#include <vector>

/**
 * @brief Records the visible GPUs and how many live contexts run on each.
 *
 * The registry holds the properties of every visible GPU and one count of live
 * contexts per GPU. A new @ref CharmmContext takes the GPU with the fewest live
 * contexts through acquireDevice() and gives its slot back through
 * releaseDevice() when it is destroyed. Among the GPUs with the fewest
 * contexts, the calling thread's current GPU is preferred, then the lowest
 * index, so a single context lands on the GPU that CUDA work would use without
 * the registry.
 *
 * The properties are fixed at construction and are read without a lock. A mutex
 * guards the counts, so contexts may be created and destroyed on several
 * threads.
 *
 * getInstance() returns the registry of the visible GPUs, which reads their
 * properties at its first call and is never destroyed. Other instances, built
 * from given properties, let tests check the choice without the GPUs
 * themselves.
 *
 * @see device_registry
 */
class DeviceRegistry {
public:
  /**
   * @brief Constructs a registry over GPUs with the given properties.
   *
   * GPU `i` has the properties `properties[i]` and no live contexts.
   *
   * @param[in] properties Properties of every GPU, in CUDA device order. The
   * vector is copied.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `properties` is empty.
   */
  explicit DeviceRegistry(const std::vector<cudaDeviceProp> &properties);

  DeviceRegistry(const DeviceRegistry &other) = delete;
  DeviceRegistry &operator=(const DeviceRegistry &other) = delete;

public: // Getters
  /**
   * @brief Returns the registry of the visible GPUs.
   *
   * The first call reads the properties of every visible GPU. C++ initializes
   * the registry once, even if several threads make the first call at the same
   * time. The registry is never destroyed, so a context destroyed during static
   * destruction still finds it.
   *
   * @return The process-wide registry.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the first
   * call cannot count the GPUs or read their properties, for example because no
   * GPU is visible.
   */
  static DeviceRegistry &getInstance(void);

  /** @brief Returns the number of GPUs. */
  int getNumDevices(void) const;

  /**
   * @brief Returns the properties of a GPU.
   *
   * @param[in] device GPU index in `[0, getNumDevices())`.
   * @return The properties given to, or read by, the constructor.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `device` is out of range.
   */
  const cudaDeviceProp &getProperties(const int device) const;

  /**
   * @brief Returns the number of live contexts on a GPU.
   *
   * @param[in] device GPU index in `[0, getNumDevices())`.
   * @return Contexts that took `device` and have not given it back.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `device` is out of range.
   */
  int getNumContexts(const int device) const;

  /** @brief Returns the number of GPUs with at least one live context. */
  int getNumDevicesInUse(void) const;

public: // Functional
  /**
   * @brief Chooses the GPU for a new context and counts the context there.
   *
   * The choice is the GPU with the fewest live contexts. On a tie,
   * `currentDevice` wins if it is among the tied GPUs, else the lowest index
   * does.
   *
   * @param[in] currentDevice The calling thread's current GPU. A value outside
   * `[0, getNumDevices())` lets the lowest index win ties.
   * @return The chosen GPU index.
   */
  int acquireDevice(const int currentDevice);

  /**
   * @brief Gives back the slot of a destroyed context.
   *
   * An index out of range, or a GPU without live contexts, is ignored.
   *
   * @param[in] device GPU index that acquireDevice() returned.
   */
  void releaseDevice(const int device) noexcept;

private:
  /** Properties of every GPU, in CUDA device order. They never change. */
  std::vector<cudaDeviceProp> m_Properties;
  /** Live contexts per GPU, guarded by `m_Mutex`. */
  std::vector<int> m_NumContexts;
  /** Guards `m_NumContexts`. */
  mutable std::mutex m_Mutex;
};
