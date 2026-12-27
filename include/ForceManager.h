// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: Samarjeet Prasad, James E. Gonzales II
//
// ENDLICENSE

#pragma once

#include "ApoCharmmError.h"
#include "CharmmPSF.h"
#include "CharmmParameters.h"
#include "CudaBondedForce.h"
#include "CudaContainer.h"
#include "CudaEnergyVirial.h"
#include "CudaPMEDirectForce.h"
#include "CudaPMEReciprocalForce.h"
#include "Force.h"
#include "PBC.h"
#include "cuda_utils.h"

#include <cstddef>
#include <cuda_runtime.h>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// Forward declaration
class CharmmContext;

/**
 * @brief Dispatches a subscribed force through a non-owning type-erased view.
 *
 * `ForceManager` uses this helper to invoke a force implementation without
 * requiring a common virtual base class. The view stores a raw pointer to the
 * supplied object together with function pointers generated from `ForceType`.
 * It does not own the force.
 *
 * A force accepted by this view must provide:
 *
 * - `static constexpr bool contributesVirial`
 * - `initialize(int, const std::vector<double> &)`
 * - `releaseDevice()`, which frees the GPU state, so that the next use creates
 *   it again on the GPU that is current then
 * - `clear()`
 * - `calcForce(const Float4 *, const bool, const bool)`
 * - `setBoxDimensions(const std::vector<double> &)`
 * - `getForce()` returning `std::shared_ptr<Force<long long int>>`
 * - `getEnergyVirial()` returning `std::shared_ptr<CudaEnergyVirial>`
 *
 * A force may additionally provide `supportsPBC(PBC)` returning a value
 * convertible to `bool`. When the operation is absent, the view treats the
 * forces as compatible with every valid `PBC` value.
 *
 * Optional `clear(const bool calcEnergy, const bool calcVirial)` clears the
 * forces and only requested energy/virial outputs. Without it, the original
 * `clear()` is used.
 *
 * Optional `static constexpr const char *energyTerm` names the CHARMM energy
 * term that reports the force's energy, such as `harm` for CONS HARM. Without
 * it, or with a name that `ForceManager::getEnergyComponents()` does not
 * report, the energy is user energy, reported as `user`.
 *
 * Optional `anchorsSystem()` returning a value convertible to `bool` reports
 * whether the force holds the system in place, as an absolute positional
 * restraint with a nonzero constant does; the integrators then keep the
 * center-of-mass motion. Without it, the view reports `false`.
 *
 * `ForceManager` preserves the pointee lifetime while a force is subscribed by
 * retaining a shared owner in its parallel subscription state.
 *
 * @warning A standalone `ForceView` does not validate or extend the pointee
 * lifetime. Destroying or moving the pointee while the view remains in use
 * leaves the view invalid.
 * @warning This helper and the object it dispatches provide no internal
 * synchronization for concurrent host access.
 */
class ForceView {
public:
  /**
   * @brief Constructs a view over a concrete force object.
   *
   * The constructor captures `ForceType`'s compile-time virial trait and
   * creates dispatch functions for the required force interface. No data is
   * copied from the force and no ownership is acquired.
   *
   * @tparam ForceType Concrete subscribed-force implementation satisfying the
   * interface documented for `ForceView`.
   * @param[in] inputForce Borrowed non-null pointer to the force. The pointee
   * must remain alive and at the same address for every subsequent operation
   * on this view.
   *
   * @pre `inputForce` is non-null.
   * @pre `ForceType` satisfies the required subscribed-force interface.
   */
  template <typename ForceType>
  ForceView(ForceType *inputForce)
      : m_Force(static_cast<void *>(inputForce)),
        m_ContributesVirial(ForceType::contributesVirial),
        m_EnergyTerm(ForceView::queryEnergyTerm<ForceType>(0)),
        supportsPBC_impl{[](void *force, const PBC pbc) -> bool {
          ForceType *ptr = static_cast<ForceType *>(force);
          return ForceView::queryPBCSupport(ptr, pbc, 0);
        }},
        anchorsSystem_impl{[](void *force) -> bool {
          ForceType *ptr = static_cast<ForceType *>(force);
          return ForceView::queryAnchorsSystem(ptr, 0);
        }},
        initialize_impl{[](void *force, const int numAtoms,
                           const std::vector<double> &boxDimensions) -> void {
          ForceType *ptr = static_cast<ForceType *>(force);
          return ptr->initialize(numAtoms, boxDimensions);
        }},
        releaseDevice_impl{[](void *force) -> void {
          ForceType *ptr = static_cast<ForceType *>(force);
          return ptr->releaseDevice();
        }},
        clear_impl{[](void *force, const bool calcEnergy,
                      const bool calcVirial) -> void {
          ForceType *ptr = static_cast<ForceType *>(force);
          return ForceView::clearOutput(ptr, calcEnergy, calcVirial, 0);
        }},
        calcForce_impl{[](void *force, const Float4 *xyzq,
                          const bool calcEnergy,
                          const bool calcVirial) -> void {
          ForceType *ptr = static_cast<ForceType *>(force);
          return ptr->calcForce(xyzq, calcEnergy, calcVirial);
        }},
        setBoxDimensions_impl{
            [](void *force, const std::vector<double> &boxDimensions) -> void {
              ForceType *ptr = static_cast<ForceType *>(force);
              return ptr->setBoxDimensions(boxDimensions);
            }},
        getForce_impl{[](void *force) -> std::shared_ptr<Force<long long int>> {
          ForceType *ptr = static_cast<ForceType *>(force);
          return ptr->getForce();
        }},
        getEnergyVirial_impl{
            [](void *force) -> std::shared_ptr<CudaEnergyVirial> {
              ForceType *ptr = static_cast<ForceType *>(force);
              return ptr->getEnergyVirial();
            }} {}

  /**
   * @brief Reports whether the viewed force supports a periodic-boundary mode.
   *
   * @param[in] pbc Periodic-boundary mode proposed by `ForceManager`.
   *
   * @return The value returned by `ForceType::supportsPBC(pbc)` when that
   * expression is well-formed and convertible to `bool`; otherwise `true`.
   *
   * @pre The borrowed force pointer remains valid.
   * @note `ForceManager` separately validates that `pbc` is a named @ref PBC
   * enumerator.
   */
  bool supportsPBC(const PBC pbc) const {
    return this->supportsPBC_impl(m_Force, pbc);
  }

  /**
   * @brief Reports whether the viewed force holds the system in place.
   *
   * @return The value returned by `ForceType::anchorsSystem()` when that
   * expression is well-formed and convertible to `bool`; otherwise `false`.
   *
   * @pre The borrowed force pointer remains valid.
   */
  bool anchorsSystem(void) const { return this->anchorsSystem_impl(m_Force); }

  /**
   * @brief Initializes the viewed force for an atom count and periodic box.
   *
   * @param[in] numAtoms Number of atoms represented by subsequent coordinate
   * and force arrays.
   * @param[in] boxDimensions Three box lengths in `[x, y, z]` order, in
   * angstroms.
   *
   * @pre The borrowed force pointer remains valid.
   * @note All validation, allocation, host-to-device transfer, and
   * synchronization behavior is defined by `ForceType::initialize()`.
   */
  void initialize(const int numAtoms,
                  const std::vector<double> &boxDimensions) {
    return this->initialize_impl(m_Force, numAtoms, boxDimensions);
  }

  /**
   * @brief Frees the viewed force's GPU state.
   *
   * The next use of the force creates its GPU state again, on the GPU that is
   * current then. `ForceManager::adoptCurrentDevice()` calls this for every
   * subscribed force when the manager moves to another GPU.
   *
   * @pre The borrowed force pointer remains valid.
   */
  void releaseDevice(void) { return this->releaseDevice_impl(m_Force); }

  /**
   * @brief Clears forces and requested output through the concrete interface.
   *
   * If selective clearing is supported, false flags preserve stale output.
   * Otherwise this calls the original unconditional `ForceType::clear()`.
   * Default arguments retain unconditional standalone clearing.
   *
   * @pre The borrowed force pointer remains valid.
   * @note CUDA stream and synchronization behavior is defined by the force.
   */
  void clear(const bool calcEnergy = true, const bool calcVirial = true) {
    return this->clear_impl(m_Force, calcEnergy, calcVirial);
  }

  /**
   * @brief Computes the viewed force for a device coordinate-charge array.
   *
   * @param[in] xyzq Borrowed device pointer to at least `numAtoms` `Float4`
   * records in `[x, y, z, charge]` order. Coordinates are in angstroms and
   * charge is in elementary-charge units. The pointer must remain valid until
   * the viewed force has completed its CUDA work.
   * @param[in] calcEnergy Whether to update the viewed force's energy state.
   * @param[in] calcVirial Whether to update the viewed force's virial state.
   *
   * @pre The borrowed force pointer remains valid.
   * @pre The force has been initialized for the supplied array.
   * @note CUDA launch and synchronization behavior is defined by
   * `ForceType::calcForce()`.
   */
  void calcForce(const Float4 *xyzq, const bool calcEnergy,
                 const bool calcVirial) {
    return this->calcForce_impl(m_Force, xyzq, calcEnergy, calcVirial);
  }

  /**
   * @brief Updates the viewed force's box dimensions.
   *
   * @param[in] boxDimensions Three box lengths in `[x, y, z]` order, in
   * angstroms.
   *
   * @pre The borrowed force pointer remains valid.
   * @note Validation, transfer, and synchronization behavior is defined by
   * `ForceType::setBoxDimensions()`.
   */
  void setBoxDimensions(const std::vector<double> &boxDimensions) {
    return this->setBoxDimensions_impl(m_Force, boxDimensions);
  }

  /**
   * @brief Returns the viewed force's fixed-point force storage.
   *
   * @return A copied shared owner of the `Force<long long int>` object returned
   * by `ForceType::getForce()`. Its device array uses structure-of-arrays
   * component layout with the object's reported stride.
   *
   * @pre The borrowed force pointer remains valid.
   */
  std::shared_ptr<Force<long long int>> getForce(void) {
    return this->getForce_impl(m_Force);
  }

  /**
   * @brief Returns the viewed force's energy and virial storage.
   *
   * @return A copied shared owner of the `CudaEnergyVirial` object returned by
   * `ForceType::getEnergyVirial()`.
   *
   * @pre The borrowed force pointer remains valid.
   */
  std::shared_ptr<CudaEnergyVirial> getEnergyVirial(void) const {
    return this->getEnergyVirial_impl(m_Force);
  }

  /**
   * @brief Reports whether the viewed force contributes a virial.
   *
   * @return The value of `ForceType::contributesVirial` captured when the view
   * was constructed.
   */
  bool contributesVirial(void) const { return m_ContributesVirial; }

  /**
   * @brief Returns the CHARMM energy term that reports the viewed force.
   *
   * @return The value of `ForceType::energyTerm` captured when the view was
   * constructed, or `"user"` when the force type declares none.
   */
  const char *energyTerm(void) const { return m_EnergyTerm; }

private:
  /** Dispatches selective clearing when available for a concrete force type. */
  template <typename ForceType>
  static auto clearOutput(ForceType *force, const bool calcEnergy,
                          const bool calcVirial, int)
      -> decltype(force->clear(calcEnergy, calcVirial), void()) {
    return force->clear(calcEnergy, calcVirial);
  }

  template <typename ForceType>
  static void clearOutput(ForceType *force, const bool, const bool, long int) {
    return force->clear();
  }

  /**
   * @brief Invokes a concrete force's optional PBC compatibility operation.
   *
   * The `int` overload participates only when `force->supportsPBC(pbc)` is
   * well-formed and convertible to `bool`. The `long int` overload supplies
   * unrestricted compatibility for existing force types that do not declare the
   * operation.
   */
  template <typename ForceType>
  static auto queryPBCSupport(ForceType *force, const PBC pbc, int)
      -> decltype(static_cast<bool>(force->supportsPBC(pbc))) {
    return static_cast<bool>(force->supportsPBC(pbc));
  }

  template <typename ForceType>
  static bool queryPBCSupport(ForceType *, const PBC, long int) {
    return true;
  }

  /**
   * @brief Invokes a concrete force's optional anchoring query.
   *
   * The `int` overload participates only when `force->anchorsSystem()` is
   * well-formed and convertible to `bool`. The `long int` overload reports
   * that a force without the query does not hold the system in place.
   */
  template <typename ForceType>
  static auto queryAnchorsSystem(ForceType *force, int)
      -> decltype(static_cast<bool>(force->anchorsSystem())) {
    return static_cast<bool>(force->anchorsSystem());
  }

  template <typename ForceType>
  static bool queryAnchorsSystem(ForceType *, long int) {
    return false;
  }

  /**
   * @brief Reads a concrete force's optional CHARMM energy-term name.
   *
   * The `int` overload participates only when `ForceType::energyTerm` converts
   * to `const char *`. The `long int` overload reports user energy, CHARMM's
   * term for energies outside its own terms.
   */
  template <typename ForceType>
  static auto queryEnergyTerm(int)
      -> decltype(static_cast<const char *>(ForceType::energyTerm)) {
    return ForceType::energyTerm;
  }

  template <typename ForceType> static const char *queryEnergyTerm(long int) {
    return "user";
  }

private:
  /** Borrowed, type-erased pointer to the concrete subscribed force. */
  void *m_Force;

  /** Compile-time virial capability captured from the concrete force type. */
  bool m_ContributesVirial;

  /** CHARMM energy term captured from the concrete force type. */
  const char *m_EnergyTerm;

  /**
   * Type-erased dispatch table. Every entry expects `m_Force` to still point
   * to an object of the exact `ForceType` used by the constructor.
   */
  bool (*supportsPBC_impl)(void *force, const PBC pbc);
  bool (*anchorsSystem_impl)(void *force);
  void (*initialize_impl)(void *force, const int numAtoms,
                          const std::vector<double> &boxDimensions);
  void (*releaseDevice_impl)(void *force);
  void (*clear_impl)(void *force, const bool calcEnergy, const bool calcVirial);
  void (*calcForce_impl)(void *force, const Float4 *xyzq, bool calcEnergy,
                         bool calcVirial);
  void (*setBoxDimensions_impl)(void *force,
                                const std::vector<double> &boxDimensions);
  std::shared_ptr<Force<long long int>> (*getForce_impl)(void *force);
  std::shared_ptr<CudaEnergyVirial> (*getEnergyVirial_impl)(void *force);
};

/**
 * @brief Owns and coordinates native GPU force-evaluation backends.
 *
 * A `ForceManager` combines a @ref CharmmPSF and @ref CharmmParameters with
 * box, Ewald, cutoff, FFT-grid, spline, periodic-boundary, and van der Waals
 * configuration. Initialization constructs the bonded, direct-space, and
 * reciprocal-space CUDA backends, creates their streams and force storage,
 * initializes already subscribed forces, and allocates aggregate force,
 * energy, virial, and holonomic-constraint state.
 *
 * The manager retains shared ownership of its PSF and parameter set. Its
 * association with a @ref CharmmContext is weak and does not extend the
 * context's lifetime. Subscribed force objects and their associated streams,
 * force arrays, and energy-virial objects are retained through shared
 * ownership until they are unsubscribed or the manager is destroyed.
 *
 * The PSF, the parameter set, the box, and the periodic boundary condition of
 * a system are stored here and nowhere else, and a @ref CharmmContext reads
 * them from its manager. While the manager has a backlink to the context that
 * holds it, setPsf(), addPsf(), setPrm(), addPrm(), setBoxDimensions(), and
 * setPeriodicBoundaryCondition() run the context's setter for the same value.
 * That setter does the context's part (the atom data of a PSF, a pending
 * initialization, marking the images for centering) and then stores the value
 * here. A manager without such a backlink stores the value itself.
 *
 * The box, the periodic boundary condition, and the nonbonded settings can be
 * set in any order. The context that holds a manager initializes it as soon
 * as it has a PSF, a parameter set, and three positive box lengths, and a
 * manager without a context is initialized with initialize(). A nonbonded
 * setter that is called afterwards marks the force it concerns, and the next
 * force calculation rebuilds that force and checks the cutoff and the
 * switching distances. Settings made before the initialization build the
 * forces once.
 *
 * Force calculations consume a device-resident `Float4` coordinate-charge
 * array and produce device-resident structure-of-arrays force storage.
 * Component calculations use separate CUDA streams and are synchronized before
 * the aggregate force is returned as complete.
 *
 * A manager runs on the GPU that is current when `initialize()` runs and
 * records it. Its methods that do CUDA work make that GPU current first (see
 * makeDeviceCurrent()). A @ref CharmmContext initializes its manager on the
 * context's GPU and moves a manager initialized on another GPU there (see
 * adoptCurrentDevice()). Before its first initialization a manager does no CUDA
 * work.
 *
 * The base class is non-composite. Derived managers may override the child,
 * initialization, force, and potential-energy extension points.
 *
 * @warning `ForceManager` provides no internal synchronization for concurrent
 * host access. Configuration, subscription, initialization, force evaluation,
 * and mutable accessor use must be externally serialized.
 * @warning Initialization is not transactional. A failure can leave partially
 * allocated native or CUDA state, and `isInitialized()` then returns `false`.
 * @see force_manager
 */
class ForceManager : public std::enable_shared_from_this<ForceManager> {
public:
  /**
   * @brief Constructs an uninitialized manager with default configuration.
   *
   * The manager initially has no PSF, no parameter set, no context, no CUDA
   * force backends, and sentinel box dimensions. Its defaults are:
   *
   * - Ewald splitting parameter `0.34` inverse angstroms;
   * - pair-list cutoff `14.0` angstroms;
   * - switching onset `ctonnb` (CHARMM CTONNB), `10.0` angstroms;
   * - switching cutoff `ctofnb` (CHARMM CTOFNB), `12.0` angstroms;
   * - automatic FFT dimensions, represented by `-1` on each axis;
   * - PME spline order `4`;
   * - periodic boundary condition @ref PBC::P1;
   * - van der Waals model `VDW_VFSW`; and
   * - disabled energy-decomposition printing.
   *
   * The constructor does no CUDA work. `initialize()` creates the GPU storage.
   *
   * @post `isInitialized()` returns `false`.
   * @throws std::bad_alloc If host-side object or container allocation fails.
   */
  ForceManager(void);

  /**
   * @brief Constructs an uninitialized manager from a PSF and parameter set.
   *
   * The manager retains shared ownership of both collaborators; it does not
   * copy either object. CUDA force backends are not created until
   * `initialize()` is called directly or through a `CharmmContext`.
   *
   * @param[in] psf Shared owner of a non-null PSF. The manager retains a copy
   * of the shared pointer.
   * @param[in] prm Shared owner of a non-null parameter set. The manager
   * retains a copy of the shared pointer.
   *
   * @post `getPsf()` and `getPrm()` share ownership with the supplied objects.
   * @post `isInitialized()` returns `false`.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::InvalidArgument
   * if `psf` or `prm` is null.
   * @throws std::bad_alloc If host-side allocation fails.
   */
  ForceManager(std::shared_ptr<CharmmPSF> psf,
               std::shared_ptr<CharmmParameters> prm);

  /**
   * @brief Constructs a configuration-only deep copy of another manager.
   *
   * A non-null PSF and parameter set are copied into independent
   * `CharmmPSF` and `CharmmParameters` objects. Box dimensions, Ewald and
   * cutoff values, FFT dimensions, spline order, periodic-boundary condition,
   * and van der Waals model are copied, and so is the record of which of the
   * settings were set, so a copy hands the same settings to a manager that
   * replaces it (see CharmmContext::setForceManager()).
   *
   * The context association, initialized state, CUDA streams, CUDA backends,
   * force arrays, energy and virial values, subscribed forces, children, CUDA
   * clear graph, and print-energy flag are not copied. They retain the default
   * constructor state in the new manager.
   *
   * @param[in] other Manager whose configuration is copied. The source remains
   * unchanged.
   *
   * @post The new manager is uninitialized and has no associated context.
   * @post Any copied PSF and parameter set are independent of `other`.
   * @throws std::bad_alloc If collaborator or container allocation fails.
   */
  ForceManager(const ForceManager &other);

  /**
   * @brief Destroys the manager and releases its owned native resources.
   *
   * CUDA streams and cached graph objects are destroyed through non-throwing
   * cleanup paths. Cleanup failures are discarded. Shared ownership of the PSF,
   * parameter set, subscribed-force resources, and force arrays is released.
   *
   * A separately retained PSF, parameter set, subscribed force, or force-array
   * shared pointer may outlive the manager. A shared pointer returned by a
   * stream getter may keep the host `cudaStream_t` value allocated, but the
   * manager still destroys the underlying CUDA stream, so that handle must not
   * be used after manager destruction.
   *
   * @post Borrowed references returned by this manager are invalid.
   */
  virtual ~ForceManager(void) noexcept;

public:
  /**
   * @brief Stores a non-owning association with a `CharmmContext`.
   *
   * The manager stores `ctx` as a `std::weak_ptr`. Passing `nullptr` clears the
   * association. This method does not modify the supplied context and does not
   * call `CharmmContext::setForceManager()`.
   *
   * @param[in] ctx Context whose control block is observed. The pointer may be
   * null and is not retained through shared ownership.
   *
   * @post `getContext()` returns a shared owner when the context is still
   * alive, or an empty pointer after the association is cleared or expires.
   */
  void setContext(std::shared_ptr<CharmmContext> ctx);

  /**
   * @brief Sets the PSF retained by the manager.
   *
   * A manager that has a backlink to the context that holds it runs
   * CharmmContext::setPsf(), which checks the atom count, imports the PSF's
   * atom data, stores the PSF here, and initializes a complete manager again.
   * Without such a backlink, the supplied object is retained through shared
   * ownership and the manager's initialized flag is cleared. Existing CUDA
   * streams, backends, cached graph state, and force arrays are not
   * deallocated or rebuilt by this call.
   *
   * @param[in] psf Shared owner of a non-null PSF.
   *
   * @post `getPsf()` shares ownership with `psf`.
   * @post Without a backlink, `isInitialized()` returns `false`.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::InvalidArgument if `psf` is null, or if the
   * manager's context has another atom count. The PSF and the initialized
   * flag then remain unchanged.
   * @throws ApoCharmmError Propagates the errors of CharmmContext::setPsf()
   * when the manager has a backlink.
   *
   * @note A manager without a context stays uninitialized after this call
   * until initialize() runs.
   */
  void setPsf(std::shared_ptr<CharmmPSF> psf);

  /**
   * @brief Sets the parameter set retained by the manager.
   *
   * A manager that has a backlink to the context that holds it runs
   * CharmmContext::setPrm(), which stores the parameters here and initializes
   * a manager that they complete. The supplied object is retained through
   * shared ownership. An initialized manager stays initialized, and its bonded
   * and direct-space backends are rebuilt before the next force calculation.
   *
   * @param[in] prm Shared owner of a non-null parameter set.
   *
   * @post `getPrm()` shares ownership with `prm`.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::InvalidArgument if `prm` is null. The existing
   * parameter set remains unchanged on this validation failure.
   * @throws ApoCharmmError Propagates the errors of CharmmContext::setPrm()
   * when the manager has a backlink.
   */
  void setPrm(std::shared_ptr<CharmmParameters> prm);

  /**
   * @brief Loads and installs a PSF from a file.
   *
   * A new `CharmmPSF` is constructed from `psfPath` and installed through
   * setPsf(), so a manager with a backlink tells its context. The existing PSF
   * is replaced only after construction succeeds.
   *
   * @param[in] psfPath Non-empty file-system path to the CHARMM PSF file.
   *
   * @post On success, `getPsf()` owns the newly parsed PSF.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::Runtime if the
   * file cannot be read or its PSF records are invalid.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::Cuda if
   * construction of CUDA-backed PSF data fails.
   * @throws std::bad_alloc If parsing or collaborator allocation fails.
   *
   * @warning Without a backlink, existing initialized CUDA force state is not
   * deallocated by this call.
   */
  void addPsf(const std::filesystem::path &psfPath);

  /**
   * @brief Loads and installs parameters from one file.
   *
   * A new `CharmmParameters` is constructed from `prmPath` and installed
   * through setPrm(). The existing parameter set is replaced only after
   * construction succeeds.
   *
   * @param[in] prmPath Non-empty file-system path to a CHARMM parameter or
   * stream file.
   *
   * @post On success, `getPrm()` owns the newly parsed parameter set.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::Runtime if the
   * file cannot be read or a parameter record is invalid.
   * @throws std::bad_alloc If parsing or collaborator allocation fails.
   *
   * @warning Existing initialized CUDA force state is not deallocated by this
   * call.
   */
  void addPrm(const std::filesystem::path &prmPath);

  /**
   * @brief Loads and installs parameters from an ordered list of files.
   *
   * Files are parsed in `prmList` order into one new `CharmmParameters` object,
   * which is installed through setPrm(). The existing parameter set is
   * replaced only after all files are parsed successfully.
   *
   * @param[in] prmList Non-empty ordered list of file-system paths to CHARMM
   * parameter or stream files.
   *
   * @post On success, `getPrm()` owns the newly parsed parameter set.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::InvalidArgument if `prmList` is empty.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::Runtime if a file
   * cannot be read or a parameter record is invalid.
   * @throws std::bad_alloc If parsing or collaborator allocation fails.
   *
   * @warning Existing initialized CUDA force state is not deallocated by this
   * call.
   */
  void addPrm(const std::vector<std::filesystem::path> &prmList);

  /**
   * @brief Sets the orthorhombic box dimensions.
   *
   * A manager that has a backlink to the context that holds it runs
   * CharmmContext::setBoxDimensions(), which stores the lengths here, marks
   * the images for centering, and initializes a manager that they complete.
   * The three values are copied into the manager's box vector, and existing
   * bonded, reciprocal, direct, and subscribed force objects receive the new
   * box in that order. An FFT grid that was never set with setFFTGrid() is
   * recomputed for the new box.
   *
   * A cutoff that no longer fits the box is reported by the next force
   * calculation. This call does not clear the initialized flag.
   *
   * @param[in] boxDimensions Exactly three finite positive lengths in
   * `[x, y, z]` order, in angstroms.
   *
   * @post On successful return, `getBoxDimensions()` equals `boxDimensions`.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::InvalidArgument if `boxDimensions` does not
   * contain exactly three values, or if any value is non-finite or not
   * positive.
   * @throws ApoCharmmError Propagates a categorized error from an already
   * constructed native or subscribed force receiving the box update, and the
   * errors of CharmmContext::setBoxDimensions() when the manager has a
   * backlink.
   *
   * @warning Propagation is not transactional. A failure from a downstream
   * force occurs after the manager's stored box has changed and after any
   * earlier force objects have accepted the update.
   */
  virtual void setBoxDimensions(const std::vector<double> &boxDimensions);

  /**
   * @brief Sets the Ewald splitting parameter.
   *
   * @param[in] kappa Finite non-negative Ewald parameter in inverse angstroms.
   *
   * @post `getKappa()` returns `kappa`, subject to float representation.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::InvalidArgument if `kappa` is non-finite or
   * negative.
   *
   * @note An initialized manager rebuilds its reciprocal- and direct-space
   * forces before the next force calculation. A value that was set here, also
   * the one the manager already had, goes to a manager that replaces this one
   * in its context (see CharmmContext::setForceManager()).
   */
  virtual void setKappa(const float kappa);

  /**
   * @brief Sets the direct-space pair-list cutoff.
   *
   * @param[in] cutoff Finite positive distance in angstroms.
   *
   * @post `getCutoff()` returns `cutoff`.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::InvalidArgument if `cutoff` is non-finite or not
   * positive.
   *
   * @note A force calculation requires this value not to exceed half the X
   * box length. An initialized manager rebuilds its direct-space force and
   * its neighbor list before the next force calculation. A value that was set
   * here goes to a manager that replaces this one in its context (see
   * CharmmContext::setForceManager()).
   */
  virtual void setCutoff(const float cutoff);

  /**
   * @brief Sets the nonbonded switching onset, CHARMM CTONNB.
   *
   * Switching and force-switching functions start acting at this distance.
   *
   * @param[in] ctonnb Finite positive distance in angstroms.
   *
   * @post `getCtonnb()` returns `ctonnb`.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::InvalidArgument if `ctonnb` is non-finite or not
   * positive.
   *
   * @note The order `ctonnb < ctofnb < cutoff` is checked when forces are
   * calculated, not here, so the three values can be set in any order, before
   * or after the box. An initialized manager rebuilds its direct-space force
   * before the next force calculation. A value that was set here goes to a
   * manager that replaces this one in its context (see
   * CharmmContext::setForceManager()).
   */
  virtual void setCtonnb(const float ctonnb);

  /**
   * @brief Sets the nonbonded switching cutoff, CHARMM CTOFNB.
   *
   * Switched interactions reach zero at this distance, and the direct-space
   * kernels skip pairs beyond it.
   *
   * @param[in] ctofnb Finite positive distance in angstroms.
   *
   * @post `getCtofnb()` returns `ctofnb`.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::InvalidArgument if `ctofnb` is non-finite or not
   * positive.
   *
   * @note The order `ctonnb < ctofnb < cutoff` is checked when forces are
   * calculated, not here, so the three values can be set in any order, before
   * or after the box. An initialized manager rebuilds its direct-space force
   * before the next force calculation. A value that was set here goes to a
   * manager that replaces this one in its context (see
   * CharmmContext::setForceManager()).
   */
  virtual void setCtofnb(const float ctofnb);

  /**
   * @brief Sets the three PME FFT grid dimensions.
   *
   * A grid that was never set follows the box (see getFFTGrid()). A grid that
   * is set here stays as set.
   *
   * @param[in] nfftx Positive dimensionless grid size along X.
   * @param[in] nffty Positive dimensionless grid size along Y.
   * @param[in] nfftz Positive dimensionless grid size along Z.
   *
   * @post `getFFTGrid()` returns `{nfftx, nffty, nfftz}`.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::InvalidArgument if any dimension is not positive.
   *
   * @note An initialized manager rebuilds its reciprocal-space force before
   * the next force calculation. A grid that was set here goes to a manager
   * that replaces this one in its context (see
   * CharmmContext::setForceManager()).
   */
  virtual void setFFTGrid(const int nfftx, const int nffty, const int nfftz);

  /**
   * @brief Sets the PME interpolation spline order.
   *
   * The PME kernels implement the spline orders 4, 6, and 8.
   *
   * @param[in] pmeSplineOrder Dimensionless spline order, 4, 6, or 8.
   *
   * @post `getPmeSplineOrder()` returns `pmeSplineOrder`.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::InvalidArgument
   * if `pmeSplineOrder` is not 4, 6, or 8.
   *
   * @note An initialized manager rebuilds its reciprocal-space force before
   * the next force calculation. A value that was set here goes to a manager
   * that replaces this one in its context (see
   * CharmmContext::setForceManager()).
   */
  virtual void setPmeSplineOrder(const int pmeSplineOrder);

  /**
   * @brief Sets the periodic boundary condition after compatibility validation.
   *
   * Before changing manager state, the setter requires `pbc` to be either
   * @ref PBC::P1 or @ref PBC::P21 and requires every subscribed force to
   * support it. A manager that has a backlink to the context that holds it
   * then runs CharmmContext::setPeriodicBoundaryCondition(), which stores the
   * value here. After a change, the next force calculation of the context
   * centers the coordinates under the new condition and rebuilds the neighbor
   * list.
   *
   * @param[in] pbc Declared @ref PBC value to retain.
   *
   * @post On success, `getPeriodicBoundaryCondition()` returns `pbc`.
   * @post If the value changes while the manager is initialized, the
   * reciprocal and direct backends are marked dirty and `isInitialized()`
   * returns `true`.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::InvalidArgument
   * if `pbc` is not a named enumerator or any subscribed force does not support
   * it.
   * @throws ApoCharmmError Propagates the errors of
   * CharmmContext::setPeriodicBoundaryCondition() when the manager has a
   * backlink.
   *
   * @note A validation failure leaves the current PBC, initialized state,
   * backend dirty flags, and subscription state unchanged.
   * @warning Existing CUDA backend state is not deallocated by this call. When
   * the manager is initialized, its reciprocal- and direct-space backends are
   * marked dirty for rebuilding.
   */
  virtual void setPeriodicBoundaryCondition(const PBC pbc);

  /**
   * @brief Sets the native van der Waals model code.
   *
   * @param[in] vdwType Integer model code from `VDW_VSH` through `VDW_DBEXP`,
   * inclusive, corresponding to values `1` through `6`.
   *
   * @post `getVdwType()` returns `vdwType`.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::InvalidArgument if `vdwType` is outside
   * `[1, 6]`.
   *
   * @note An initialized manager rebuilds its direct-space force before the
   * next force calculation. A value that was set here goes to a manager that
   * replaces this one in its context (see CharmmContext::setForceManager()).
   */
  virtual void setVdwType(const int vdwType);

  /**
   * @brief Enables or disables energy-decomposition printing.
   *
   * When enabled, `calcForce()` writes standard and subscribed energy
   * components to `std::cout` whenever `calcEnergy` is `true`.
   *
   * @param[in] printEnergyDecomposition Whether to print energy terms. Omitting
   * the argument enables printing.
   *
   * @post The selected flag is used by subsequent energy-producing force
   * calculations.
   */
  void setPrintEnergyDecomposition(const bool printEnergyDecomposition = true);

  /**
   * @brief Rejects child managers in the non-composite base implementation.
   *
   * Derived composite managers override this extension point.
   *
   * @param[in] fm Proposed child manager.
   *
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::InvalidArgument if `fm` is null.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::Runtime for every
   * non-null `fm`, because the base manager does not support children.
   */
  virtual void addForceManager(std::shared_ptr<ForceManager> fm);

public:
  /**
   * @brief Returns the associated `CharmmContext` when it is still alive.
   *
   * @return A newly acquired shared owner of the associated context, or an
   * empty `std::shared_ptr` when the weak association is unset or expired.
   */
  std::shared_ptr<CharmmContext> getContext(void);

  /**
   * @brief Reports whether the associated `CharmmContext` is still alive.
   *
   * @return `true` when the stored weak reference is not expired; otherwise
   * `false`.
   *
   * @note The result can become stale immediately if another thread releases
   * the final context owner. `ForceManager` provides no internal locking.
   */
  bool hasCharmmContext(void) const;

  /**
   * @brief Returns the retained PSF.
   *
   * @return A copied shared owner of the current PSF, or an empty pointer when
   * no PSF has been set. The returned owner may outlive the manager.
   */
  virtual std::shared_ptr<CharmmPSF> getPsf(void);

  /**
   * @brief Returns the retained parameter set.
   *
   * @return A copied shared owner of the current parameter set, or an empty
   * pointer when no parameters have been set. The returned owner may outlive
   * the manager.
   */
  std::shared_ptr<CharmmParameters> getPrm(void);

  /**
   * @brief Reports whether native force initialization completed.
   *
   * @return `true` only after `initialize()` reaches its successful final
   * assignment; otherwise `false`.
   *
   * @note A `false` result does not imply that no partial CUDA resources were
   * allocated by an earlier failed initialization.
   */
  virtual bool isInitialized(void) const;

  /**
   * @brief Returns read-only SHAKE atom-index records.
   *
   * Each `Int4` record represents one heavy-atom-centered constrained group:
   * `(heavy, hydrogen1, hydrogen2, hydrogen3)`. Unused hydrogen positions are
   * `-1`. The container is populated by `initialize()` and may be empty.
   *
   * @return A borrowed read-only alias of manager-owned host/device mirrored
   * storage. It remains valid until the manager is destroyed or the container
   * is reassigned by another initialization.
   */
  const CudaContainer<Int4> &getShakeAtoms(void) const;

  /**
   * @brief Returns mutable SHAKE atom-index records.
   *
   * @return A borrowed mutable alias with the layout documented by the const
   * overload.
   *
   * @warning Direct mutation bypasses topology validation and can make
   * host/device constraint state inconsistent with the PSF.
   */
  CudaContainer<Int4> &getShakeAtoms(void);

  /**
   * @brief Returns read-only SHAKE parameter records.
   *
   * Each `Float4` contains the solver fields
   * `(inverse-heavy-mass, average-mass-field, squared-bond-length,
   * inverse-hydrogen-mass)`. Reciprocal masses use inverse atomic mass units,
   * the average-mass field uses atomic mass units, and the squared bond length
   * uses square angstroms. The representation is solver-internal and is not a
   * stable interchange format.
   *
   * @return A borrowed read-only alias of manager-owned host/device mirrored
   * storage. It remains valid until the manager is destroyed or the container
   * is reassigned by another initialization.
   */
  const CudaContainer<Float4> &getShakeParams(void) const;

  /**
   * @brief Returns mutable SHAKE parameter records.
   *
   * @return A borrowed mutable alias with the layout documented by the const
   * overload.
   *
   * @warning Direct mutation bypasses mass, topology, and bond-parameter
   * validation.
   */
  CudaContainer<Float4> &getShakeParams(void);

  /**
   * @brief Returns read-only bonded energy and virial state.
   *
   * @return A borrowed read-only alias valid until manager destruction.
   *
   * @note The call performs no transfer or synchronization. Host energy values
   * are current only after an energy-producing calculation has copied them.
   */
  const CudaEnergyVirial &getBondedEnergyVirial(void) const;

  /**
   * @brief Returns mutable bonded energy and virial state.
   *
   * @return A borrowed mutable alias valid until manager destruction.
   * @warning Direct mutation can invalidate force-manager energy invariants.
   */
  CudaEnergyVirial &getBondedEnergyVirial(void);

  /**
   * @brief Returns read-only reciprocal energy and virial state.
   *
   * @return A borrowed read-only alias valid until manager destruction.
   *
   * @note The call performs no transfer or synchronization.
   */
  const CudaEnergyVirial &getReciprocalEnergyVirial(void) const;

  /**
   * @brief Returns mutable reciprocal energy and virial state.
   *
   * @return A borrowed mutable alias valid until manager destruction.
   * @warning Direct mutation can invalidate force-manager energy invariants.
   */
  CudaEnergyVirial &getReciprocalEnergyVirial(void);

  /**
   * @brief Returns read-only direct-space energy and virial state.
   *
   * @return A borrowed read-only alias valid until manager destruction.
   *
   * @note The call performs no transfer or synchronization.
   */
  const CudaEnergyVirial &getDirectEnergyVirial(void) const;

  /**
   * @brief Returns mutable direct-space energy and virial state.
   *
   * @return A borrowed mutable alias valid until manager destruction.
   * @warning Direct mutation can invalidate force-manager energy invariants.
   */
  CudaEnergyVirial &getDirectEnergyVirial(void);

  /**
   * @brief Returns the current host-side energy decomposition.
   *
   * The returned map contains the keys `bond`, `angle`, `ureyb`, `dihe`,
   * `imdihe`, `cmap`, `ewks`, `ewse`, `ewex`, `elec`, `vdw`, `harm`, `resd`,
   * `hmcm`, `geo`, and `user`. Each subscribed force adds the default energy
   * component of its energy-virial object to the CHARMM term that its type
   * names (see `ForceView::energyTerm()`): `harm` for CONS HARM, `resd`,
   * `hmcm`, and `geo` for MMFP GEO. `user` sums the forces whose types name no
   * term, or a term that is not one of these keys. Values use kilocalories per
   * mole.
   *
   * This method reads existing host mirrors. It does not copy energy values
   * from the device and does not synchronize a CUDA stream.
   *
   * @return A new map containing copied energy labels and values.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::NotInitialized if the manager is not initialized.
   * @throws std::bad_alloc If map or string allocation fails.
   *
   * @pre An energy-producing force calculation has completed if current values
   * are required.
   */
  std::map<std::string, double> getEnergyComponents(void);

  /**
   * @brief Returns the bonded-force CUDA stream holder.
   *
   * @return A copied shared owner of the host `cudaStream_t` value, or an empty
   * pointer before initialization.
   *
   * @warning The manager owns the underlying CUDA stream and destroys it during
   * cleanup regardless of external copies of this shared pointer.
   */
  std::shared_ptr<cudaStream_t> getBondedStream(void);

  /**
   * @brief Returns the reciprocal-force CUDA stream holder.
   *
   * @return A copied shared owner of the host `cudaStream_t` value, or an empty
   * pointer before initialization.
   *
   * @warning The manager owns the underlying CUDA stream.
   */
  std::shared_ptr<cudaStream_t> getReciprocalStream(void);

  /**
   * @brief Returns the direct-force CUDA stream holder.
   *
   * @return A copied shared owner of the host `cudaStream_t` value, or an empty
   * pointer before initialization.
   *
   * @warning The manager owns the underlying CUDA stream.
   */
  std::shared_ptr<cudaStream_t> getDirectStream(void);

  /**
   * @brief Returns the aggregate-force CUDA stream holder.
   *
   * @return A copied shared owner of the host `cudaStream_t` value, or an empty
   * pointer before initialization.
   *
   * @warning The manager owns the underlying CUDA stream.
   */
  std::shared_ptr<cudaStream_t> getForceManagerStream(void);

  /**
   * @brief Returns synchronized bonded fixed-point force storage.
   *
   * @return A copied shared owner of device-resident
   * `Force<long long int>` storage. Components use structure-of-arrays layout
   * with X at offset `0`, Y at `stride`, and Z at `2 * stride`. Raw values must
   * be multiplied by `INV_FORCE_SCALE` to recover force values in
   * kilocalories per mole per angstrom.
   *
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::NotInitialized if the manager is not initialized.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::Cuda if
   * synchronizing the aggregate stream fails.
   */
  std::shared_ptr<Force<long long int>> getBondedForcevalues(void);

  /**
   * @brief Returns synchronized reciprocal fixed-point force storage.
   *
   * @return A copied shared owner with the same layout and scaling as
   * `getBondedForcevalues()`.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::NotInitialized if the manager is not initialized.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::Cuda if
   * synchronization fails.
   */
  std::shared_ptr<Force<long long int>> getReciprocalForcevalues(void);

  /**
   * @brief Returns synchronized direct-space fixed-point force storage.
   *
   * @return A copied shared owner with the same layout and scaling as
   * `getBondedForcevalues()`.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::NotInitialized if the manager is not initialized.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::Cuda if
   * synchronization fails.
   */
  std::shared_ptr<Force<long long int>> getDirectForcevalues(void);

  /**
   * @brief Returns synchronized aggregate double-precision force storage.
   *
   * @return A copied shared owner of device-resident `Force<double>` storage
   * using structure-of-arrays layout and force units of kilocalories per mole
   * per angstrom.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::NotInitialized if the manager is not initialized.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::Cuda if
   * synchronization fails.
   */
  std::shared_ptr<Force<double>> getTotalForcevalues(void);

  /**
   * @brief Returns the aggregate double-precision force storage.
   *
   * This is an aliasing API for `getTotalForcevalues()`.
   *
   * @return A copied shared owner of the same `Force<double>` object returned
   * by `getTotalForcevalues()`.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::NotInitialized if the manager is not initialized.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::Cuda if
   * synchronization fails.
   */
  virtual std::shared_ptr<Force<double>> getForces(void);

  /**
   * @brief Returns the component stride of aggregate force storage.
   *
   * @return Number of `double` elements between corresponding X, Y, and Z
   * components. The value is dimensionless and may exceed the atom count due to
   * alignment.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::NotInitialized if the manager is not initialized.
   */
  int getForceStride(void) const;

  /**
   * @brief Returns read-only stored box dimensions.
   *
   * @return A borrowed read-only reference to exactly three values in
   * `[x, y, z]` order, in angstroms. Before a box is set, the base constructor
   * stores three sentinel values near `-9999.9999`.
   */
  virtual const std::vector<double> &getBoxDimensions(void) const;

  /**
   * @brief Returns the stored Ewald splitting parameter.
   *
   * @return Kappa in inverse angstroms.
   */
  float getKappa(void) const;

  /**
   * @brief Returns the stored pair-list cutoff.
   *
   * @return Cutoff distance in angstroms.
   */
  float getCutoff(void) const;

  /**
   * @brief Returns the switching onset, CHARMM CTONNB.
   *
   * @return Distance in angstroms.
   */
  float getCtonnb(void) const;

  /**
   * @brief Returns the switching cutoff, CHARMM CTOFNB.
   *
   * @return Distance in angstroms.
   */
  float getCtofnb(void) const;

  /**
   * @brief Returns the three stored PME FFT grid dimensions.
   *
   * @return A new `{nfftx, nffty, nfftz}` vector of dimensionless grid sizes.
   * A grid that was never set with setFFTGrid() follows the box that a caller
   * sets: each value is the largest even number that does not exceed the box
   * length, at least two, and `-1` until a box is set. A box that an
   * integrator changes keeps the grid.
   */
  std::vector<int> getFFTGrid(void) const;

  /**
   * @brief Returns the PME interpolation spline order.
   *
   * @return Dimensionless spline order, 4, 6, or 8. The default is `4`.
   */
  int getPmeSplineOrder(void) const;

  /**
   * @brief Returns the stored periodic boundary condition.
   *
   * @return Current @ref PBC value.
   */
  PBC getPeriodicBoundaryCondition(void) const;

  /**
   * @brief Returns aggregate potential-energy storage.
   *
   * @return A borrowed mutable alias of a one-element `CudaContainer<double>`
   * in kilocalories per mole.
   *
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::NotInitialized if the manager is not initialized.
   *
   * @note The current device value is updated only when `calcForce()` is called
   * with `calcEnergy == true`. The host mirror is transferred only by code that
   * explicitly requests a transfer or prints the decomposition.
   * @note This accessor performs no synchronization or transfer.
   */
  virtual CudaContainer<double> &getPotentialEnergy(void);

  /**
   * @brief Returns the current standard potential-energy sum on the host.
   *
   * The current implementation copies the bonded, reciprocal, and direct
   * energy-virial objects to host storage, synchronizes the aggregate stream,
   * and sums `bond`, `angle`, `ureyb`, `dihe`, `imdihe`, `cmap`, `ewks`,
   * `ewse`, `ewex`, `elec`, and `vdw`.
   *
   * @return The listed energy-term sum, narrowed to `float`, in kilocalories
   * per mole.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::NotInitialized if the manager is not initialized.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::Cuda if a
   * device-to-host copy or stream synchronization fails.
   *
   * @warning The current implementation omits all subscribed-force energies.
   * It is therefore not equivalent to the one-element total produced by
   * `calcForce(..., calcEnergy = true, ...)`.
   */
  virtual float getPotentialEnergies(void);

  /**
   * @brief Sums standard and eligible subscribed virial contributions.
   *
   * The method obtains the bonded, reciprocal, and direct nine-element virial
   * arrays, transfers them to the host, halves the reciprocal contribution for
   * @ref PBC::P21, adds subscribed virials whose force type reports
   * `contributesVirial`, and transfers the aggregate back to the device.
   *
   * @return A borrowed mutable alias of a nine-element
   * `CudaContainer<double>`. Values use energy units of kilocalories per mole.
   * Both host and device representations contain the aggregate on successful
   * return.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::NotInitialized if the manager is not initialized.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::Cuda if a virial
   * copy or transfer fails.
   *
   * @note The nine components are stored in row-major `xx, xy, xz, yx, yy, yz,
   * zx, zy, zz` order. The bonded, direct-space, and subscribed contributions
   * follow the sign of CHARMM's internal virial, `W_ab = -sum_i r_i,a * g_i,b`
   * for positions `r` and potential-energy gradients `g`, with periodic shift
   * terms where a force records them. Under @ref PBC::P21, a pair that crosses
   * an x face is counted with its image atom one x box length below, at
   * `x - Lx`, which sets the `xy`, `xz`, `yx`, and `zx` components.
   */
  virtual CudaContainer<double> &getVirial(void);

  /**
   * @brief Returns the native van der Waals model code.
   *
   * @return Integer model code in `[1, 6]` for manager state created through
   * the validated setter.
   */
  int getVdwType(void) const;

  /**
   * @brief Reports whether this manager is composite.
   *
   * @return `false` for the base `ForceManager`.
   */
  virtual bool isComposite(void) const;

  /**
   * @brief Reports whether a subscribed force holds the system in place.
   *
   * An absolute positional restraint with a nonzero constant, such as an
   * active `HarmonicRestraintForce`, ties the system to fixed positions. The
   * integrators then keep the center-of-mass motion and its degrees of
   * freedom.
   *
   * @return `true` when any subscribed force reports that it anchors the
   * system (see `ForceView::anchorsSystem()`).
   */
  virtual bool anchorsSystem(void) const;

  /**
   * @brief Returns read-only child-manager storage.
   *
   * @return A borrowed read-only reference to the base manager's child vector.
   * The vector is empty unless modified through the mutable accessor or by a
   * derived implementation.
   */
  virtual const std::vector<std::shared_ptr<ForceManager>> &
  getChildren(void) const;

  /**
   * @brief Returns mutable child-manager storage.
   *
   * @return A borrowed mutable reference to the base manager's child vector.
   *
   * @warning Direct mutation bypasses `addForceManager()` and can make
   * `isComposite()` disagree with the stored children.
   */
  virtual std::vector<std::shared_ptr<ForceManager>> &getChildren(void);

public:
  /**
   * @brief Makes the manager's GPU current on the calling thread.
   *
   * The manager's GPU is the one its latest `initialize()` ran on. A manager
   * without GPU state, before its first initialization or after
   * adoptCurrentDevice() released it, leaves the current GPU alone. Every
   * manager method that does CUDA work calls this first. Native code that
   * copies the manager's containers itself calls it too.
   *
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::Cuda if
   * `cudaSetDevice()` fails.
   */
  void makeDeviceCurrent(void) const;

  /**
   * @brief Prepares the manager to run on the calling thread's current GPU.
   *
   * When the manager has GPU state on another GPU, it releases that state with
   * that GPU current, every subscribed force releases its own (see ForceView),
   * the manager becomes uninitialized, and the calling thread's GPU is made
   * current again, so the next `initialize()` builds everything there. A
   * manager on the current GPU, or one without GPU state, is unchanged. @ref
   * CharmmContext calls this when it takes the manager.
   *
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::Cuda if the
   * current GPU cannot be read or set.
   */
  void adoptCurrentDevice(void);

  /**
   * @brief Initializes all native force-evaluation state.
   *
   * Initialization validates required collaborators and constructs resources
   * in this order:
   *
   * 1. bonded stream, lists, coefficients, fixed-point force storage, and
   *    bonded backend,
   * 2. reciprocal stream, fixed-point force storage, and PME reciprocal
   *    backend,
   * 3. direct stream and fixed-point force storage, and, when the nonbonded
   *    distances fit, exclusions, neighbor-list state, and PME direct backend,
   * 4. every force already registered through `subscribe()`,
   * 5. aggregate stream and double-precision force storage,
   * 6. one-element aggregate potential-energy storage, and
   * 7. SHAKE atom and parameter records.
   *
   * The distances fit when `ctonnb < ctofnb < cutoff` holds and the cutoff
   * does not exceed half the X box length. A manager whose distances do not
   * fit is initialized without its direct-space force. The next force
   * calculation builds that force, or reports the distances that still do not
   * fit, so the cutoff and the box can be set in either order.
   *
   * The method performs a device-wide synchronization before creating the
   * aggregate potential-energy container and marks the manager initialized only
   * after every phase succeeds.
   *
   * Everything is created on the calling thread's current GPU, which the
   * manager records (see makeDeviceCurrent()). Once the checks pass, a repeated
   * initialization releases all GPU state of the previous one, including the
   * cached clear graph, and the manager is uninitialized until everything is
   * built again. A failed check leaves the previous initialization in place.
   *
   * @pre A non-null PSF and parameter set have been installed.
   * @pre Three finite positive box dimensions have been set.
   * @pre The current periodic-boundary value is a named @ref PBC enumerator and
   * every subscribed force supports it.
   *
   * @post On success, `isInitialized()` returns `true`, all four native streams
   * and force arrays are allocated, and already subscribed forces have received
   * the atom count and box.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::NotInitialized if
   * the PSF, parameter set, or box has not been set.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::InvalidArgument
   * if the current PBC value is invalid, any subscribed force does not support
   * it, or automatic-grid validation fails.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::Runtime if the
   * PSF atom count is not positive or a topology/parameter operation reports a
   * runtime failure.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::Cuda if CUDA
   * stream creation, force allocation, backend setup, transfer, or
   * synchronization fails.
   * @throws std::bad_alloc If native object or container allocation fails.
   *
   * @warning Initialization is not transactional. A failure after the checks
   * can leave partially allocated resources, and `isInitialized()` then returns
   * `false`, also for a manager that was initialized before.
   */
  virtual void initialize(void);

  /**
   * @brief Rebuilds the direct-space neighbor list for current coordinates.
   *
   * @param[in] xyzq Borrowed device pointer to at least the retained PSF's atom
   * `Float4` records in `[x, y, z, charge]` order. Coordinates are in
   * angstroms and charges are in elementary-charge units.
   *
   * @pre The manager is initialized.
   * @pre `xyzq` is non-null, device-accessible, and remains valid until the
   * direct backend has completed its work.
   * @throws ApoCharmmError Propagates a categorized direct-backend or CUDA
   * failure.
   *
   * @note This method performs no explicit manager-level validation or stream
   * synchronization. While the direct-space force waits for distances that
   * fit (see initialize()), it builds nothing, and the next force calculation
   * reports the distances.
   */
  virtual void resetNeighborList(const Float4 *xyzq);

  /**
   * @brief Clears force and requested energy-virial state.
   *
   * On first use, the method captures and instantiates a CUDA graph that clears
   * the three built-in fixed-point force arrays. The capture is thread-local,
   * so other host threads keep using CUDA while this thread records the graph.
   * Later calls launch the cached graph. Requested energy and virial state is
   * cleared on the component streams. Subscribed forces receive the calculation
   * flags when they support selective clearing. Legacy forces retain
   * unconditional clearing. The aggregate stream is synchronized before return.
   *
   * @param[in] reset Must be `false`. Neighbor-list reset through this argument
   * is not implemented.
   * @param[in] calcEnergy Whether energy state will be computed and therefore
   * must be cleared.
   * @param[in] calcVirial Whether virial state will be computed and therefore
   * must be cleared.
   *
   * @pre The manager is initialized.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::NotImplemented if `reset` is `true`.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::Cuda if graph
   * capture, instantiation, launch, force clearing, or synchronization fails.
   * @throws ApoCharmmError Propagates a categorized subscribed-force clear
   * failure.
   */
  void calcForcePart1(const bool reset, const bool calcEnergy,
                      const bool calcVirial);

  /**
   * @brief Enqueues all built-in and subscribed force calculations.
   *
   * Bonded, reciprocal, and direct calculations are enqueued on their
   * respective streams. Each subscribed force is then invoked, with its virial
   * flag enabled only when both `calcVirial` is true and the force declares
   * that it contributes a virial.
   *
   * @param[in] xyzq Borrowed device pointer to at least `getNumAtoms()`
   * `Float4` coordinate-charge records.
   * @param[in] calcEnergy Whether each force should compute energy.
   * @param[in] calcVirial Whether eligible forces should compute virial.
   *
   * @pre `calcForcePart1()` has completed for this evaluation.
   * @pre The manager is initialized and `xyzq` is valid device storage.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::InvalidArgument
   * if the direct-space force has to be built and `ctonnb < ctofnb < cutoff`
   * does not hold or the cutoff exceeds half the X box length.
   * @throws ApoCharmmError Propagates categorized backend, subscribed-force, or
   * CUDA failures.
   *
   * @note This phase does not wait for the enqueued calculations to finish.
   */
  void calcForcePart2(const Float4 *xyzq, const bool calcEnergy,
                      const bool calcVirial);

  /**
   * @brief Synchronizes component work and assembles aggregate outputs.
   *
   * The method clears aggregate force storage, waits for each component and
   * subscribed stream, and adds every fixed-point force into the aggregate
   * double-precision force array. When requested, it converts force storage for
   * virial calculation, computes eligible virials, copies energies to host
   * storage, sums standard and subscribed energy terms on the aggregate stream,
   * and optionally prints the decomposition.
   *
   * @param[in] xyzq Borrowed device pointer to the same coordinate-charge array
   * passed to `calcForcePart2()`.
   * @param[in] calcEnergy Whether to update aggregate potential-energy state.
   * @param[in] calcVirial Whether to update virial state.
   *
   * @pre `calcForcePart2()` has enqueued all component calculations.
   * @pre The manager is initialized and `xyzq` remains valid.
   * @post Aggregate force storage is complete before return.
   * @post If `calcEnergy` is true, aggregate device energy is complete and all
   * component host energy mirrors have been copied.
   * @post If `calcVirial` is true, requested virial calculations have
   * completed.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::Cuda if
   * synchronization, conversion, aggregation, transfer, or a CUDA launch
   * reports failure.
   * @throws ApoCharmmError Propagates categorized subscribed-force failures.
   *
   * @note If `calcEnergy` or `calcVirial` is false, the corresponding previous
   * built-in output remains observable and must be treated as stale. This also
   * applies to subscribed forces supporting selective clearing. Legacy forces
   * retain their concrete `clear()` behavior; all disabled outputs are stale.
   */
  void calcForcePart3(const Float4 *xyzq, const bool calcEnergy,
                      const bool calcVirial);

  /**
   * @brief Computes aggregate forces and optional energy and virial outputs.
   *
   * This convenience method calls `calcForcePart1()`, `calcForcePart2()`, and
   * `calcForcePart3()` in that order.
   *
   * @param[in] xyzq Borrowed device pointer to at least the retained PSF's atom
   * `Float4` records in `[x, y, z, charge]` order.
   * @param[in] reset Must be `false`, because `true` is unsupported.
   * @param[in] calcEnergy Whether to compute and aggregate potential energy.
   * @param[in] calcVirial Whether to compute virial contributions.
   *
   * @pre The manager is initialized.
   * @pre `xyzq` is non-null, device-accessible, and remains valid through
   * completion.
   * @post Aggregate force storage is complete before return.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::NotImplemented if `reset` is `true`.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::InvalidArgument
   * if the direct-space force has to be built and `ctonnb < ctofnb < cutoff`
   * does not hold or the cutoff exceeds half the X box length.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::Cuda if any CUDA
   * operation in the three phases fails.
   * @throws ApoCharmmError Propagates categorized built-in or subscribed-force
   * failures.
   *
   * @note The method does not implicitly rebuild the direct-space neighbor list
   * when `reset` is false.
   * @callergraph
   */
  virtual void calcForce(const Float4 *xyzq, const bool reset = false,
                         const bool calcEnergy = false,
                         const bool calcVirial = false);

  /**
   * @brief Subscribes an additional force and its CUDA resources.
   *
   * The manager retains shared ownership of `force`, `forceStream`,
   * `forceValues`, and `energyVirial`. A type-erased @ref ForceView is stored
   * at the same index as those resources and `forceTag`. Successful operation
   * therefore preserves the invariant that all six subscription vectors have
   * equal length and corresponding indices describe one force.
   *
   * Before initializing the candidate force or modifying any subscription
   * vector, the manager validates its current PBC value, all existing
   * subscriptions, and the candidate force's compatibility with that PBC.
   *
   * If the manager is already initialized, `force->initialize()` is called with
   * the current PSF atom count and box only after compatibility validation
   * succeeds and before any manager subscription vector is modified.
   *
   * @tparam ForceType Concrete force type satisfying the `ForceView` interface.
   * @param[in] force Shared owner of the non-null force. The exact object
   * address must not already be subscribed.
   * @param[in] forceTag Non-empty diagnostic and energy-print label. Tags are
   * not required to be unique.
   * @param[in] forceStream Shared owner of the non-null CUDA stream holder used
   * by this force.
   * @param[in] forceValues Shared owner of non-null fixed-point device force
   * storage corresponding to `force`.
   * @param[in] energyVirial Shared owner of non-null energy and virial storage
   * corresponding to `force`.
   *
   * @post On success, the manager owns one shared reference to every supplied
   * object and includes the force in box propagation, clearing, force
   * evaluation, force aggregation, energy aggregation, and eligible virial
   * aggregation.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::InvalidArgument if any shared pointer is null,
   * `forceTag` is empty, the same force object is already subscribed, the
   * manager's current PBC is invalid, or the candidate force does not support
   * the current PBC.
   * @throws ApoCharmmError Propagates a categorized error from
   * `ForceType::initialize()` when the manager is already initialized.
   * @throws std::bad_alloc If subscription-vector growth fails.
   *
   * @note Validation, allocation, or candidate-initialization failure leaves
   * all subscription-vector sizes and existing entries unchanged. Capacity
   * growth and the tag copy complete before candidate initialization. The final
   * registration uses nonthrowing element construction in reserved storage.
   * Candidate initialization retains its own failure guarantees.
   * @warning The supplied stream, force storage, and energy-virial object must
   * belong to `force`; the manager does not verify this relationship.
   */
  template <typename ForceType>
  void subscribe(std::shared_ptr<ForceType> force, const std::string &forceTag,
                 std::shared_ptr<cudaStream_t> forceStream,
                 std::shared_ptr<Force<long long int>> forceValues,
                 std::shared_ptr<CudaEnergyVirial> energyVirial) {
    APOCHARMM_REQUIRE(force != nullptr, ApoCharmmErrorCode::InvalidArgument,
                      "Subscribed force must not be null");

    APOCHARMM_REQUIRE(!forceTag.empty(), ApoCharmmErrorCode::InvalidArgument,
                      "Force tag must not be empty");

    APOCHARMM_REQUIRE(forceStream != nullptr,
                      ApoCharmmErrorCode::InvalidArgument,
                      "Subscribed force stream must not be null");

    APOCHARMM_REQUIRE(forceValues != nullptr,
                      ApoCharmmErrorCode::InvalidArgument,
                      "Subscribed force storage must not be null");

    APOCHARMM_REQUIRE(energyVirial != nullptr,
                      ApoCharmmErrorCode::InvalidArgument,
                      "Subscribed energy-virial storage must not be null");

    for (const std::shared_ptr<void> &subscribedForce : m_ForcePtrs) {
      APOCHARMM_REQUIRE(subscribedForce.get() !=
                            static_cast<void *>(force.get()),
                        ApoCharmmErrorCode::InvalidArgument,
                        "Force is already subscribed to this ForceManager");
    }

    ForceView forceView(force.get());

    this->checkPBCCompatibility(m_Pbc);

    APOCHARMM_REQUIRE(
        forceView.supportsPBC(m_Pbc), ApoCharmmErrorCode::InvalidArgument,
        "Subscribed force does not support periodic boundary condition value " +
            std::to_string(static_cast<int>(m_Pbc)));

    // JEG261022: Prepare every potentially allocating registration operation
    // before initializing the candidate or changing any subscription-vector
    // size.
    std::string registeredTag(forceTag);
    const std::size_t requiredSize = m_ForceViews.size() + 1;
    m_ForcePtrs.reserve(requiredSize);
    m_ForceViews.reserve(requiredSize);
    m_ForceTags.reserve(requiredSize);
    m_ForceStreams.reserve(requiredSize);
    m_ForceValues.reserve(requiredSize);
    m_EnergyVirials.reserve(requiredSize);

    if (m_IsInitialized == true) {
      this->makeDeviceCurrent();
      force->initialize(m_Psf->getNumAtoms(), m_BoxDimensions);
    }

    m_ForcePtrs.push_back(static_cast<std::shared_ptr<void>>(force));
    m_ForceViews.push_back(forceView);
    m_ForceTags.push_back(std::move(registeredTag));
    m_ForceStreams.push_back(forceStream);
    m_ForceValues.push_back(forceValues);
    m_EnergyVirials.push_back(energyVirial);

    return;
  }

  /**
   * @brief Unsubscribes a force by object identity.
   *
   * The first subscription whose retained object address equals `force.get()`
   * is removed from every parallel subscription vector. The manager releases
   * its shared references but does not clear or deinitialize the force.
   *
   * @tparam ForceType Concrete force type previously passed to `subscribe()`.
   * @param[in] force Shared owner identifying the subscribed object.
   *
   * @post On success, the force no longer participates in manager operations.
   * The force and its resources remain alive while any external shared owners
   * remain.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::InvalidArgument if `force` is null or its object
   * address is not subscribed.
   *
   * @note A validation failure leaves all subscription vectors unchanged.
   */
  template <typename ForceType>
  void unsubscribe(std::shared_ptr<ForceType> force) {
    APOCHARMM_REQUIRE(force != nullptr, ApoCharmmErrorCode::InvalidArgument,
                      "Subscribed force must not be null");

    for (std::size_t i = 0; i < m_ForceViews.size(); i++) {
      if (static_cast<void *>(force.get()) ==
          static_cast<void *>(m_ForcePtrs[i].get())) {
        m_ForcePtrs.erase(m_ForcePtrs.begin() + i);
        m_ForceViews.erase(m_ForceViews.begin() + i);
        m_ForceTags.erase(m_ForceTags.begin() + i);
        m_ForceStreams.erase(m_ForceStreams.begin() + i);
        m_ForceValues.erase(m_ForceValues.begin() + i);
        m_EnergyVirials.erase(m_EnergyVirials.begin() + i);
        return;
      }
    }

    APOCHARMM_THROW(ApoCharmmErrorCode::InvalidArgument,
                    "Force is not subscribed to this ForceManager");
  }

  /**
   * @brief Unsubscribes the first force with a matching tag.
   *
   * Tags are not required to be unique. When multiple subscriptions use the
   * same tag, only the lowest-index match is removed.
   *
   * @param[in] forceTag Non-empty tag to find.
   *
   * @post On success, the matched force and corresponding resource entries are
   * removed from every parallel subscription vector.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::InvalidArgument if `forceTag` is empty or no
   * subscription has that tag.
   *
   * @note A validation or lookup failure leaves all subscription vectors
   * unchanged.
   */
  void unsubscribe(const std::string &forceTag) {
    APOCHARMM_REQUIRE(!forceTag.empty(), ApoCharmmErrorCode::InvalidArgument,
                      "Force tag must not be empty");

    for (std::size_t i = 0; i < m_ForceTags.size(); i++) {
      if (m_ForceTags[i] == forceTag) {
        m_ForcePtrs.erase(m_ForcePtrs.begin() + i);
        m_ForceViews.erase(m_ForceViews.begin() + i);
        m_ForceTags.erase(m_ForceTags.begin() + i);
        m_ForceStreams.erase(m_ForceStreams.begin() + i);
        m_ForceValues.erase(m_ForceValues.begin() + i);
        m_EnergyVirials.erase(m_EnergyVirials.begin() + i);
        return;
      }
    }

    APOCHARMM_THROW(ApoCharmmErrorCode::InvalidArgument,
                    "Force tag is not subscribed to this ForceManager");
  }

  /**
   * @brief Rejects child-energy evaluation in the base manager.
   *
   * Derived composite managers override this extension point.
   *
   * @param[in] xyzq Proposed device coordinate-charge array.
   *
   * @return The base implementation never returns successfully.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::InvalidArgument if `xyzq` is null.
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::Runtime for every
   * non-null `xyzq`, because the base manager does not support child
   * evaluation.
   */
  virtual CudaContainer<double>
  computeAllChildrenPotentialEnergy(const Float4 *xyzq);

protected:
  /**
   * @brief Builds GPU SHAKE records from PSF bonds and parameter data.
   *
   * Hydrogen-containing bonds are grouped by heavy atom, except the currently
   * excluded `OT`-`HT` and hydrogen-hydrogen cases. Each selected group creates
   * one `Int4` atom record and one `Float4` parameter record as documented by
   * the public SHAKE accessors. The generated vectors are assigned to
   * `m_ShakeAtoms` and `m_ShakeParams`, which copies their contents into the
   * corresponding CUDA containers.
   *
   * @pre `m_Psf` and `m_Prm` are non-null and describe compatible atom,
   * topology, mass, atom-type, and bond-parameter data.
   * @post SHAKE containers contain one record per selected heavy-atom group.
   * @throws ApoCharmmError Propagates categorized PSF, parameter, container, or
   * CUDA failures.
   * @throws std::bad_alloc If grouping or record allocation fails.
   *
   * @warning The current implementation assumes at most three selected
   * hydrogens per heavy atom and non-empty atom-type strings.
   */
  void initializeHolonomicConstraintsVariables(void);

  /**
   * @brief Computes automatic even PME FFT grid dimensions.
   *
   * Each result is the largest even integer not greater than the corresponding
   * box length after truncation to `int`, with a minimum value of `2`. A
   * warning is written to `std::cout` when a minimum is applied.
   *
   * @return A new three-element `{nfftx, nffty, nfftz}` vector of dimensionless
   * grid sizes.
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::InvalidArgument if the stored box vector is not
   * exactly three finite positive values.
   * @throws std::bad_alloc If return-vector allocation fails.
   */
  std::vector<int> computeFFTGridSize(void);

  /**
   * @brief Validates an orthorhombic box-dimension vector.
   *
   * @param[in] boxDimensions Vector that must contain exactly three finite
   * positive values in angstroms.
   *
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::InvalidArgument if the length is not three or any
   * value is non-finite or not positive.
   */
  void checkBoxDimensions(const std::vector<double> &boxDimensions);

private:
  // CharmmContext stores the PSF, the parameters, the box, and the periodic
  // boundary condition through the apply methods below.
  friend class CharmmContext;

  /**
   * @brief Returns the context that holds this manager.
   *
   * @return The backlink's context when it is alive and its manager is this
   * one, otherwise an empty pointer.
   */
  std::shared_ptr<CharmmContext> lockAttachedContext(void) const;

  /**
   * @brief Stores a PSF without telling the context.
   *
   * The initialized flag is cleared. @ref CharmmContext calls this method, and
   * setPsf() does when the manager has no backlink.
   *
   * @param[in] psf Shared owner of a non-null PSF.
   */
  void applyPsf(std::shared_ptr<CharmmPSF> psf);

  /**
   * @brief Stores a parameter set without telling the context.
   *
   * An initialized manager marks its bonded and direct-space backends for
   * rebuilding. @ref CharmmContext calls this method, and setPrm() does when
   * the manager has no backlink.
   *
   * @param[in] prm Shared owner of a non-null parameter set.
   */
  void applyPrm(std::shared_ptr<CharmmParameters> prm);

  /**
   * @brief Stores box dimensions that a caller set, without telling the
   * context.
   *
   * The constructed built-in and subscribed forces receive the box, an FFT
   * grid that was never set is recomputed for it, and the images are marked
   * for centering. The callers check the values first: @ref CharmmContext, and
   * setBoxDimensions() when the manager has no backlink.
   *
   * @param[in] boxDimensions Three finite positive lengths in angstroms.
   */
  void applyBoxDimensions(const std::vector<double> &boxDimensions);

  /**
   * @brief Stores box dimensions and hands them to the forces.
   *
   * applyBoxDimensions() calls this method for a box that a caller sets, and
   * the integrators reach it through @ref CharmmContext for a box that they
   * changed. The constructed built-in and subscribed forces receive the box.
   * The FFT grid stays and the images are not marked here, so a
   * constant-pressure run keeps its grid, a restart load keeps the grid of the
   * context, and the integrators center the images on their own schedule.
   * When the manager is initialized and the nonbonded distances do not fit the
   * box, the direct-space force is marked for rebuilding, and the next force
   * calculation reports the cutoff.
   *
   * @param[in] boxDimensions Three finite positive lengths in angstroms.
   */
  void updateBoxDimensions(const std::vector<double> &boxDimensions);

  /**
   * @brief Stores a periodic boundary condition without telling the context.
   *
   * The value is first checked against every subscribed force. A change
   * marks the images for centering and, on an initialized manager, the
   * reciprocal and direct backends for rebuilding. The manager also records
   * that a condition was set, so that it goes to a manager that replaces this
   * one. @ref CharmmContext calls this method, and
   * setPeriodicBoundaryCondition() does when the manager has no backlink.
   *
   * @param[in] pbc @ref PBC::P1 or @ref PBC::P21.
   *
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::InvalidArgument
   * if `pbc` is not a named enumerator or a subscribed force does not support
   * it. The manager is then unchanged.
   */
  void applyPeriodicBoundaryCondition(const PBC pbc);

  /**
   * @brief Validates a PBC value against every current subscription.
   *
   * @param[in] pbc Proposed or current periodic-boundary value.
   *
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::InvalidArgument
   * if `pbc` is not @ref PBC::P1 or @ref PBC::P21, or
   * if any subscribed force does not support it.
   *
   * @note This operation does not modify manager or force state.
   */
  void checkPBCCompatibility(const PBC pbc) const;

  /**
   * @brief Requires `ctonnb < ctofnb < cutoff`.
   *
   * CHARMM switching starts at CTONNB and ends at CTOFNB, and the pair list
   * must reach beyond CTOFNB.
   *
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::InvalidArgument
   * if the stored distances are not strictly increasing.
   *
   * @note This operation does not modify manager state.
   */
  void checkSwitchingDistances(void) const;

  /**
   * @brief Reports whether the direct-space force can be built.
   *
   * @return `true` when `ctonnb < ctofnb < cutoff` holds and the cutoff does
   * not exceed half the X box length.
   */
  bool hasUsableNonbondedDistances(void) const;

  /**
   * @brief Recomputes an FFT grid that was never set.
   *
   * A grid that setFFTGrid() set stays. Otherwise the grid is computed from
   * the stored box, and an initialized manager whose grid changed marks its
   * reciprocal-space force for rebuilding.
   */
  void refreshAutomaticFFTGrid(void);

  /**
   * @brief Constructs or reconstructs the bonded-force backend.
   *
   * The manager-owned CUDA stream, force storage, and energy-virial registry
   * must already exist and remain unchanged.
   */
  void rebuildBondedForce(void);

  /**
   * @brief Constructs or reconstructs the reciprocal-space backend.
   *
   * The manager-owned CUDA stream, force storage, and energy-virial registry
   * must already exist and remain unchanged.
   */
  void rebuildReciprocalForce(void);

  /**
   * @brief Constructs or reconstructs the direct-space backend.
   *
   * The manager-owned CUDA stream and force storage must already exist and
   * remain unchanged. The first construction adds the backend's energy terms
   * to the energy-virial registry and clears its storage, which the new terms
   * move to a new buffer.
   */
  void rebuildDirectForce(void);

  /**
   * @brief Reconstructs every dirty built-in backend before force evaluation.
   *
   * When the direct backend is reconstructed, its neighbor list is also built
   * from `xyzq` before this function returns.
   *
   * @param[in] xyzq Current device-resident coordinate-charge array.
   *
   * @throws ApoCharmmError With code @ref ApoCharmmErrorCode::InvalidArgument
   * if the direct backend is dirty and `xyzq` is null, the switching
   * distances do not satisfy `ctonnb < ctofnb < cutoff`, or the cutoff
   * exceeds half the X box length. The manager then keeps its previous
   * backends and dirty flags.
   */
  void rebuildDirtyForces(const Float4 *xyzq);

  /**
   * @brief Requires successful manager initialization.
   *
   * @throws ApoCharmmError With code
   * @ref ApoCharmmErrorCode::NotInitialized if `m_IsInitialized` is false.
   */
  void checkInitialized(void) const;

  /**
   * @brief Releases all manager-owned GPU state.
   *
   * The three backends and the force arrays are destroyed, the energy and
   * virial buffers and the device copies of the SHAKE, potential-energy, and
   * virial containers are freed, and the CUDA streams and the cached clear
   * graph are destroyed. Every step is non-throwing and discards CUDA errors.
   * Subscribed forces keep their own GPU state.
   *
   * @post Native stream members are empty, cached graph handles are null, and
   * the manager records no GPU.
   */
  void dealloc(void) noexcept;

protected:
  /**
   * Non-owning backlink to the associated context. The context is never kept
   * alive solely by its force manager.
   */
  std::weak_ptr<CharmmContext> m_Context;

  /** Shared owner of the topology and atom metadata used by initialization. */
  std::shared_ptr<CharmmPSF> m_Psf;

  /** Shared owner of the force-field parameter set used by initialization. */
  std::shared_ptr<CharmmParameters> m_Prm;

  /**
   * Successful-initialization flag. It changes to `true` only at the final
   * statement of `initialize()`. `initialize()` clears it once its checks pass,
   * adoptCurrentDevice() clears it, and selected collaborator setters clear it
   * without deallocating existing resources.
   */
  bool m_IsInitialized;

  /**
   * GPU that the latest `initialize()` ran on, or `-1` while the manager has no
   * GPU state.
   */
  int m_Device;

  /** Whether the bonded-force backend must be reconstructed before use. */
  bool m_BondedForceDirty;

  /** Whether the reciprocal-space backend must be reconstructed before use. */
  bool m_ReciprocalForceDirty;

  /** Whether the direct-space backend must be reconstructed before use. */
  bool m_DirectForceDirty;

  /**
   * Whether the neighbor list may not match the system. The flag is set at
   * construction, by an initialization, by a box that a caller sets, by a
   * changed periodic boundary condition, and by the context when coordinates
   * are set, when it takes this manager, or when an integrator loaded a
   * restart file. The context then centers the images and rebuilds the
   * neighbor list before its next force calculation, and clears the flag.
   */
  bool m_ImagesStale;

  /**
   * Host/device mirrored SHAKE atom groups. Each `Int4` stores one heavy atom
   * and up to three hydrogen atom indices.
   */
  CudaContainer<Int4> m_ShakeAtoms;

  /**
   * Host/device mirrored solver parameters corresponding one-to-one with
   * `m_ShakeAtoms`.
   */
  CudaContainer<Float4> m_ShakeParams;

  // TODO : these should not be directly here

  /**
   * Built-in energy and virial registries. Their device values are written on
   * separate component streams, while host values are updated only by explicit
   * copies.
   */
  CudaEnergyVirial m_BondedEnergyVirial;
  CudaEnergyVirial m_ReciprocalEnergyVirial;
  CudaEnergyVirial m_DirectEnergyVirial;

  /**
   * Host allocations containing the bonded, reciprocal, and direct CUDA stream
   * handles. `ForceManager` owns and explicitly destroys the underlying CUDA
   * streams.
   */
  std::shared_ptr<cudaStream_t> m_BondedStream;
  std::shared_ptr<cudaStream_t> m_ReciprocalStream;
  std::shared_ptr<cudaStream_t> m_DirectStream;

  /**
   * Host allocation containing the CUDA stream used for force clearing,
   * aggregation, and total-energy kernels.
   */
  std::shared_ptr<cudaStream_t> m_ForceManagerStream;

  /**
   * Device-resident fixed-point force arrays for the three built-in force
   * components. Each uses X/Y/Z structure-of-arrays layout and
   * `Force<long long int>` scaling.
   */
  std::shared_ptr<Force<long long int>> m_BondedForceValues;
  std::shared_ptr<Force<long long int>> m_ReciprocalForceValues;
  std::shared_ptr<Force<long long int>> m_DirectForceValues;

  /**
   * Device-resident double-precision aggregate force array. The exact
   * force-versus-energy-gradient sign convention requires separate
   * clarification; the current integration paths consume this object as the
   * manager's force output.
   */
  std::shared_ptr<Force<double>> m_TotalForceValues;

  /**
   * Double-precision `[x, y, z]` orthorhombic box lengths in angstroms.
   */
  std::vector<double> m_BoxDimensions;

  // Long range and PME options

  /** Ewald splitting parameter in inverse angstroms; default `0.34`. */
  float m_Kappa;

  /**
   * Direct-space pair-list cutoff in angstroms, corresponding to CHARMM CUTNB;
   * default `14.0`.
   */
  float m_Cutoff;

  /**
   * Switching onset in angstroms, corresponding to CHARMM CTONNB and passed to
   * the direct backend as `ron`; default `10.0`.
   */
  float m_Ctonnb;

  /**
   * Switching cutoff in angstroms, corresponding to CHARMM CTOFNB and passed to
   * the direct backend as `roff`; default `12.0`.
   */
  float m_Ctofnb;

  /**
   * Dimensionless PME FFT dimensions, `-1` until a box or a grid is set.
   */
  int m_NfftX;
  int m_NfftY;
  int m_NfftZ;
  /**
   * Whether setFFTGrid() set the grid. A grid that it never set follows the
   * box that a caller sets, and only a grid that it set goes to a manager that
   * replaces this one.
   */
  bool m_HasFFTGrid;

  /** Dimensionless PME interpolation spline order, 4, 6, or 8. */
  int m_PmeSplineOrder;

  /** Periodic-boundary mode, @ref PBC::P1 by default. */
  PBC m_Pbc;
  /**
   * Whether a periodic boundary condition was ever set. Only a condition that
   * was set goes to a manager that replaces this one.
   */
  bool m_HasPbc;

  /**
   * Whether setKappa(), setCutoff(), setCtonnb(), setCtofnb(),
   * setPmeSplineOrder(), and setVdwType() were ever called, also with the
   * value that the manager already had. Only a setting that was set goes to a
   * manager that replaces this one.
   */
  bool m_HasKappa;
  bool m_HasCutoff;
  bool m_HasCtonnb;
  bool m_HasCtofnb;
  bool m_HasPmeSplineOrder;
  bool m_HasVdwType;

  /**
   * Manager-owned built-in CUDA backend objects. They are null before
   * initialization and are replaced by `initialize()`. The direct-space
   * backend stays null until the nonbonded distances fit.
   */
  std::unique_ptr<CudaBondedForce<long long int, float>> m_BondedForcePtr;
  std::unique_ptr<CudaPMEReciprocalForce> m_ReciprocalForcePtr;
  std::unique_ptr<CudaPMEDirectForce<long long int, float>> m_DirectForcePtr;

  /**
   * One-element aggregate potential-energy storage in kilocalories per mole.
   */
  CudaContainer<double> m_TotalPotentialEnergy;

  /**
   * Nine-element virial work arrays for built-in, subscribed, and aggregate
   * contributions. The arrays maintain host and device storage.
   */
  CudaContainer<double> m_BondedVirial;
  CudaContainer<double> m_ReciprocalVirial;
  CudaContainer<double> m_DirectVirial;
  CudaContainer<double> m_SubscribedForceVirial;
  CudaContainer<double> m_TotalVirial;

  /**
   * Cached CUDA graph used to clear the three built-in fixed-point force
   * arrays. `m_ClearGraphCreated` is the lifecycle discriminator for the graph
   * and executable handles.
   */
  bool m_ClearGraphCreated;
  cudaGraph_t m_ClearGraph;
  cudaGraphExec_t m_ClearGraphInstance;

  /**
   * Parallel subscription state. For every valid index:
   *
   * - `m_ForcePtrs` owns the concrete force;
   * - `m_ForceViews` dispatches to that force;
   * - `m_ForceTags` stores its label;
   * - `m_ForceStreams` owns its stream holder;
   * - `m_ForceValues` owns its fixed-point force storage; and
   * - `m_EnergyVirials` owns its energy and virial storage.
   *
   * Successful subscription and unsubscription require all vectors to have
   * equal length.
   */
  std::vector<std::shared_ptr<void>> m_ForcePtrs;
  std::vector<ForceView> m_ForceViews;
  std::vector<std::string> m_ForceTags;
  std::vector<std::shared_ptr<cudaStream_t>> m_ForceStreams;
  std::vector<std::shared_ptr<Force<long long int>>> m_ForceValues;
  std::vector<std::shared_ptr<CudaEnergyVirial>> m_EnergyVirials;

  /**
   * Legacy direct-space computation-selection flag used by specialized manager
   * implementations. The base constructor initializes it to `true`.
   */
  bool m_ComputeDirectSpaceForces;

  /** Native van der Waals model code; default `VDW_VFSW`. */
  int m_VdwType;

  /**
   * Child-manager storage used by derived composite implementations. The base
   * manager leaves it empty and reports `isComposite() == false`.
   */
  std::vector<std::shared_ptr<ForceManager>> m_Children;

  /**
   * Selects standard and subscribed energy output to `std::cout` during an
   * energy-producing force calculation.
   */
  bool m_PrintEnergyDecomposition;
};
