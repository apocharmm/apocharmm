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

#include "AtomSelection.h"
#include "CharmmPSF.h"
#include "CharmmParameters.h"
#include "Coordinates.h"
#include "Crystal.h"
#include "CudaContainer.h"
#include "Force.h"
#include "ForceManager.h"
#include "PBC.h"
#include "cuda_utils.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <vector>

// Forward declaration
class CudaIntegrator;

/**
 * @brief Represents mutable molecular state used by apoCHARMM force
 * calculations.
 *
 * A context stores coordinates, charges, velocities, inverse masses,
 * thermodynamic bookkeeping, the crystal type, and force-evaluation output.
 * Every context has a @ref ForceManager from construction and shares its
 * ownership. The PSF, the parameter set, the box, and the periodic boundary
 * condition are stored once, in that manager: the context's getters read them
 * there, and its setters do the context's part and store the value in the
 * manager.
 *
 * Coordinates and charges are maintained as both single-precision and
 * double-precision @ref CudaContainer mirrors. Velocities and inverse masses
 * are maintained in a double-precision `Double4` container. Host and device
 * storage are coherent only after the explicit transfers performed by the
 * documented mutators or by a caller using the mutable container accessors.
 *
 * Each context runs on one GPU. Its constructors take the visible GPU with the
 * fewest live contexts from the @ref DeviceRegistry (on a tie, the calling
 * thread's current GPU, else the lowest index), make it current, and print a
 * two-line report of it. Once contexts occupy two or more GPUs, those GPUs
 * wait for work by sleeping (blocking sync) instead of spinning. The
 * destructor gives the GPU slot back. Every method that does CUDA work first
 * makes the context's GPU current with makeDeviceCurrent(), and the force
 * manager, integrators, and minimizers attached to the context run on it.
 *
 * The force manager stores only a weak backlink to the context, through which
 * the manager's own setters for those four values run the context's setters.
 * Construct a context through `std::make_shared<CharmmContext>`, so that the
 * backlink can be stored. A manager without it stores a value itself, and the
 * next setter of the context does the context's part.
 *
 * The class performs no internal locking. Concurrent access requires external
 * synchronization whenever any participating operation can mutate the context,
 * an attached collaborator, a returned container, or device storage.
 *
 * A context cannot be copied or assigned, because it owns its GPU slot, the
 * arrays on that GPU, and a force manager that serves it alone. No implicit
 * move operations are generated because the copy operations are explicitly
 * declared.
 *
 * @warning Operations that update host state and then perform CUDA work are not
 * transactional. A CUDA or backend failure can leave already-applied host-side
 * changes observable.
 *
 * @see charmm_context
 */
class CharmmContext : public std::enable_shared_from_this<CharmmContext> {
public:
  /**
   * @brief Constructs an incomplete context with an empty ForceManager.
   *
   * The context creates a new, unconfigured @ref ForceManager, so a context
   * always has one. The atom count and degree-of-freedom count are initialized
   * to `-1`, the box is unset, the crystal type is `CRYSTAL::UNSET`, the stored
   * random seed is zero, and coordinate, charge, velocity, and inverse-mass
   * storage is empty. The constructor takes a GPU for the context, makes it
   * current, and prints which one (see the class description).
   *
   * Holonomic constraints are enabled, as in the PSF/parameter and
   * ForceManager constructors. Once the force manager is initialized, the
   * degree-of-freedom count subtracts them, and integrators and minimizers
   * apply them. To run without them, call `useHolonomicConstraints(false)`,
   * at any point before the run.
   *
   * @post The context cannot perform force calculations until a PSF,
   * parameters, a valid box, and coordinates have been supplied.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if no GPU is
   * visible or a CUDA call that takes or reports the GPU fails.
   */
  CharmmContext(void);

  /**
   * @brief Constructs a context from a PSF and CHARMM parameters.
   *
   * The context gives both arguments to its new `ForceManager`, which retains
   * shared ownership of them, copies atom charges, masses, fixed atoms, and
   * groups from the PSF, enables holonomic constraints, and selects a seed
   * with `std::random_device`. The force manager remains uninitialized until a
   * valid three-dimensional box is also available. The context takes a GPU
   * first, like the default constructor.
   *
   * @param[in] psf Shared PSF owner. The pointer must be non-null and is
   * retained by the context's force manager.
   * @param[in] prm Shared parameter-set owner. The pointer must be non-null and
   * is retained by the context's force manager.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * either pointer is null or imported state violates a native validation rule.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if no GPU is
   * visible, or taking the GPU, storage allocation, or a required transfer
   * fails.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` if native
   * topology or parameter preparation fails.
   */
  CharmmContext(std::shared_ptr<CharmmPSF> psf,
                std::shared_ptr<CharmmParameters> prm);

  /**
   * @brief Constructs a context from an existing ForceManager.
   *
   * The context retains shared ownership of `fm`, which replaces the empty
   * manager of the default constructor, and imports the charges, masses,
   * fixed atoms, and groups of any PSF that the manager stores. The
   * parameters, the periodic boundary condition, and the box stay in the
   * manager, where the context reads them. Holonomic constraints are enabled,
   * as in the default and PSF/parameter constructors. When the manager's state
   * is complete, construction initializes the manager if needed and computes
   * the constrained degree-of-freedom count. The context takes a GPU first,
   * like the default constructor. A manager initialized on another GPU moves
   * to it (see setForceManager()).
   *
   * An incomplete force manager is accepted. Operations requiring initialized
   * force storage continue to report a not-initialized error until the missing
   * state is supplied.
   *
   * @param[in] fm Shared force-manager owner. The pointer must be non-null and
   * is retained by the context.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `fm` is null, serves another live context, or imported configuration is
   * invalid.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if no GPU is
   * visible, or taking the GPU or force-manager initialization fails in CUDA.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` if native
   * force-manager initialization fails for another verified runtime condition.
   */
  CharmmContext(std::shared_ptr<ForceManager> fm);

  /**
   * @brief Destroys context-owned storage and releases shared collaborators.
   *
   * The context's GPU slot is given back to the @ref DeviceRegistry.
   * Destruction is non-throwing. Cleanup failures from nested CUDA-owning
   * objects are not propagated from this destructor.
   */
  ~CharmmContext(void) noexcept;

  /**
   * @brief Copy construction is deleted: a context owns its GPU slot, the
   * arrays on that GPU, and a force manager that serves it alone.
   */
  CharmmContext(const CharmmContext &other) = delete;

  /**
   * @brief Copy assignment is deleted: a context owns its GPU slot and the
   * arrays on that GPU.
   */
  CharmmContext &operator=(const CharmmContext &other) = delete;

public: // Setters
  /**
   * @brief Sets the CHARMM parameter set used by the context.
   *
   * The context stores `prm` in its force manager, which retains shared
   * ownership of it. Supplying the final missing piece of a complete
   * configuration initializes the force manager.
   *
   * @param[in] prm Shared parameter-set owner. The pointer must be non-null and
   * is retained.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if `prm` is null or the completed
   * force configuration is invalid.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if triggered
   * force-manager initialization encounters a CUDA failure.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` if triggered
   * parameter or force initialization fails for another runtime condition.
   *
   * @warning The operation is not transactional when it triggers force-manager
   * initialization.
   */
  void setPrm(std::shared_ptr<CharmmParameters> prm);

  /**
   * @brief Sets the molecular PSF and imports its atom data.
   *
   * The context sets the atom count, copies charges in elementary-charge
   * units, copies masses in atomic mass units, replaces the fixed atoms with
   * the PSF's fixed-atom flags (see @ref setFixedAtoms), copies the PSF's
   * groups to the device (see @ref getGroups), and stores the PSF in its force
   * manager, which retains shared ownership of it. A manager that was
   * initialized is initialized again. Changing from one positive atom count to
   * a different positive atom count is rejected.
   *
   * Resizing atom storage invalidates previously borrowed element references,
   * iterators, and device pointers from the coordinate/charge and
   * velocity/inverse-mass containers.
   *
   * @param[in] psf Shared PSF owner. The pointer must be non-null and is
   * retained.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `psf` is null or its atom count differs from the context's established
   * positive atom count.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if resizing,
   * copying, or triggered force-manager initialization fails in CUDA.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` if PSF or
   * force initialization fails for another runtime condition.
   *
   * @warning A failure after resizing or copying atom state does not roll the
   * context back to its previous state.
   */
  void setPsf(std::shared_ptr<CharmmPSF> psf);

  /**
   * @brief Sets the ForceManager associated with the context.
   *
   * The context retains shared ownership of `fm`, which replaces the manager
   * it had. The PSF, the parameters, and the box of the replaced manager take
   * precedence and are stored in `fm`. So is its periodic boundary condition,
   * when one was ever set on it, through the context or directly, and so is
   * each nonbonded setting that was ever set on it (kappa, the cutoff, the
   * switching distances, the FFT grid, the spline order, and the van der
   * Waals model), also over a value that `fm` was given itself. A value that
   * the replaced manager does not have, or a setting that was never set on
   * it, stays as `fm` has it, and the context then imports the atom data of
   * the PSF in `fm`. A setting made through the context therefore ends the
   * same whether it was made before or after this call. A complete
   * uninitialized manager is initialized automatically, and the images are
   * marked for centering.
   *
   * When the context is owned by `std::shared_ptr`, the manager receives a weak
   * backlink to the context. No ownership cycle is created.
   *
   * A manager initialized on another GPU releases its GPU state and that of
   * its subscribed forces (see ForceManager::adoptCurrentDevice()) and is
   * initialized again on the context's GPU. A manager serves one context, so
   * one that still has a backlink to another live context is rejected, and
   * the manager this one replaces loses its backlink. A constructor cannot
   * store the backlink, because `weak_from_this()` is empty during
   * construction: the next call of a setter that reconciles the context with
   * its manager (setPrm(), setPsf(), setForceManager(), setBoxDimensions(),
   * setPeriodicBoundaryCondition(), setCoordinates(), or
   * setCoordinatesCharges()) stores it, as do getForceManager() and
   * linkBackForceManager(), which the C ABI create functions call right after
   * construction.
   *
   * @param[in] fm Shared force-manager owner. The pointer must be non-null and
   * is retained.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `fm` is null, is attached to another live context, or synchronized
   * configuration is invalid.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if
   * synchronization or initialization encounters a CUDA failure.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` if native
   * force initialization fails for another runtime condition.
   *
   * @post If a periodic boundary condition was set on the replaced manager
   * and a force subscribed to `fm` does not support it, the call fails before
   * the context replaces its manager.
   * @warning Replacing the manager can invalidate force, energy, virial,
   * constraint, and stride references obtained from the previous manager.
   */
  void setForceManager(std::shared_ptr<ForceManager> fm);

  /**
   * @brief Sets the atom count and sizes per-atom state storage.
   *
   * `numAtoms` must be positive. When a size changes, the single-precision and
   * double-precision coordinate/charge arrays and the
   * velocity/inverse-mass array are resized to `numAtoms` and initialized to
   * zero. A coordinate-size change clears the internal
   * coordinates-present flag.
   *
   * This function does not import charges, masses, coordinates, or velocities.
   *
   * @param[in] numAtoms Number of atoms. The value is dimensionless and must be
   * greater than zero.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if `numAtoms` is not positive.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if CUDA storage
   * resizing or initialization fails.
   *
   * @post Every per-atom container has active length `numAtoms`.
   * @warning A reallocation invalidates borrowed device pointers and element
   * references into the resized containers.
   */
  void setNumAtoms(const int numAtoms);

  /**
   * @brief Sets coordinates and charges from `Double4` records.
   *
   * The vector must contain exactly one record per atom. Components `x`, `y`,
   * and `z` are Cartesian coordinates in angstroms, and component `w` is
   * charge in elementary-charge units. Values are copied into double-precision
   * storage, converted to `Float4` for single-precision storage, and
   * transferred to both device mirrors.
   *
   * The coordinates are stored as given. The images are marked, and the next
   * force calculation centers them and rebuilds the neighbor list, so
   * coordinates that are read back before it are the ones that were set.
   *
   * @param[in] coordinatesCharges Contiguous host records in atom order. The
   * input is borrowed for the call and is not retained.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the atom count is not positive.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if the record count differs from the
   * context atom count or an initialized non-composite force manager's count.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if a transfer
   * or a triggered initialization fails.
   *
   * @post On success, the host and device coordinate/charge mirrors represent
   * the supplied values.
   */
  void setCoordinatesCharges(const std::vector<Double4> &coordinatesCharges);

  /**
   * @brief Sets coordinates and charges from nested scalar rows.
   *
   * Every row must contain exactly four values in `[x, y, z, charge]` order.
   * Coordinates use angstroms and charges use elementary-charge units. The
   * nested input is converted to `Double4` records and then processed by the
   * primary coordinate/charge setter.
   *
   * @param[in] coordinatesCharges Host rows in atom order. The input is copied
   * and is not retained.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if any row does not contain exactly
   * four values or the number of rows does not match the atom count.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the atom count is not positive.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` for failures
   * propagated by the primary setter.
   */
  void setCoordinatesCharges(
      const std::vector<std::vector<double>> &coordinatesCharges);

  /**
   * @brief Sets coordinates and charges from a flat scalar array.
   *
   * The array is interpreted as `N` consecutive
   * `[x, y, z, charge]` records with stride four. Coordinates use angstroms and
   * charges use elementary-charge units.
   *
   * @param[in] coordinatesCharges Flat host array. Its length must be exactly
   * `4 * getNumAtoms()`. The input is copied and is not retained.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if the length is not a multiple of
   * four or the derived record count differs from the atom count.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the atom count is not positive.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` for failures
   * propagated by the primary setter.
   */
  void setCoordinatesCharges(const std::vector<double> &coordinatesCharges);

  /**
   * @brief Sets Cartesian coordinates while preserving stored charges.
   *
   * The vector must contain exactly one `Double3` per atom. Components are
   * Cartesian coordinates in angstroms. Coordinates are copied to the
   * double-precision array, converted for the single-precision array, and
   * transferred to both device mirrors.
   *
   * The coordinates are stored as given. The images are marked, and the next
   * force calculation centers them and rebuilds the neighbor list, so
   * coordinates that are read back before it are the ones that were set.
   *
   * @param[in] coordinates Contiguous host coordinates in atom order. The input
   * is borrowed for the call and is not retained.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the atom count is not positive.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if the coordinate count differs from
   * the atom count.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if a transfer
   * or a triggered initialization fails.
   */
  void setCoordinates(const std::vector<Double3> &coordinates);

  /**
   * @brief Sets Cartesian coordinates from nested scalar rows.
   *
   * Every row must contain exactly three values in `[x, y, z]` order and uses
   * angstroms. Existing charge components are preserved.
   *
   * @param[in] coordinates Host rows in atom order. The input is copied and is
   * not retained.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if a row does not contain exactly
   * three values or the number of rows differs from the atom count.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the atom count is not positive.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` for failures
   * propagated by the primary coordinate setter.
   */
  void setCoordinates(const std::vector<std::vector<double>> &coordinates);

  /**
   * @brief Sets Cartesian coordinates from a flat scalar array.
   *
   * The array is interpreted as `N` consecutive `[x, y, z]` records with
   * stride three and units of angstroms. Existing charge components are
   * preserved.
   *
   * @param[in] coordinates Flat host array. Its length must be exactly
   * `3 * getNumAtoms()`. The input is copied and is not retained.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if the length is not a multiple of
   * three or the derived record count differs from the atom count.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the atom count is not positive.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` for failures
   * propagated by the primary coordinate setter.
   */
  void setCoordinates(const std::vector<double> &coordinates);

  /**
   * @brief Sets coordinates from a Coordinates object.
   *
   * Double-precision coordinates are read from `crd` and copied into the
   * context. The context does not retain the supplied object. Existing charges
   * are preserved.
   *
   * @param[in] crd Shared owner of the coordinate object to read. The pointer
   * must be non-null and is borrowed only for this call.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if `crd` is null or its coordinate
   * count differs from the atom count.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the atom count is not positive.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` for failures
   * propagated by the primary coordinate setter.
   */
  void setCoordinates(const std::shared_ptr<Coordinates> crd);

  /**
   * @brief Sets per-atom charges while preserving coordinates.
   *
   * Charges are copied in atom order, converted to single precision for the
   * `Float4` mirror, and transferred to both device mirrors. Charge values use
   * elementary-charge units. This call does not rebuild the neighbor list.
   *
   * @param[in] charges One charge per atom. The input is borrowed for the call
   * and is not retained.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the atom count is not positive.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if `charges.size()` differs from the
   * atom count.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if either
   * host-to-device transfer fails.
   */
  void setCharges(const std::vector<double> &charges);

  /**
   * @brief Sets velocities and inverse masses from `Double4` records.
   *
   * The vector must contain one record per atom. Components `x`, `y`, and `z`
   * are velocity components in angstroms per AKMA time unit; component `w` is
   * inverse mass in reciprocal atomic mass units. Values are copied and
   * transferred to device storage.
   *
   * @param[in] velocitiesInverseMasses Host records in atom order. The input is
   * borrowed for the call and is not retained.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the atom count is not positive.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if the record count differs from the
   * atom count.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the
   * host-to-device transfer fails.
   */
  void setVelocitiesInverseMasses(
      const std::vector<Double4> &velocitiesInverseMasses);

  /**
   * @brief Sets velocities and inverse masses from nested scalar rows.
   *
   * Every row must contain `[vx, vy, vz, inverse_mass]`. Velocity components
   * use angstroms per AKMA time unit and inverse masses use reciprocal atomic
   * mass units.
   *
   * @param[in] velocitiesInverseMasses Host rows in atom order. The input is
   * copied and is not retained.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if a row does not contain exactly
   * four values or the row count differs from the atom count.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the atom count is not positive.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` for failures
   * propagated by the primary setter.
   */
  void setVelocitiesInverseMasses(
      const std::vector<std::vector<double>> &velocitiesInverseMasses);

  /**
   * @brief Sets velocities and inverse masses from a flat scalar array.
   *
   * The array is interpreted as `N` consecutive
   * `[vx, vy, vz, inverse_mass]` records with stride four.
   *
   * @param[in] velocitiesInverseMasses Flat host array with length exactly
   * `4 * getNumAtoms()`. The input is copied and is not retained.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if the length is not a multiple of
   * four or the derived record count differs from the atom count.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the atom count is not positive.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` for failures
   * propagated by the primary setter.
   */
  void setVelocitiesInverseMasses(
      const std::vector<double> &velocitiesInverseMasses);

  /**
   * @brief Sets velocity components while preserving inverse masses.
   *
   * The vector must contain one `Double3` per atom. Components use angstroms
   * per AKMA time unit. Values are copied to the host mirror and transferred to
   * the device.
   *
   * @param[in] velocities Host velocities in atom order. The input is borrowed
   * for the call and is not retained.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the atom count is not positive.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if the velocity count differs from
   * the atom count.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the
   * host-to-device transfer fails.
   */
  void setVelocities(const std::vector<Double3> &velocities);

  /**
   * @brief Sets velocities from nested scalar rows.
   *
   * Every row must contain `[vx, vy, vz]` in angstroms per AKMA time unit.
   * Existing inverse masses are preserved.
   *
   * @param[in] velocities Host rows in atom order. The input is copied and is
   * not retained.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if a row does not contain exactly
   * three values or the row count differs from the atom count.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the atom count is not positive.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` for failures
   * propagated by the primary velocity setter.
   */
  void setVelocities(const std::vector<std::vector<double>> &velocities);

  /**
   * @brief Sets velocities from a flat scalar array.
   *
   * The array is interpreted as `N` consecutive `[vx, vy, vz]` records with
   * stride three and units of angstroms per AKMA time unit. Existing inverse
   * masses are preserved.
   *
   * @param[in] velocities Flat host array with length exactly
   * `3 * getNumAtoms()`. The input is copied and is not retained.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if the length is not a multiple of
   * three or the derived record count differs from the atom count.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the atom count is not positive.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` for failures
   * propagated by the primary velocity setter.
   */
  void setVelocities(const std::vector<double> &velocities);

  /**
   * @brief Loads velocities from a CHARMM coordinate-format velocity file.
   *
   * Lines beginning with `*` are skipped as title lines. The next non-title
   * line must contain the atom count, followed by exactly one parseable atom
   * record per context atom. Only the three velocity fields are copied;
   * existing inverse masses are preserved. Parsed velocity values use the
   * units encoded by the source file and are consumed by apoCHARMM as
   * angstroms per AKMA time unit.
   *
   * @param[in] fileName Nonempty path to the file. The string is borrowed for
   * the call and is not retained.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the atom count is not positive.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if `fileName` is empty or the file's
   * atom count differs from the context atom count.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` if the file
   * cannot be opened or its atom count or a velocity record cannot be read or
   * parsed.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the final
   * host-to-device transfer fails.
   */
  void setVelocitiesFromCHARMMVelocityFile(const std::string &fileName);

  /**
   * @brief Records that coordinates or velocities changed outside the setters.
   *
   * Code that changes the device coordinates or velocities in place, such as a
   * minimizer, calls this method so that an attached integrator starts its
   * next run from the changed values. The coordinate and velocity setters and
   * `assignVelocitiesAtTemperature()` record their changes themselves.
   *
   * @post `getCoordinatesVelocitiesRevision()` has increased.
   */
  void markCoordinatesVelocitiesChanged(void);

  /**
   * @brief Sets masses and stores their reciprocals with the velocities.
   *
   * The vector must contain one mass per atom in atomic mass units. For each
   * atom, the context stores `1.0 / masses[i]` in the `w` component and
   * preserves the existing velocity components.
   *
   * @param[in] masses Host masses in atom order. The input is borrowed for the
   * call and is not retained.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the atom count is not positive.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if the number of masses differs from
   * the atom count.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the
   * host-to-device transfer fails.
   *
   * @warning The current implementation does not reject zero, negative,
   * infinite, or NaN masses before computing their reciprocals.
   */
  void setMasses(const std::vector<double> &masses);

  /**
   * @brief Sets the periodic boundary condition.
   *
   * The selected value is stored in the context's force manager, which first
   * checks it against its subscribed forces. Supplying this state can
   * initialize a complete force manager. After a change, the next force
   * calculation centers the coordinates under the new condition and rebuilds
   * the neighbor list.
   *
   * @param[in] pbc Runnable periodic boundary condition. The accepted values
   * are `PBC::P1` and `PBC::P21`. `PBC::UNSET` is an invalid sentinel and does
   * not select an aperiodic system.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `pbc` is `PBC::UNSET`, is not a recognized enumerator, or is not supported
   * by a force subscribed to the manager.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if a triggered
   * initialization fails in CUDA.
   *
   * @post If the manager rejects `pbc`, the previous condition stays.
   */
  void setPeriodicBoundaryCondition(const PBC pbc);

  /**
   * @brief Selects this context's orthogonal crystal symmetry.
   *
   * A supported type may be selected or changed between completed propagation
   * calls. The type and the box are stored independently, so they can be set
   * in either order, and requireCrystalBox() checks the pair where it is used.
   * Equal edge lengths never imply or change a crystal type.
   *
   * @param[in] crystalType `CRYSTAL::CUBIC`, `CRYSTAL::TETRAGONAL`, or
   * `CRYSTAL::ORTHORHOMBIC`.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the value is not one of the three types.
   * @post The type is retained only after the validation succeeds.
   * @post Coordinates, atomic velocities, and random seeds are unchanged.
   * @pre No propagation call or concurrent operation may be using this context.
   * Do not change the type from a subscriber callback during propagation.
   * @note Type selection is allowed before box dimensions are supplied. After a
   * type change, explicitly initialize any attached piston before using its
   * state again, then configure its masses and friction for the new phase. The
   * setter does not reconfigure integrators or reseed atoms.
   */
  void setCrystalType(const CRYSTAL crystalType);

  /**
   * @brief Sets the orthorhombic box dimensions.
   *
   * `boxDimensions` must contain `[x, y, z]` lengths in angstroms. The context
   * requires exactly three finite positive values and stores them in its force
   * manager. The crystal type is not consulted here (see requireCrystalBox()).
   *
   * Supplying the final missing setup state initializes the force manager. An
   * FFT grid that was never set follows the new box, a cutoff that does not
   * fit the box is reported by the next force calculation, and the images are
   * marked, so that the next force calculation centers the coordinates in the
   * new box and rebuilds the neighbor list.
   *
   * @param[in] boxDimensions Three host values in X, Y, Z order. The input is
   * copied and is not retained.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the vector does not contain exactly three finite positive values.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if a triggered
   * initialization fails.
   */
  void setBoxDimensions(const std::vector<double> &boxDimensions);

  /**
   * @brief Sets the random seed and restarts the velocity generator from it.
   *
   * @param[in] randomSeed Unsigned 64-bit seed. The value is dimensionless.
   *
   * @post The next `assignVelocitiesAtTemperature()` call draws the start of
   * the sequence that this seed begins, so setting the same seed again repeats
   * the assignments that followed it.
   */
  void setRandomSeed(const std::uint64_t randomSeed);

  /**
   * @brief Selects whether holonomic constraints are used.
   *
   * The setting can be made at any point, also before a PSF is set and after
   * an integrator or a minimizer was attached. The integrators read it at the
   * start of `propagate()`, `initialize()`, and `initializeFromRestartFile()`
   * and the minimizers at the start of `minimize()`, and they build or release
   * their constraint solver there. The method does not itself execute one.
   *
   * Once the context has the atoms of a PSF, the method also recomputes the
   * degree-of-freedom count from the free atoms, PSF water molecules, and the
   * force manager's SHAKE atom records, which exist once the force manager is
   * initialized. The setters of a context whose force manager is initialized
   * count again, so the count of a complete system is the same whether the
   * setting or the PSF came first.
   *
   * Each free atom contributes three degrees of freedom, and only constraints
   * that involve a free atom are subtracted. The count removes no global
   * motion. Each integrator subtracts the net translations that it removes
   * (`CudaIntegrator::getNumDegreesOfFreedom()`). A count that would not be
   * positive is reported as one, so that temperatures computed from it stay
   * finite and positive.
   *
   * @param[in] usingHolonomicConstraints `true` to use the recognized water
   * and SHAKE constraints and to subtract them from the count, `false` to run
   * without them and to count three degrees of freedom per free atom.
   *
   * @post `usingHolonomicConstraints()` returns the argument, and with a PSF
   * `getNumDegreesOfFreedom()` returns the newly computed count.
   */
  void useHolonomicConstraints(const bool usingHolonomicConstraints);

  /**
   * @brief Fixes the selected atoms and frees all others.
   *
   * Each call replaces the previous set; a selection with no atoms frees every
   * atom. A fixed atom keeps its position: the context zeroes its force after
   * every force evaluation and its velocity when velocities are assigned, and
   * integrators zero its velocity and displacement before they propagate.
   * Interactions among fixed atoms are still computed; they add a constant to
   * the energy and leave the forces on free atoms unchanged. When the force
   * manager is initialized, the degree-of-freedom count is recomputed (see
   * @ref useHolonomicConstraints).
   *
   * @param[in] selection Selection over this context's atoms. It is copied and
   * not retained.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * the atom count is not positive.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the selection covers a different number of atoms than the context.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the
   * host-to-device transfer fails.
   *
   * @post `getFixedAtoms()` contains exactly the selected atoms, and
   * `getFixedAtomsRevision()` has increased.
   * @note An attached integrator rebuilds its holonomic-constraint lists before
   * its next propagation. SETTLE cannot constrain a partly fixed water, and
   * SHAKE cannot constrain a group whose hydrogens are only partly fixed; the
   * rebuild rejects those configurations.
   * @warning `CudaLangevinPistonIntegrator` rejects fixed atoms, because its
   * pressure coupling rescales the coordinates of every atom.
   */
  void setFixedAtoms(const AtomSelection &selection);

  /**
   * @brief Sets the Ewald splitting parameter.
   *
   * @param[in] kappa Ewald splitting parameter in inverse angstroms. The value
   * must be finite and non-negative.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `kappa` is non-finite or negative.
   *
   * @note The value can be set before or after the box. An initialized force
   * manager rebuilds its reciprocal- and direct-space forces before the next
   * force calculation, so a value set before the box builds them once.
   */
  void setKappa(const float kappa);

  /**
   * @brief Sets the direct-space neighbor-list cutoff.
   *
   * @param[in] cutoff Cutoff distance in angstroms. The value must be finite
   * and positive. A force calculation additionally requires it not to exceed
   * half the X box length.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `cutoff` is non-finite or not positive.
   *
   * @note The cutoff and the box can be set in either order. An initialized
   * force manager rebuilds its direct-space force and its neighbor list before
   * the next force calculation.
   */
  void setCutoff(const float cutoff);

  /**
   * @brief Sets the nonbonded switching onset, CHARMM CTONNB.
   *
   * @param[in] ctonnb Distance in angstroms. The value must be finite and
   * positive.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `ctonnb` is non-finite or not positive.
   *
   * @note A force calculation requires `ctonnb < ctofnb < cutoff`. The three
   * values can be set in any order, before or after the box.
   */
  void setCtonnb(const float ctonnb);

  /**
   * @brief Sets the nonbonded switching cutoff, CHARMM CTOFNB.
   *
   * @param[in] ctofnb Distance in angstroms. The value must be finite and
   * positive.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `ctofnb` is non-finite or not positive.
   *
   * @note A force calculation requires `ctonnb < ctofnb < cutoff`. The three
   * values can be set in any order, before or after the box.
   */
  void setCtofnb(const float ctofnb);

  /**
   * @brief Sets the three-dimensional PME FFT grid.
   *
   * @param[in] nfftx Positive number of grid points along X.
   * @param[in] nffty Positive number of grid points along Y.
   * @param[in] nfftz Positive number of grid points along Z.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if any dimension is not positive.
   *
   * @note A grid that was never set follows the box, and a grid that is set
   * here stays as set. An initialized force manager rebuilds its
   * reciprocal-space force before the next force calculation.
   */
  void setFFTGrid(const int nfftx, const int nffty, const int nfftz);

  /**
   * @brief Sets the PME interpolation spline order.
   *
   * The PME kernels implement the spline orders 4, 6, and 8.
   *
   * @param[in] pmeSplineOrder Dimensionless spline order, 4, 6, or 8.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `pmeSplineOrder` is not 4, 6, or 8.
   *
   * @note An initialized force manager rebuilds its reciprocal-space force
   * before the next force calculation.
   */
  void setPmeSplineOrder(const int pmeSplineOrder);

  /**
   * @brief Sets the van der Waals model identifier.
   *
   * @param[in] vdwType One of the native constants from `VDW_VSH` through
   * `VDW_DBEXP`, with numeric range `[1, 6]`.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if `vdwType` is outside `[1, 6]`.
   *
   * @note An initialized force manager rebuilds its direct-space force before
   * the next force calculation.
   */
  void setVdwType(const int vdwType);

public: // Getters
  /**
   * @brief Returns the configured atom count.
   *
   * @return Positive atom count after initialization, or `-1` in a
   * default-constructed context before `setNumAtoms()` or `setPsf()`.
   */
  int getNumAtoms(void) const;

  /**
   * @brief Returns the degrees of freedom of the free atoms.
   *
   * @return Three per free atom minus the holonomic constraints that
   * `useHolonomicConstraints()` counts, without removing any global motion;
   * `-1` before it has been computed.
   */
  int getNumDegreesOfFreedom(void) const;

  /**
   * @brief Returns the single-precision coordinate/charge container.
   *
   * Each `Float4` is `[x, y, z, charge]` in atom order. Coordinates use
   * angstroms and charges use elementary-charge units.
   *
   * @return Borrowed const alias to context-owned storage. No transfer or CUDA
   * synchronization is performed. The reference remains valid until context
   * destruction, but element addresses can be invalidated by resizing.
   */
  const CudaContainer<Float4> &getCoordinatesChargesSP(void) const;

  /**
   * @brief Returns the double-precision coordinate/charge container.
   *
   * Each `Double4` is `[x, y, z, charge]` in atom order. Coordinates use
   * angstroms and charges use elementary-charge units.
   *
   * @return Borrowed const alias to context-owned storage. No transfer or CUDA
   * synchronization is performed. The reference remains valid until context
   * destruction, but element addresses can be invalidated by resizing.
   */
  const CudaContainer<Double4> &getCoordinatesChargesDP(void) const;

  /**
   * @brief Returns the velocity/inverse-mass container.
   *
   * Each `Double4` is `[vx, vy, vz, inverse_mass]` in atom order. Velocity uses
   * angstroms per AKMA time unit and inverse mass uses reciprocal atomic mass
   * units.
   *
   * @return Borrowed const alias to context-owned storage. No transfer or CUDA
   * synchronization is performed. The reference remains valid until context
   * destruction, but element addresses can be invalidated by resizing.
   */
  const CudaContainer<Double4> &getVelocitiesInverseMasses(void) const;

  /**
   * @brief Returns the periodic boundary condition.
   *
   * @return The `PBC` value that the force manager stores, which is `PBC::P1`
   * until another one is set.
   */
  PBC getPeriodicBoundaryCondition(void) const;

  /**
   * @brief Returns the context's authoratative crystal symmetry.
   *
   * @return The selected `CRYSTAL` value, or `CRYSTAL::UNSET` before explicit
   * selection. This query does not infer a type from box lengths or validate
   * whether a runnable box has been supplied.
   */
  CRYSTAL getCrystalType(void) const;

  /**
   * @brief Returns the box dimensions.
   *
   * @return Borrowed const alias to the force manager's X, Y, Z vector in
   * angstroms, valid until the manager is replaced or destroyed. Before valid
   * dimensions are set, the vector contains the manager's sentinel values.
   */
  const std::vector<double> &getBoxDimensions(void) const;

  /**
   * @brief Returns the seed that the velocity generator last started from.
   *
   * @return Unsigned 64-bit dimensionless seed. Passing it to
   * `setRandomSeed()` starts the velocity sequence again from its beginning.
   */
  std::uint64_t getRandomSeed(void) const;

  /**
   * @brief Reports whether holonomic constraints are used.
   *
   * @return `true` when integrators and minimizers apply the water and SHAKE
   * constraints and the degree-of-freedom count subtracts them, `false`
   * otherwise.
   */
  bool usingHolonomicConstraints(void) const;

  /**
   * @brief Returns the fixed atoms.
   *
   * @return Copy of a selection over this context's atoms that contains
   * exactly the fixed atoms.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * the atom count is not positive.
   */
  AtomSelection getFixedAtoms(void) const;

  /**
   * @brief Returns the number of fixed atoms.
   *
   * @return Count of fixed atoms; zero when every atom is free.
   */
  int getNumFixedAtoms(void) const;

  /**
   * @brief Returns a counter that changes whenever the fixed atoms change.
   *
   * Integrators compare it with the value they last saw to know when state
   * that depends on the fixed atoms must be rebuilt.
   *
   * @return Dimensionless revision. It increases with every change of the
   * fixed atoms, including the reset that a change of the atom count performs.
   */
  std::uint64_t getFixedAtomsRevision(void) const;

  /**
   * @brief Returns a counter of the coordinate and velocity changes made
   * through the context.
   *
   * Every coordinate and velocity setter, `assignVelocitiesAtTemperature()`,
   * and `markCoordinatesVelocitiesChanged()` increase it. Dynamics steps,
   * integrator start-ups and restart loads, image centering, and force
   * evaluations do not. An integrator compares it with the value it last saw,
   * and a change starts its next run again from the context's current
   * coordinates and velocities.
   *
   * @return Dimensionless revision.
   */
  std::uint64_t getCoordinatesVelocitiesRevision(void) const;

  /**
   * @brief Returns the per-atom fixed-atom flags.
   *
   * @return Borrowed const reference to the context-owned container: one `int`
   * per atom, `1` for a fixed atom and `0` for a free one. The host and device
   * mirrors are coherent.
   */
  const CudaContainer<int> &getFixedAtomFlags(void) const;

  /**
   * @brief Returns the orthorhombic box volume.
   *
   * @return Product of the three box lengths in cubic angstroms.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * valid positive box dimensions have not been set.
   */
  double getVolume(void) const;

  /**
   * @brief Returns the PSF bond records.
   *
   * @return Borrowed const alias to the attached PSF's bond vector. The
   * reference is valid while the retained PSF remains alive and is not
   * structurally modified.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if no
   * PSF is attached.
   */
  const std::vector<Bond> &getBonds(void) const;

  /**
   * @brief Returns the PSF water-molecule index records.
   *
   * @return Borrowed const alias to the attached PSF's `Int4` host vector. The
   * component interpretation is defined by the PSF representation.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if no
   * PSF is attached.
   */
  const std::vector<Int4> &getWaterMolecules(void) const;

  /**
   * @brief Returns the context's copy of the PSF groups.
   *
   * The context copies the PSF's groups to the device whenever it takes a
   * PSF. Image centering reads the device copy.
   *
   * @return Borrowed const reference to the context-owned host/device copy of
   * the inclusive zero-based `[x, y]` atom intervals. It is empty until a PSF
   * is attached. No transfer or synchronization is performed.
   */
  const CudaContainer<Int2> &getGroups(void) const;

  /**
   * @brief Returns the initialized SHAKE atom records.
   *
   * @return Borrowed const alias to the force manager's `Int4` SHAKE atom
   * container. No transfer or synchronization is performed.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * the force manager is not initialized.
   */
  const CudaContainer<Int4> &getShakeAtoms(void) const;

  /**
   * @brief Returns the initialized SHAKE parameter records.
   *
   * @return Borrowed const alias to the force manager's `Float4` SHAKE
   * parameter container. No transfer or synchronization is performed.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * the force manager is not initialized.
   */
  const CudaContainer<Float4> &getShakeParams(void) const;

  /**
   * @brief Returns the stored Ewald splitting parameter.
   *
   * @return Kappa in inverse angstroms.
   */
  float getKappa(void) const;

  /**
   * @brief Returns the stored direct-space cutoff.
   *
   * @return Cutoff distance in angstroms.
   */
  float getCutoff(void) const;

  /**
   * @brief Returns the switching onset, CHARMM CTONNB.
   *
   * @return Stored `ctonnb` value in angstroms.
   */
  float getCtonnb(void) const;

  /**
   * @brief Returns the switching cutoff, CHARMM CTOFNB.
   *
   * @return Stored `ctofnb` value in angstroms.
   */
  float getCtofnb(void) const;

  /**
   * @brief Returns the stored PME FFT grid.
   *
   * @return New three-element vector in X, Y, Z order. Values are
   * dimensionless grid-point counts and can be non-positive before automatic
   * or explicit grid selection.
   */
  std::vector<int> getFFTGrid(void) const;

  /**
   * @brief Returns the stored PME interpolation spline order.
   *
   * @return Dimensionless spline order, 4, 6, or 8, of a configured manager.
   */
  int getPmeSplineOrder(void) const;

  /**
   * @brief Returns the stored van der Waals model identifier.
   *
   * @return Native model code in the `VDW_VSH` through `VDW_DBEXP` range.
   */
  int getVdwType(void) const;

  /**
   * @brief Returns the component stride of the total-force storage.
   *
   * @return Number of scalar elements between the X, Y, and Z component
   * segments in the force manager's structure-of-arrays representation.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * the force manager is not initialized.
   */
  int getForceStride(void) const;

  /**
   * @brief Returns mutable single-precision coordinate/charge storage.
   *
   * @return Borrowed mutable alias to the context-owned `Float4` container.
   *
   * @warning Mutations through this alias bypass coordinate-presence tracking,
   * double-precision mirror updates, host/device transfer, image centering, and
   * neighbor-list rebuilding.
   */
  CudaContainer<Float4> &getCoordinatesChargesSP(void);

  /**
   * @brief Returns mutable double-precision coordinate/charge storage.
   *
   * @return Borrowed mutable alias to the context-owned `Double4` container.
   *
   * @warning Mutations through this alias bypass coordinate-presence tracking,
   * single-precision mirror updates, host/device transfer, image centering, and
   * neighbor-list rebuilding.
   */
  CudaContainer<Double4> &getCoordinatesChargesDP(void);

  /**
   * @brief Returns mutable velocity/inverse-mass storage.
   *
   * @return Borrowed mutable alias to the context-owned `Double4` container.
   *
   * @warning Mutations through this alias bypass unit, shape, and atom-count
   * validation and do not perform host/device transfer.
   */
  CudaContainer<Double4> &getVelocitiesInverseMasses(void);

  /**
   * @brief Returns the CharmmPSF.
   *
   * @return A copied shared owner of the PSF that the force manager stores, or
   * an empty pointer when it has none. The returned owner keeps the native PSF
   * alive independently of the context.
   */
  std::shared_ptr<CharmmPSF> getPsf(void);

  /**
   * @brief Returns the CharmmParameters.
   *
   * @return A copied shared owner of the parameter set that the force manager
   * stores, or an empty pointer when it has none. The returned owner keeps the
   * native object alive independently of the context.
   */
  std::shared_ptr<CharmmParameters> getPrm(void);

  /**
   * @brief Returns the context's ForceManager.
   *
   * A context owned by `std::shared_ptr` also stores the manager's backlink
   * here when it is missing, because a constructor cannot store it. The
   * manager's setters reach the context through that backlink.
   *
   * @return A copied shared owner of the manager, never empty. The returned
   * manager can outlive the context. Its backlink to the context is weak.
   */
  std::shared_ptr<ForceManager> getForceManager(void);

  /**
   * @brief Returns the total potential-energy container.
   *
   * @return Borrowed mutable alias to the initialized force manager's
   * single-element potential-energy container in kilocalories per mole. No
   * host transfer is performed by this accessor.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the force manager is not
   * initialized.
   */
  CudaContainer<double> &getPotentialEnergy(void);

  /**
   * @brief Returns the legacy host-summed potential-energy value.
   *
   * The current implementation copies selected standard bonded,
   * direct-space, and reciprocal energy components to host memory and sums
   * them.
   *
   * @return Selected potential-energy sum in kilocalories per mole.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the force manager is not
   * initialized.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if component
   * transfer or stream synchronization fails.
   *
   * @warning The current sum omits subscribed-force energy contributions.
   */
  float getPotentialEnergies(void);

  /**
   * @brief Returns the total force storage.
   *
   * The force manager synchronizes its aggregation stream before returning.
   *
   * @return A copied shared owner of the initialized total `Force<double>`
   * object. Force values use kilocalories per mole per angstrom and follow the
   * force object's X/Y/Z stride layout.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the force manager is not
   * initialized.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if stream
   * synchronization fails.
   */
  std::shared_ptr<Force<double>> getForces(void);

  /**
   * @brief Aggregates and returns the total virial storage.
   *
   * The force manager combines bonded, reciprocal, direct, and eligible
   * subscribed-force virials into its nine-element total container.
   *
   * @return Borrowed mutable alias to the force manager's total virial
   * container.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the force manager is not
   * initialized.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if a required
   * transfer or synchronization fails.
   */
  CudaContainer<double> &getVirial(void);

  /**
   * @brief Returns mutable PSF bond records.
   *
   * @return Borrowed mutable alias to the attached PSF's bond vector.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if no PSF is attached.
   *
   * @warning Structural mutation can invalidate references and can make the
   * initialized force manager inconsistent with its topology.
   */
  std::vector<Bond> &getBonds(void);

  /**
   * @brief Returns mutable PSF water-molecule records.
   *
   * @return Borrowed mutable alias to the attached PSF's `Int4` host vector.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if no PSF is attached.
   *
   * @warning Mutations bypass PSF validation and do not rebuild initialized
   * holonomic-constraint state.
   */
  std::vector<Int4> &getWaterMolecules(void);

  /**
   * @brief Returns mutable SHAKE atom records.
   *
   * @return Borrowed mutable alias to the initialized force manager's `Int4`
   * SHAKE atom container.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the force manager is not
   * initialized.
   *
   * @warning Mutations bypass constraint validation and degree-of-freedom
   * recomputation.
   */
  CudaContainer<Int4> &getShakeAtoms(void);

  /**
   * @brief Returns mutable SHAKE parameter records.
   *
   * @return Borrowed mutable alias to the initialized force manager's `Float4`
   * SHAKE parameter container.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the force manager is not
   * initialized.
   *
   * @warning Mutations bypass constraint validation and host/device coherence
   * management.
   */
  CudaContainer<Float4> &getShakeParams(void);

public: // Specialized functions
  /**
   * @brief Assigns Maxwell-Boltzmann velocity components at a temperature.
   *
   * The components are drawn from the context's `std::mt19937`, which the
   * constructors and `setRandomSeed()` seed, so successive calls continue one
   * sequence. For atom `i`, each Cartesian component is drawn independently
   * from a zero-mean normal distribution with standard deviation
   * `sqrt(k_B * temperature * inverse_mass[i])`. The resulting velocities are
   * transferred to device storage.
   *
   * The operation does not remove center-of-mass motion or rescale the sampled
   * kinetic temperature. Fixed atoms receive zero velocity. Their components
   * are still drawn, so the velocities of free atoms do not depend on which
   * atoms are fixed. An attached integrator starts its next run from the new
   * velocities (see @ref getCoordinatesVelocitiesRevision).
   *
   * @param[in] temperature Sampling temperature in kelvin. The value must be
   * finite and non-negative.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * the atom count is not positive.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `temperature` is NaN, infinite, or negative.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the
   * host-to-device transfer fails.
   */
  void assignVelocitiesAtTemperature(const double temperature);

  /**
   * @brief Moves complete PSF groups to their images closest to the origin.
   *
   * The operation takes the center of each contiguous PSF group's bounding
   * box and, along each axis, the whole number of box lengths nearest to it.
   * The group moves along an axis by that many box lengths only when the move
   * brings its center strictly closer to the origin, so one call brings a
   * group back from any distance and a center that lies exactly on a box face
   * stays.
   *
   * The bounding-box center and the strict test are those of CHARMM's image
   * centering. CHARMM differs in these points. It applies one of its listed
   * image transformations per update, the one that brings the center closest,
   * so a group that is several box lengths away comes back over several
   * updates there and in one call here. It compares whole distances, so when
   * a center lies exactly on a face while the group moves along another axis,
   * its list order decides whether the group also crosses that face, and here
   * the group stays on its side. Its `IMAGE` command chooses the atoms, the
   * unit that moves as a whole (segment, residue, group, or atom), and the
   * point that the images are centered on. Here every set of atoms that bonds
   * connect moves as a whole, and the point is the origin.
   *
   * Under `PBC::P21`, a move by an odd number of box lengths along X is a
   * screw operation, which also reflects the Y and Z coordinates, velocity
   * components, and force components of the group, and the displacements that
   * the integrators registered with this context keep for it (see
   * CudaIntegrator::getImageCenteringArrays()).
   *
   * The kernel mutates the device copies of single- and double-precision
   * coordinates, velocity components, forces, and those displacements. The
   * single-precision coordinates of a moved group are converted from its new
   * double-precision ones. The kernel launches on the default stream and
   * finishes with `cudaDeviceSynchronize()`. Host mirrors are not updated.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the force manager is not
   * initialized, the PSF is missing, or valid box dimensions are absent.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the kernel
   * launch or device synchronization fails.
   *
   * @warning Host coordinate and velocity mirrors can be stale after this
   * method returns. Transfer from device before reading them on the host.
   */
  void imageCentering(void);

  /**
   * @brief Images coordinates and rebuilds the direct-space neighbor list.
   *
   * `imageCentering()` is called first, after which the force manager rebuilds
   * its neighbor list from the single-precision device coordinate/charge
   * array. The integrators call this method at the start of a run and on
   * their update schedule, the minimizers at the start of a minimization, and
   * a force calculation when the images are marked.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if required force-manager, PSF, or box
   * state is missing.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if imaging,
   * synchronization, or neighbor-list rebuilding fails.
   */
  void resetNeighborList(void);

  /**
   * @brief Computes forces, potential energy, and virial.
   *
   * When a setter changed the coordinates, the box, the periodic boundary
   * condition, or the manager since the images were last centered, the call
   * first centers them and rebuilds the neighbor list (see
   * resetNeighborList()). It does the same after an integrator loaded a
   * restart file.
   *
   * The call delegates to `ForceManager::calcForce()` with energy and virial
   * calculation enabled and then zeroes the forces on fixed atoms. The virial,
   * computed before that, still includes them. When `print` is
   * `true`, it subsequently prints CHARMM's energy table (see
   * `apo::WriteEnergyTable`) to `std::cout` and updates the table's evaluation
   * and delta-energy history.
   *
   * @param[in] reset Requests the force-manager reset mode. The current
   * `ForceManager` implementation rejects `true` as not implemented.
   * @param[in] print `true` to print the CHARMM-style energy table, otherwise
   * `false`.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * the force manager is not initialized.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotImplemented` if
   * `reset` is true or energy-table printing is requested for a composite force
   * manager.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `ctonnb < ctofnb < cutoff` does not hold or the cutoff exceeds half the X
   * box length.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if force,
   * energy, virial, transfer, or synchronization work fails.
   * @throws std::out_of_range If a required named energy component is absent
   * while formatting the printed energy table.
   */
  void calculatePotentialEnergy(const bool reset = false,
                                const bool print = false);

  /**
   * @brief Computes forces with selectable energy and virial accumulation.
   *
   * The forces on fixed atoms are zeroed after the evaluation (see
   * @ref setFixedAtoms). Marked images are centered first, as in
   * calculatePotentialEnergy().
   *
   * @param[in] reset Requests the force-manager reset mode. The current
   * `ForceManager` implementation rejects `true` as not implemented.
   * @param[in] calcEnergy `true` to calculate energy components.
   * @param[in] calcVirial `true` to calculate virial components.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the force manager is not
   * initialized.
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotImplemented` if `reset` is true.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `ctonnb < ctofnb < cutoff` does not hold or the cutoff exceeds half the X
   * box length.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if force,
   * energy, virial, or stream work fails.
   */
  void calculateForces(const bool reset = false, const bool calcEnergy = false,
                       const bool calcVirial = false);

  /**
   * @brief Writes the current coordinates as a CHARMM extended coordinate
   * card.
   *
   * The card has the extended (`EXT`) layout: the title line
   * `* GENERATED BY APOCHARMM` and the closing `*`, the atom count followed by
   * `EXT`, and one `(2I10,2X,A8,2X,A8,3F20.10,2X,A8,2X,A8,F20.10)` record per
   * atom with the atom number, residue number, residue name, atom name, X, Y,
   * and Z in angstroms, segment identifier, residue identifier, and weight.
   * Residue numbers count from one and advance where the segment or residue
   * identifier changes. Text fields keep their first eight characters.
   * The context stores no per-atom weights, so every weight is zero. The
   * double-precision coordinates are copied from the device first, and an
   * existing file is overwritten.
   *
   * @param[in] filePath Output path. It must be nonempty.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `filePath` is empty.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if no
   * PSF is attached, or if the context has no coordinates from a setter or a
   * restart load.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` if the file
   * cannot be opened or written.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the
   * device-to-host copy fails.
   * @note `CharmmCrd` reads the file back.
   */
  void writeCoordinates(const std::filesystem::path &filePath) const;

  /**
   * @brief Stores a weak context backlink in the ForceManager.
   *
   * The operation uses `weak_from_this().lock()`. It has no effect when this
   * object is not currently owned by a `std::shared_ptr`.
   *
   * @post When shared ownership exists, the force manager observes this context
   * through a non-owning weak pointer.
   */
  void linkBackForceManager(void);

  /**
   * @brief Validates a configured crystal and its current orthogonal box.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if no
   * supported type is selected or exactly three finite positive dimensions are
   * unavailable.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * current lengths violate the selected cubic or tetragonal equality rules.
   * @note The piston and the restart reader and writer use this check before
   * consuming state. setCrystalType() and setBoxDimensions() store their
   * values without consulting each other, so the pair is checked here.
   */
  void requireCrystalBox(void) const;

  /**
   * @brief Makes the context's GPU current on the calling thread.
   *
   * Every context method that does CUDA work calls this first. Integrators,
   * minimizers, and native code that work with the context's containers call it
   * before they do.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if
   * `cudaSetDevice()` fails.
   */
  void makeDeviceCurrent(void) const;

protected:
  /**
   * @brief Takes a GPU for a new context.
   *
   * The helper asks the @ref DeviceRegistry for the GPU with the fewest live
   * contexts, records it, turns on blocking sync on every GPU in use once two
   * or more are, makes the GPU current, and prints the two-line GPU report. A
   * failure after the registry counted the context gives the slot back.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if no GPU is
   * visible or a CUDA call fails.
   */
  void acquireDevice(void);

  /**
   * @brief Formats and prints the current CHARMM energy table.
   *
   * The helper transfers total potential energy to host, obtains host force
   * components, computes the gradient RMS over the three components of every
   * free atom, prints the energy terms through `apo::WriteEnergyTable()`, and
   * advances the context-local print-history counters.
   *
   * @pre The force manager is initialized and exposes all component names read
   * by the formatter.
   */
  void printEnergyTable(void);

  /**
   * @brief Imports the atom data of the force manager's PSF.
   *
   * The device copy of the groups is refreshed, per-atom storage is sized, and
   * charges, masses, and fixed atoms are imported when the atom count changed.
   */
  void syncStateFromForceManager(void);

  /**
   * @brief Reports whether force-manager initialization prerequisites exist.
   *
   * @return `true` only when the force manager has a PSF, parameters, and
   * exactly three finite positive box dimensions.
   */
  bool hasCompleteForceManagerState(void) const;

  /**
   * @brief Initializes the force manager when all required state is available.
   *
   * The helper initializes a complete manager and then imports the atom data
   * of the manager's PSF again. It leaves an incomplete manager alone. For a
   * manager that is already initialized it imports that atom data when the
   * atom count differs, which is the case after a manager without a backlink
   * was initialized on its own.
   */
  void initializeForceManagerIfReady(void);

  /**
   * @brief Requires an attached PSF.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if no PSF is attached.
   */
  void requirePsf(void) const;

  /**
   * @brief Requires an initialized ForceManager.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::NotInitialized` if the manager is not initialized.
   */
  void requireInitializedForceManager(void) const;

  /**
   * @brief Advances the context/force-manager setup state when possible.
   *
   * The helper establishes the weak backlink, initializes a complete manager,
   * and recomputes the degree-of-freedom count for initialized state.
   */
  void finalizeSetupIfReady(void);

  /**
   * @brief Replaces the fixed-atom flags and advances their revision.
   *
   * @param[in] fixedAtomFlags One value per atom; a nonzero value fixes the
   * atom.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the vector length differs from the atom count.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the
   * host-to-device transfer fails.
   */
  void setFixedAtomFlags(const std::vector<int> &fixedAtomFlags);

  /**
   * @brief Zeroes the forces on fixed atoms.
   *
   * The call does nothing when no atom is fixed.
   *
   * @pre The force manager's aggregate forces are complete.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the launch
   * or synchronization fails.
   */
  void zeroFixedAtomForces(void);

private:
  // CudaIntegrator hands a box that a barostat scaled, or that a restart file
  // holds, to updateBoxDimensions(), calls markImages() after it loaded a
  // restart file, asks hasMarkedImages() before it takes copies of the
  // coordinates, and registers itself with registerIntegrator().
  friend class CudaIntegrator;

  /**
   * @brief Adds an integrator to the ones whose displacements image centering
   * reflects.
   *
   * CudaIntegrator::setCharmmContext() calls it at the end of a successful
   * attachment. The context keeps a weak pointer, so it neither owns the
   * integrator nor keeps it alive, and imageCentering() drops the entry once
   * the integrator is destroyed.
   *
   * @param[in] integrator Weak pointer to the integrator. It is empty for an
   * integrator that no `std::shared_ptr` owns, which cannot be registered.
   *
   * @return `true` when the integrator was registered.
   */
  bool registerIntegrator(const std::weak_ptr<CudaIntegrator> &integrator);

  /**
   * @brief Stores box dimensions that an integrator changed.
   *
   * The force manager and its forces receive the box. Unlike
   * setBoxDimensions(), the call keeps an FFT grid that follows the box,
   * leaves the images as they are, because the integrators center them on
   * their own schedule, and triggers no initialization.
   *
   * @param[in] boxDimensions Three finite positive lengths in angstroms.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the vector does not hold exactly three finite positive values.
   */
  void updateBoxDimensions(const std::vector<double> &boxDimensions);

  /**
   * @brief Records that the context holds new coordinates and marks the
   * images, so that the next force calculation centers them and rebuilds the
   * neighbor list.
   *
   * setCoordinatesCharges() and setCoordinates() call this method, and their
   * other overloads forward to these two. A restart load writes the
   * coordinates of the file into the arrays directly, so
   * CudaIntegrator::initializeFromRestartFile() calls it once the file is
   * loaded. Unless the file asked for a fresh start, the coordinates stay as
   * loaded until that force calculation or the next propagate().
   */
  void markImages(void);

  /**
   * @brief Reports whether the images wait for centering.
   *
   * The force manager records the mark. calculateForces() and
   * calculatePotentialEnergy() then center the images and rebuild the
   * neighbor list first. An integrator asks before a start-up and before
   * every step and centers them itself, because a force calculation inside a
   * step must not move the coordinates.
   *
   * @return `true` when coordinates were set or loaded, the force manager is
   * initialized, and the images were marked since they were last centered.
   */
  bool hasMarkedImages(void) const;

protected:
  /** GPU this context runs on (see acquireDevice()). */
  int m_Device;

  /** Seed that `m_RandomGenerator` last started from. */
  std::uint64_t m_RandomSeed;
  /** Generator that `assignVelocitiesAtTemperature()` draws from. */
  std::mt19937 m_RandomGenerator;

  /** Host and device copies of the PSF groups. See getGroups(). */
  CudaContainer<Int2> m_Groups;
  /** Authoritative crystal symmetry, explicitly selected between phases. */
  CRYSTAL m_CrystalType;

  /**
   * Shared force-manager owner, never empty. It stores the PSF, the
   * parameters, the box, and the periodic boundary condition. The reverse
   * manager-to-context association is weak.
   */
  std::shared_ptr<ForceManager> m_ForceManager;

  /** Number of atoms represented by every per-atom context array. */
  int m_NumAtoms;
  /** Degrees of freedom of the free atoms minus the counted constraints. */
  int m_NumDegreesOfFreedom;

  /** Single-precision `[x, y, z, charge]` host/device mirrors. */
  CudaContainer<Float4> m_CoordinatesChargesSP;
  /** Double-precision `[x, y, z, charge]` host/device mirrors. */
  CudaContainer<Double4> m_CoordinatesChargesDP;
  /** Records whether coordinates were supplied after the latest resize. */
  bool m_HasCoordinates;

  /** Double-precision `[vx, vy, vz, inverse_mass]` host/device mirrors. */
  CudaContainer<Double4> m_VelocitiesInverseMasses;

  /** Number printed in the next CHARMM-style energy table. */
  std::uint64_t m_EnergyTableEvaluationCount;
  /** Total energy printed by the previous table. */
  double m_PreviousPrintedPotentialEnergy;
  /** Records whether a previous printed energy exists for delta calculation. */
  bool m_HasPreviousPrintedPotentialEnergy;

  /** Whether holonomic constraints are used, see useHolonomicConstraints(). */
  bool m_UsingHolonomicConstraints;

  /** One flag per atom: `1` for a fixed atom, `0` for a free one. */
  CudaContainer<int> m_FixedAtomFlags;
  /** Number of nonzero entries in `m_FixedAtomFlags`. */
  int m_NumFixedAtoms;
  /** Revision of the fixed atoms; see `getFixedAtomsRevision()`. */
  std::uint64_t m_FixedAtomsRevision;
  /**
   * Revision of the coordinates and velocities; see
   * `getCoordinatesVelocitiesRevision()`.
   */
  std::uint64_t m_CoordinatesVelocitiesRevision;

  /**
   * The integrators that registered with this context, held weakly. Image
   * centering reflects their displacements under P21 (see
   * registerIntegrator()).
   */
  std::vector<std::weak_ptr<CudaIntegrator>> m_Integrators;
};
