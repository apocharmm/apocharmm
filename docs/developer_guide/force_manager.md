# ForceManager Internals {#force_manager_internals}

[TOC]

This page covers the native `ForceManager` class, its streams and storage,
subscription mechanics, the C ABI handle, and the implementation. Using the
manager from Python is described on the [ForceManager](@ref force_manager)
page.

## Purpose

`ForceManager` owns and coordinates apoCHARMM's built-in bonded,
direct-space, and reciprocal-space force implementations. It combines a
[CharmmPSF](@ref CharmmPSF), [CharmmParameters](@ref CharmmParameters), periodic
box, long-range electrostatic configuration, nonbonded cutoff and switching
configuration, CUDA streams, force arrays, energy and virial storage, and
optional subscribed forces.

Users normally configure a manager and then attach it to a
[CharmmContext](@ref CharmmContext). The context reconciles molecular state and
initializes the manager once the PSF, parameters, and valid box dimensions are
available. Direct C++ callers may invoke
[ForceManager::initialize](@ref ForceManager::initialize) explicitly.

The native C++ interface exposes force evaluation and device storage. The
public C ABI and Python wrapper expose construction, configuration, state
inspection, force subscription support used by higher-level objects, and
copies of the aggregate potential energy, physical forces, and virial.
Python force evaluation is performed through `CharmmContext`.

## Native C++ Usage

The direct native equivalent of the Python Quick Start is:

```cpp
#include "CharmmContext.h"
#include "CharmmCrd.h"
#include "CharmmPSF.h"
#include "CharmmParameters.h"
#include "ForceManager.h"

#include <memory>

int main() {
  auto parameters =
      std::make_shared<CharmmParameters>("toppar/toppar_water_ions.str");
  auto psf = std::make_shared<CharmmPSF>("test/data/waterbox.psf");
  auto coordinates =
      std::make_shared<CharmmCrd>("test/data/waterbox.crd");

  auto forceManager = std::make_shared<ForceManager>(psf, parameters);
  forceManager->setBoxDimensions({50.0, 50.0, 50.0});

  auto context = std::make_shared<CharmmContext>(forceManager);
  context->setCoordinates(coordinates);
  context->calculatePotentialEnergy(false, true);

  return 0;
}
```

Constructing the native context with `std::make_shared` permits the context to
establish the manager's weak backlink.

## Construction and Required State

A default-constructed manager has no PSF or parameter set and cannot be
initialized. Construction from a PSF and parameters retains both objects but
also leaves the manager uninitialized. The defaults and the prerequisites of
initialization are listed on the [ForceManager](@ref force_manager) page; the
native PBC default is [PBC::P1](@ref PBC::P1), and the native van der Waals
default is `VDW_VFSW`.

`UNSET` is reserved as an invalid periodic-boundary sentinel. It does not
represent an aperiodic force calculation. `ForceManager` accepts only `P1` and
`P21`, and initialization verifies that the stored value is one of those
runnable modes.

Initialization first frees everything an earlier initialization made, then
builds everything on the calling thread's current GPU, which the manager
records: it constructs bonded, reciprocal, and direct streams and backends,
initializes already subscribed forces, allocates aggregate force and energy
storage, performs a device-wide synchronization, and builds SHAKE records. The
initialized flag becomes true only after every phase succeeds. From then on,
every public method that does CUDA work first makes the recorded GPU current
(`makeDeviceCurrent()`).

The box, the PBC, and the nonbonded settings can be set in any order. The
context that holds a manager initializes it as soon as it has a PSF,
parameters, and a box, also while the cutoff or the switching distances do not
fit yet. It then lacks only its direct-space force.
The next force calculation builds that force once `ctonnb < ctofnb < cutoff`
holds and the cutoff does not exceed half the X box length, and reports the
values otherwise. Replacing the PSF clears the initialized flag. The next
initialization frees the existing CUDA resources first.
Replacing the parameters or the PBC of an initialized manager keeps it
initialized and marks the affected backends for rebuilding before the next
force calculation, as do the kappa, cutoff, switching, FFT-grid, spline-order,
and van der Waals setters. An FFT grid that was never set with `setFFTGrid()`
follows every box that a caller sets and stays when an integrator changes the
box.

A manager that serves a context hands a new PSF, parameter set, box, or PBC to
the context's setter, which does the context's part, stores the value in the
manager, and initializes a complete manager at once (see
[CharmmContext Internals](@ref charmm_context_internals)).

## Ownership and Lifetime

The native manager retains shared ownership of its PSF and parameter set.
[ForceManager::getPsf](@ref ForceManager::getPsf) and
[ForceManager::getPrm](@ref ForceManager::getPrm) return copied shared owners
that may outlive the manager.

The manager stores its [CharmmContext](@ref CharmmContext) association as a
`std::weak_ptr`. The manager therefore does not keep the context alive. Calling
[ForceManager::getContext](@ref ForceManager::getContext) acquires a new shared
owner only while the context still exists.

The PSF, the parameters, the box, and the PBC of a system are stored in the
manager and nowhere else. While the backlink is alive and names the context
that holds the manager, the manager's setters for these four run the context's
setters. Without such a backlink they store the value themselves.

A manager serves one context. When a context takes a manager initialized on
another GPU, `adoptCurrentDevice()` frees the manager's GPU state and calls
`releaseDevice()` of every subscribed force through its
[ForceView](@ref ForceView), and the context initializes the manager again on
its own GPU. The forces create their GPU state there at their next use.

The manager owns its built-in CUDA backends, aggregate work containers, cached
clear graph, and underlying CUDA streams. Stream getters return shared ownership
of the host allocation containing a `cudaStream_t`, but they do not transfer
ownership of the CUDA stream itself. The manager destroys the CUDA stream
during cleanup even when an external shared pointer still exists.

Force-storage getters return copied shared owners of `Force` objects. An
external owner can preserve that storage after manager destruction. It does not
preserve backend updates, and an old force object is not updated if a later
initialization replaces the manager's member.

A successful C ABI constructor creates an owned
[apo_force_manager](@ref apo_force_manager). The handle independently retains
native shared ownership of the PSF and parameter set, so the source C handles
may be destroyed. Release the manager handle with
[apo_force_manager_destroy](@ref apo_force_manager_destroy).

The Python `ForceManager` owns its C handle and retains the source
`CharmmPsf` and `CharmmParameters` wrappers. It also retains every successfully
subscribed Python force object until unsubscription or `close()`.

Native subscription retains six corresponding pieces of state: the concrete
force, type-erased view, tag, stream, fixed-point force storage, and
energy-virial storage. Successful operations require these parallel vectors to
remain the same length. Unsubscription releases only the manager's owners; an
object remains alive while another shared or Python reference exists.

## Data

apoCHARMM uses AKMA-compatible molecular mechanics units for this subsystem.

| Quantity | Representation | Unit |
|---|---|---|
| Box | three values, `[x, y, z]` | angstroms |
| Kappa | scalar | inverse angstroms |
| Cutoff and switching distances | scalar | angstroms |
| FFT dimensions | three integers | dimensionless grid points |
| PME spline order | integer | dimensionless |
| Coordinate-charge input | `numAtoms` device `Float4` records, `[x, y, z, q]` | angstroms and elementary charge |
| Component forces | device `Force<long long int>` | scaled force representation |
| Aggregate forces | device `Force<double>` | kilocalories per mole per angstrom |
| Potential energy | one `double` | kilocalories per mole |
| Virial | nine `double` values | kilocalories per mole |
| Atom masses | PSF values | atomic mass units |
| SHAKE inverse masses | `Float4.x` and `Float4.w` | inverse atomic mass units |
| SHAKE bond-length square | `Float4.z` | square angstroms |

`Force<T>` stores components in structure-of-arrays order. For a reported
stride `s`, X occupies `[0, numAtoms)`, Y begins at `s`, and Z begins at
`2 * s`. The stride may be greater than the atom count because allocation is
aligned. Fixed-point component forces must be multiplied by
`INV_FORCE_SCALE` to recover their floating-point value.

The SHAKE atom container has one `Int4` per selected heavy-atom-centered group:
`(heavy, hydrogen1, hydrogen2, hydrogen3)`. Unused hydrogen slots are `-1`.
The corresponding `Float4` is an internal solver record containing an inverse
heavy mass, an average-mass field, a squared equilibrium bond length, and an
inverse hydrogen mass. This layout is exposed by the native accessors but is
not a stable interchange format.

The aggregate potential-energy container has one element. It is updated only
when force calculation requests energy. The aggregate force array stores the
potential-energy gradient `g`; the C ABI and Python force getters return the
physical force `0.0 - g` as one `[fx, fy, fz]` row per atom. The aggregate
virial container has nine elements, which the C ABI and Python getters copy in
row-major `xx, xy, xz, yx, yy, yz, zx, zy, zz` order.

A subscribed force whose `contributesVirial` constant is false receives
`calcVirial == false` and is left out of the aggregate virial; the virial
convention itself is described on the [ForceManager](@ref force_manager) page.

## Errors

### Native C++

Validated native failures use [ApoCharmmError](@ref ApoCharmmError).

- `InvalidArgument` covers null collaborators, invalid box length or values,
  invalid scalar ranges, invalid FFT dimensions, a spline order other than 4,
  6, or 8, invalid VDW codes, invalid subscription resources, duplicates,
  unknown subscriptions, and, when forces are calculated, switching distances
  that are out of order or a cutoff larger than half the X box length.
- `NotInitialized` covers operations requiring a PSF or successful manager
  initialization and initialization attempted without required collaborators
  or box state.
- `Runtime` covers a non-positive PSF atom count, unsupported child-manager
  operations in the base class, propagated topology or parameter failures, a
  neighbor list whose tile or entry count exceeds its estimate, a z-column
  sort that needs more shared memory than the device offers, and an atom with
  more exclusions than its count.
- `Cuda` covers stream creation, CUDA allocation, backend setup, transfer,
  graph, kernel, and synchronization failures.
- `NotImplemented` is raised when the force-calculation `reset` argument is
  true, and by the PME code for a spline order or a box it has no kernel for
  (orders other than 4, 6, and 8, and non-orthorhombic boxes).

File parsing through `CharmmPSF` and `CharmmParameters` can raise categorized
runtime or invalid-argument errors. Host allocation can also raise standard
allocation exceptions.

Initialization and box propagation are not fully transactional. Subscription
prepares registration capacity and the tag before initializing the candidate;
failure preserves the sizes and existing entries of all subscription vectors.
Candidate initialization retains its own failure guarantees. Consult each symbol
contract before assuming that failure preserves all prior state.

### C ABI

Every status-returning function is guarded. Success returns
`APO_STATUS_OK` and clears the calling thread's previous diagnostic. Failure
returns the status corresponding to the native category and leaves nonempty
thread-local text available through [apo_last_error](@ref apo_last_error).

Invalid handles, pointers, buffer sizes, enum values, and scalar values return
`APO_STATUS_INVALID_ARGUMENT`. Missing native PSF state in
[apo_force_manager_get_num_atoms](@ref apo_force_manager_get_num_atoms) returns
`APO_STATUS_NOT_INITIALIZED`, and so do
[apo_force_manager_get_potential_energy](@ref apo_force_manager_get_potential_energy),
[apo_force_manager_get_forces](@ref apo_force_manager_get_forces), and
[apo_force_manager_get_virial](@ref apo_force_manager_get_virial) before
initialization. Categorized CUDA failures return `APO_STATUS_CUDA_ERROR`.
Native allocation and uncategorized standard exceptions return
`APO_STATUS_RUNTIME_ERROR`.

Creation sets a valid output slot to `NULL` before collaborator validation.
The atom-count getter sets its output to zero before handle validation. Other
getters leave output storage unchanged on failure. Box and FFT getters write
only their first three output elements, the force getter its first `3 * N`,
and the virial getter its first nine; trailing capacity is unchanged.

[apo_force_manager_destroy](@ref apo_force_manager_destroy) accepts `NULL`, does
not throw across the ABI, and normally preserves a stale diagnostic.

### Python

Python argument conversion can raise `TypeError`, `ValueError`, or
`OverflowError` before the native call. Using a closed wrapper raises
`RuntimeError`. A nonzero native status raises `ApoCharmmError` with the
numeric status, status name, Python operation context, native diagnostic, and
rendered message retained by the exception.

## Important Behavior and Limitations

Force evaluation uses separate bonded, reciprocal, direct, subscribed, and
aggregate streams. The second force phase enqueues component work without
waiting. The third phase synchronizes each component stream before aggregate
force addition and synchronizes additional work required for requested energy
and virial output. Aggregate force storage is complete when the full
`calcForce()` call returns.

The first force-clear phase captures a CUDA graph that references the three
built-in fixed-point force arrays. The capture is thread-local, so the calls
that CUDA refuses during a capture are refused only on the recording thread,
and other host threads keep using CUDA. The graph is reused on later
evaluations.

Each direct-space backend keeps its own nonbonded settings (box lengths,
cutoffs and switching constants) and passes them to every kernel launch as a
kernel argument, so managers in one process never share them.

`reset=true` is recognized but not implemented. Rebuild the neighbor list
through the dedicated native method where appropriate.

When `calcEnergy` is false, the prior aggregate energy remains observable and
is stale. When `calcVirial` is false, previous virial state can remain
observable. `getEnergyComponents()` reads current host mirrors and performs no
device transfer or synchronization. It reports each subscribed force under the
CHARMM energy term that its type names (`harm`, `resd`, `hmcm`, or `geo` for the
restraints) and every other subscribed force as `user`, so the CHARMM energy
tables print restraints in CHARMM's lines.

`anchorsSystem()` reports whether a subscribed force holds the system in place.
A force type takes part through an optional `anchorsSystem()` method, which
`HarmonicRestraintForce` provides, and a composite manager also asks its
children. While it returns `true`, the integrators remove no center-of-mass
motion.

`getPotentialEnergies()` is a legacy host-side sum. It currently omits
subscribed-force energies and is not equivalent to the aggregate energy
produced by an energy-requesting force calculation.

For [PBC::P21](@ref PBC::P21), `getVirial()` divides the reciprocal virial
contribution by two before summation.

Under [PBC::P21](@ref PBC::P21) the direct-space kernel in
`include/CudaDirectForce_util.h` also completes the virial of the pairs that
cross an x face. A neighbor-list entry whose shift crosses an x face pairs its
j atoms with screw images of its i atoms, at `(x + shx, -y + shy, -z + shz)`.
The stored gradients and the shift forces treat each image as a translated
copy, which is exact for the diagonal, `yz`, and `zy` components only. The
`xy`, `xz`, `yx`, and `zx` components also depend on which atom of a screw pair
is written as the image, because the two forms give contributions of opposite
sign. The kernel counts every pair with its image at `x - Lx`, the form
CHARMM's image list keeps, so the tensor does not depend on the form the
neighbor list wrote. Each warp that handles such an entry adds four terms to
`virmat`: `2 * U_y` to `xy`, `2 * U_z` to `xz`,
`2 * (sum(x * G_y) + sum(y * G_x) + U_y)` to `yx`, and
`2 * (sum(x * G_z) + sum(z * G_x) + U_z)` to `zx`. Here `G` is the image-frame
gradient of an i atom at `(x, y, z)`, and `U = -sum(x * G)` for an image at
`x - Lx`. For an image at `x + Lx`, `U = shx * S + sum(xj * g)`, where `S` is
the sum of `G` over the entry's i atoms and `g` is the gradient the entry adds
to a j atom at `xj`. The reciprocal contribution to these four components is
zero by symmetry.

Mutable native accessors expose SHAKE, energy-virial, virial, and child storage
directly. Mutation bypasses validation, propagation, and lifecycle logic.

`ctonnb` and `ctofnb` have their CHARMM meaning: switching starts at `ctonnb`
and ends at `ctofnb`, which is passed to the direct backend as `roff`. A force
calculation requires `ctonnb < ctofnb < cutoff` and a cutoff of at most half
the X box length, which `rebuildDirtyForces()` checks before it rebuilds the
direct-space force. No setter checks them, so the three distances and the box
can be set in any order.

The base manager is not composite. Its child-manager and child-energy
operations reject use, although mutable child storage remains exposed for
legacy compatibility and derived implementations.

The subsystem is not thread-safe. Concurrent host configuration, force
evaluation, subscription, mutable access, or destruction requires external
synchronization.

## Developer Architecture

### Public and private layers

The public native contract is declared in `include/ForceManager.h` and
implemented in `src/ForceManager.cu`. [ForceView](@ref ForceView) is the
non-owning type-erasure adapter for subscribed force implementations.

The stable C ABI is declared in
`capi/include/apocharmm_c/ForceManager.h`. Its private owning handle is defined
in `capi/private_include/apocharmm_c/detail/ForceManagerHandle.h`, and guarded
operations are implemented in `capi/src/apocharmm_c/ForceManager.cpp`.

The Python wrapper in `python/apocharmm/force_manager.py` configures C function
prototypes, owns one C handle, retains Python collaborators, converts Python
values into fixed-width C types, and delegates native status handling to the
shared Python error infrastructure.

### Lifecycle and ownership graph

A successful native initialization has the following ownership graph:

```text
CharmmContext --shared--> ForceManager
CharmmContext <--weak---- ForceManager
ForceManager --shared--> CharmmPSF
ForceManager --shared--> CharmmParameters
ForceManager --unique--> bonded/reciprocal/direct backends
ForceManager --shared--> built-in stream holders and force arrays
ForceManager --shared--> each subscribed force and its resources
```

The C handle adds retained native owners for the PSF, parameters, and manager.
The Python wrapper adds strong Python references for the source collaborator
wrappers and subscribed force wrappers.

### State and lifecycle

The base constructor establishes configuration defaults and does no CUDA work.
Collaborator setters establish input state. Initialization allocates the
nine-element virial work containers and the backend resources and changes the
initialized flag only at completion. Force calculation is split into clear,
enqueue, and aggregate phases. Destruction explicitly destroys CUDA streams and
graph objects through non-throwing cleanup before ordinary member destruction
releases remaining owners.

Changing the PSF clears the initialized flag, and a context that holds the
manager initializes it again at once. Initialization calls the cleanup
routine first, so a manager can be initialized again. A context moves a manager
to another GPU through `adoptCurrentDevice()`, which also releases the
subscribed forces. Changing the parameters or the PBC leaves the manager
initialized and rebuilds the affected backends lazily. Every initialization,
every box that a caller sets, and every change of the PBC marks the images
(`m_ImagesStale`), and the context centers them and rebuilds the neighbor list
before its next force calculation.

### Internal invariants

The manager relies on these invariants:

- PSF and parameter objects describe the same atom and force-field model.
- `m_BoxDimensions` has three values, either the unset sentinels or finite
  positive lengths.
- Built-in streams, backends, and force arrays are all present when
  `m_IsInitialized` is true, except the direct-space backend while the
  nonbonded distances do not fit, which `m_DirectForceDirty` then records.
- All subscription vectors have the same length.
- Every subscription index describes one force, its stream, force storage,
  energy-virial storage, and tag.
- A cached clear graph refers to the currently active built-in force arrays and
  aggregate stream.
- SHAKE atom and parameter arrays have equal length.
- Component force arrays share a compatible atom count and force stride for
  aggregation and virial calculation.

Mutable public accessors and partial allocation failures can violate several of
these invariants.

### Host/device data flow

Coordinate-charge input is device-resident. Built-in and subscribed forces
write fixed-point device force arrays on their own streams. The aggregate phase
waits for each stream and converts/adds each source into a double-precision
device array on the manager stream.

Energy components are accumulated on the device. An energy-requesting
calculation copies each component energy-virial object to host storage, performs
a device synchronization, launches total-energy kernels on the manager stream,
and synchronizes that stream. Host aggregate energy is transferred only when
explicitly requested by surrounding code.

Virial work uses both host and device storage. `getVirial()` obtains component
arrays, transfers them to host, performs the aggregate sum on the host, and
transfers the result back to the device.

Box setters copy host values and delegate updates to constructed force objects.
The manager adds no explicit global synchronization around that propagation.

### Error boundaries

Native validation uses categorized `ApoCharmmError`. CUDA checks use the CUDA
category. The C ABI guard translates categories to exact `apo_status` values,
catches legacy standard exceptions, and stores a thread-local diagnostic.
Python status functions convert every nonzero status into one
`ApoCharmmError`.

Destruction is isolated through non-throwing native and C ABI cleanup paths.
CUDA destruction errors are not printed or rethrown.

### Extension points

Derived managers may override initialization, configuration propagation, force
calculation, potential-energy output, child-manager access, and composite
identity. The base `addForceManager()` and
`computeAllChildrenPotentialEnergy()` deliberately reject use.

A subscribed force need not derive from a common base class. It must satisfy
the compile-time interface consumed by [ForceView](@ref ForceView), including
`releaseDevice()`, which frees its GPU state when the manager moves to another
GPU, and supply matching stream, fixed-point force, and energy-virial shared
owners. New force types must also provide a stable `contributesVirial` constant.

The Python extension protocol consists of
`_subscribe_to_force_manager()` and `_unsubscribe_from_force_manager()`.
Native wrappers should route both callbacks through status-checked C ABI
functions and retain any collaborators required by the native force.

### Performance-sensitive behavior

Separate CUDA streams allow built-in force components to execute
independently. The cached clear graph reduces repeated force-clearing launch
overhead. Aggregate-force construction currently performs host-side stream
synchronization before each addition. Energy calculation uses a device-wide
synchronization before total-energy kernels. Virial calculation converts
fixed-point force arrays to double and introduces additional stream
synchronizations.

The `getPotentialEnergies()` compatibility path performs device-to-host copies
and a host-side sum. Prefer aggregate energy produced by the normal force
calculation path when possible.

### Relevant tests

- `test/unittests/unittest-forceManager.cpp` covers native defaults,
  validation, copying, initialization, force evaluation, subscriptions, box
  propagation, and error categories. Its CMAP case checks the 1UBQ CMAP energy
  and forces against OpenMM reference values, the bonded gradient against a
  finite difference, and that the CMAP virial does not change under a
  periodic-image shift.
  It also compares the energies and the full virial tensor of a water box and
  a POPC bilayer with CHARMM under P1 and P21 and of the doubled water box
  under P1, and the forces of the water box under both conditions and of the
  bilayer under P21, each through a manager alone. An ion pair whose ions
  interact across an X face is compared with CHARMM under P21 in the same
  way. One case compares the P21 water box with half of its doubled P1 cell,
  and one checks that the P21 reciprocal energy survives force-only calls.
  Three cases cover the shared state: the manager's setters for the PSF, the
  parameters, the box, and the PBC reach its context, the nonbonded distances
  are checked when forces are calculated, and an FFT grid that was never set
  follows the box.
- `test/unittests/unittest-capiForceManager.cpp` covers C ABI ownership,
  validation, output state, status mapping, thread-local diagnostic
  behavior, and output getters that copy the native energy, negated force,
  and virial storage.
- `test/pytest/python_api_force_manager.py` covers Python defaults,
  setter/getter round trips, enum conversion, close behavior, subscription
  retention, output getters, and Python/native exception boundaries.
- `test/pytest/python_api_charmm_context.py` exercises ForceManager through the
  higher-level Python context.
- `examples/energy.py` demonstrates the context-centered energy workflow.
- `examples/geometric_restraint.py` subscribes a restraint and reads the
  aggregate energy and forces through the Python output getters.

### Visible architectural constraints

The current implementation contains mutable accessors that bypass invariants,
a non-transactional initialization
path, a cached graph tied to specific force buffers, and a legacy incomplete
host energy sum. These constraints should be preserved or explicitly resolved
when reorganizing the subsystem.

## Reference

- Native C++: [ForceManager](@ref ForceManager) and [ForceView](@ref ForceView).
- Public C ABI: [apo_force_manager](@ref apo_force_manager),
  [apo_force_manager_create](@ref apo_force_manager_create),
  [apo_force_manager_destroy](@ref apo_force_manager_destroy),
  [apo_force_manager_set_box_dimensions](@ref apo_force_manager_set_box_dimensions),
  [apo_force_manager_get_potential_energy](@ref apo_force_manager_get_potential_energy),
  [apo_force_manager_get_forces](@ref apo_force_manager_get_forces),
  [apo_force_manager_get_virial](@ref apo_force_manager_get_virial), and the
  remaining `apo_force_manager_*` configuration and query functions.
- Related enums: [PBC](@ref PBC) and [apo_pbc](@ref apo_pbc).
- Related native types: `Force` stores component and aggregate device force
  arrays, `CudaEnergyVirial` stores named energy components and virial data,
  [CudaContainer](@ref cuda_container) describes host/device mirrored container
  behavior, and `ForceManagerComposite` is the direct composite-manager
  extension.
- [ApoCharmmError Internals](@ref apocharmm_error_internals) describes native,
  C ABI, and Python error propagation.
