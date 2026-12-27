# CharmmContext Internals {#charmm_context_internals}

[TOC]

This page covers the native `CharmmContext` class, the C ABI handle, and their
implementation. Using a context from Python is described on the
[CharmmContext](@ref charmm_context) page.

## Purpose

`CharmmContext` is apoCHARMM's owner and coordinator for mutable molecular
state. It stores coordinates, charges, velocities, inverse masses, the crystal
type, random-velocity state, and degree-of-freedom bookkeeping. It delegates
bonded, direct-space, reciprocal, and subscribed-force calculations to its
[ForceManager](@ref ForceManager), which also stores the PSF, the parameters,
the box, and the periodic boundary condition (see the section State Shared
with the ForceManager).

Use a context whenever force calculation or integration requires one coherent
set of molecular state. The context is also the point at which a
[CharmmPSF](@ref CharmmPSF), [CharmmParameters](@ref CharmmParameters), and
[ForceManager](@ref ForceManager) are reconciled and, once all required state is
available, initialized.

The subsystem is exposed through native C++, the public C ABI, and Python.

## Native C++ Usage

The direct native equivalent of the Python Quick Start is:

```cpp
#include "CharmmContext.h"
#include "CharmmCrd.h"
#include "CharmmPSF.h"
#include "CharmmParameters.h"
#include "Crystal.h"

#include <memory>

int main() {
  auto parameters =
      std::make_shared<CharmmParameters>("toppar/toppar_water_ions.str");
  auto psf = std::make_shared<CharmmPSF>("test/data/waterbox.psf");
  auto coordinates =
      std::make_shared<CharmmCrd>("test/data/waterbox.crd");

  auto context = std::make_shared<CharmmContext>(psf, parameters);
  context->setCrystalType(CRYSTAL::CUBIC);
  context->setBoxDimensions({50.0, 50.0, 50.0});
  context->setCoordinates(coordinates);
  context->calculatePotentialEnergy(false, true);

  return 0;
}
```

Constructing the native context with `std::make_shared` permits it to establish
the force manager's weak backlink.

## Construction and Required State

Native C++ also exposes a default constructor for incremental setup. It creates
an empty `ForceManager`, so every context has a manager. The C ABI and Python
wrapper do not expose that path. Holonomic constraints are on by default: all
three constructors enable them.

The force manager is considered complete when it has all of the following:

- a `CharmmPSF`,
- `CharmmParameters`,
- exactly three finite positive box dimensions.

The current completeness predicate does not require coordinates or an explicit
periodic-boundary setter. A normal force manager supplies `PBC::P1` by default.

`PBC::UNSET`, `APO_PBC_UNSET`, and `PeriodicBoundaryCondition.UNSET` represent
the same invalid, unconfigured sentinel. They do not select an aperiodic system.
The native, C ABI, and Python periodic-boundary setters reject this value;
runnable configurations use `P1` or `P21`.

The remaining construction rules (crystal types, configuration order,
coordinates, and the degree-of-freedom count) are on the
[CharmmContext](@ref charmm_context) page.

## GPU

Every constructor starts by taking a GPU for the context in `acquireDevice()`.
The [DeviceRegistry](@ref device_registry) chooses
the visible GPU with the fewest live contexts, preferring the calling thread's
current GPU and then the lowest index on a tie, and counts the context there.
The context records the index, turns on `cudaDeviceScheduleBlockingSync` on
every GPU with a live context once two or more GPUs have contexts, makes its GPU
current, and writes the two-line report that the
[CharmmContext](@ref charmm_context) page shows to `std::cout` in one write. A
failure after the registry counted the context gives the slot back, and so does
the destructor. The default constructor, to which the others delegate, takes the
GPU inside a `ContextSetup` timer scope, so the first CUDA initialization of a
process counts there.

`makeDeviceCurrent()` makes the recorded GPU current again. Every context method
that does CUDA work calls it first, and so do the integrators, the minimizers,
and the two C ABI functions that copy context arrays themselves. The force
manager records the GPU it was initialized on and makes it current with its own
`ForceManager::makeDeviceCurrent()`. Nothing restores the previous GPU
afterwards.

A context cannot be copied or assigned, because it owns its GPU slot, the
arrays on that GPU, and a force manager that serves it alone.

A force manager serves one context. `setForceManager()` rejects a manager whose
backlink names another live context. A manager initialized on another GPU frees
its GPU state and that of its subscribed forces
(`ForceManager::adoptCurrentDevice()`), and the context then initializes it
again on its own GPU (see
[ForceManager Internals](@ref force_manager_internals)). A constructor cannot
store the manager's backlink, because `weak_from_this()` is empty during
construction. The next call of a setter that reconciles the context with its
manager (`setPrm()`, `setPsf()`, `setForceManager()`, `setBoxDimensions()`,
`setPeriodicBoundaryCondition()`, `setCoordinates()`, or
`setCoordinatesCharges()`) stores it, as do `getForceManager()` and
`linkBackForceManager()`, which the C ABI create functions call right after
construction. The manager that `setForceManager()` replaces loses its backlink.

## Ownership and Lifetime

Native `CharmmContext` stores a shared owner of its force manager, which stores
the shared owners of the PSF and the parameter set. The force manager stores
only a weak reference back to the context, so the normal ownership graph has no
cycle:

```text
CharmmContext
  `-- shared_ptr --> ForceManager
                         |-- shared_ptr --> CharmmPSF
                         |-- shared_ptr --> CharmmParameters
                         `-- weak_ptr --> CharmmContext
```

Copy construction and copy assignment are deleted (see the GPU section). Use
`setCrystalType()` to change symmetry on a live context between phases.

A caller changes the box through `setBoxDimensions()`, on the context or on
its manager, and an integrator through its own box update (see the section
State Shared with the ForceManager). Piston and restart operations check the
current dimensions against the crystal type before consuming them.

Native collaborator getters return copied `std::shared_ptr` instances. The
returned owner can keep that collaborator alive after the context is destroyed.

The C ABI `apo_charmm_context` handle owns a shared native context and retains
shared native collaborator references. Constructor and setter input handles are
borrowed; the C handle itself is not retained. After a successful operation, the
caller may destroy the source collaborator handle without invalidating the
context.

`apo_charmm_context_get_force_manager()` allocates a newly owned C handle that
shares the existing native manager. Release it with
`apo_force_manager_destroy()`. Release a context handle with
`apo_charmm_context_destroy()`. Context destruction accepts `NULL` and is
non-throwing.

The Python wrapper owns its context C handle and retains the collaborator
wrappers supplied during construction or setter calls. `close()` is idempotent,
and the wrapper supports `with` statements. Array inputs are copied into
temporary C buffers and are never retained. Array outputs are new Python
containers.

Native container and topology getters that return references are borrowed
aliases. Their lifetime ends when the owning context or collaborator is
destroyed. Reallocation or structural mutation can invalidate previously
borrowed elements, iterators, and device pointers.

## State Shared with the ForceManager

The PSF, the parameters, the box, and the periodic boundary condition are
stored once, in the force manager. `getPsf()`, `getPrm()`,
`getBoxDimensions()`, `getPeriodicBoundaryCondition()`, and `getVolume()` read
them there. The context stores what only it needs: the atom count, the charges
and masses in its atom arrays, the fixed atoms, the device copy of the PSF
groups, and the crystal type.

Each of the four has one setter that does the work, the context's. `setPsf()`
checks the atom count and imports the charges, masses, fixed atoms, and
groups, and the other three add nothing of their own. Each stores the value in
the manager and initializes a manager that the value completes. The context
stores through `ForceManager::applyPsf()`, `applyPrm()`,
`applyBoxDimensions()`, and `applyPeriodicBoundaryCondition()`, which are
private to the manager and open to `CharmmContext` as a friend.

The manager's public setters for the four (`setPsf()`, `addPsf()`, `setPrm()`,
`addPrm()`, `setBoxDimensions()`, and `setPeriodicBoundaryCondition()`) run
the manager's own check and then call the context's setter through the
backlink. A change made on the manager is therefore the same as a change made
on the context, a value that a check rejects leaves both objects unchanged,
and a value that the manager itself rejects gives the same message with and
without a context.

A manager without a backlink to the context that holds it stores the value
itself. That is a manager that no context holds, the manager of a
stack-allocated or uniquely owned context, and the manager of a shared context
between its construction and the first call that stores the backlink. The
context still reads the stored value, and the next context setter initializes
a manager that became complete and imports the atom data again when the atom
count changed.

`setForceManager()` replaces the manager. The PSF, the parameters, and the box
of the replaced manager are stored in the new one, and so is its periodic
boundary condition when one was ever set on it. A value that the replaced
manager lacks stays as the new manager has it. The nonbonded settings (kappa,
the cutoff, the switching distances, the FFT grid, the spline order, and the
van der Waals model) follow the same rule. Each manager records which of them
were set, through the context or directly and also to the value it already
had (`m_HasKappa`, `m_HasCutoff`, `m_HasCtonnb`, `m_HasCtofnb`,
`m_HasFFTGrid`, `m_HasPmeSplineOrder`, and `m_HasVdwType`, next to
`m_HasPbc`). A setting that was set on the replaced manager goes to the new
one through the new one's setter, also over a value that the new manager was
given itself, and a setting that was never set stays as the new manager has
it. A setting made through the context therefore ends the same whether it was
made before or after `setForceManager()`. The copy constructor of the manager
copies the records.

The parameters, the box, the periodic boundary condition, the crystal type,
the nonbonded settings, and the holonomic-constraint setting can be set in any
order, and the coordinates at any point once the PSF has set the atom count.
None of these setters checks its value against another of these settings, and
whatever depends on several values is done where they are used:

- `ForceManager::initialize()` runs as soon as the PSF, the parameters, and
  the box exist, in whatever order they arrive.
- The force manager marks the images when it is initialized, when a caller
  sets its box, and when its periodic boundary condition changes. The context
  marks them when coordinates are set, when the manager is replaced, and when
  an integrator has loaded a restart file. The coordinate setters and the
  load do so through the private `markImages()`, which also records that the
  context holds coordinates.
  `calculateForces()` and `calculatePotentialEnergy()` center marked images
  and rebuild the neighbor list before they evaluate, so coordinates that are
  read back earlier are the ones that were set. The integrators center marked
  images before a start-up and before every step, because a force calculation
  inside a step must not move the coordinates, and `minimize()` centers at its
  start.
- A force calculation rebuilds every force that a setter marked and checks
  that `ctonnb < ctofnb < cutoff` holds and that the cutoff does not exceed
  half the X box length.
- `requireCrystalBox()` checks the crystal type against the box for the
  Langevin piston and for the restart reader and writer.
- An FFT grid that was never set follows the box that a caller sets. The
  integrators change the box through `CudaIntegrator::updateBoxDimensions()`,
  which keeps the grid and leaves the images to the integrator's schedule, so
  a constant-pressure run keeps its grid and a restart load keeps the grid of
  the context.
- `useHolonomicConstraints()` stores its setting and counts the degrees of
  freedom once the context has the atoms of a PSF. The setters count again
  once the manager is initialized. An integrator compares the setting with
  the one it last read at the start of `propagate()`, `initialize()`, and
  `initializeFromRestartFile()` and builds or releases its constraint helper
  there. A change that `propagate()` finds also starts the trajectory again
  from the context's coordinates and velocities. The minimizers read the
  setting at the start of `minimize()`.

Two rules about order remain. Per-atom data need the atom count, which the
PSF sets, and a later PSF replaces charges, masses, and fixed atoms. An
integrator is attached once the force manager is initialized, that is, after
the PSF, the parameters, and the box: it sizes its arrays for the atom count
and calculates the forces of its start-up state then, and a Langevin piston
reads the crystal type and the box (see
[CUDA Integrators Internals](@ref cuda_integrators_internals)). The
holonomic-constraint setting and the nonbonded settings are no longer among
them: the integrators and the minimizers follow the first at the start of a
run or a minimization, and `setForceManager()` carries the second.

## Data

The principal per-atom layouts are:

| State | Native record | Python/C shape | Component order | Units |
|---|---|---|---|---|
| Coordinates and charges | `Float4` and `Double4` | `(N, 4)` | `x, y, z, charge` | angstrom, elementary charge |
| Coordinates | `Double3` input | `(N, 3)` | `x, y, z` | angstrom |
| Velocities and inverse masses | `Double4` | `(N, 4)` | `vx, vy, vz, 1/mass` | angstrom per AKMA time, reciprocal atomic mass unit |
| Velocities | `Double3` input | `(N, 3)` | `vx, vy, vz` | angstrom per AKMA time |
| Masses | scalar input | `(N,)` | atom order | atomic mass unit |
| Box dimensions | scalar vector | `(3,)` | X, Y, Z | angstrom |
| FFT grid | integer vector | `(3,)` | X, Y, Z | dimensionless grid points |

The context keeps coordinate/charge data in both single and double precision.
Normal setters update both host mirrors and transfer both arrays to device.
Velocity and inverse-mass setters update their host mirror and transfer it to
device.

The exact public interpretation and component order of the nine-element
virial-related containers are not established by the current subsystem
implementation.

The C ABI function named `apo_charmm_context_get_velocity_mass()` and Python
method named `getVelocityMass()` return inverse mass in the fourth component,
not mass.

## Errors

### Native C++

Verified native failures use [ApoCharmmError](@ref ApoCharmmError) and the
following codes:

- `ApoCharmmErrorCode::InvalidArgument` for null collaborators, invalid counts
  and shapes, invalid scalar ranges, atom-count mismatches, and unsupported
  configuration values.
- `ApoCharmmErrorCode::NotInitialized` when required atom, PSF, force-manager,
  box, velocity, or degree-of-freedom state is absent.
- `ApoCharmmErrorCode::NotImplemented` for force reset mode and
  composite-manager energy-table printing.
- `ApoCharmmErrorCode::Runtime` for CHARMM velocity-file open, read, and parse
  failures and other explicitly categorized runtime conditions.
- `ApoCharmmErrorCode::Cuda` for checked CUDA allocation, transfer, launch,
  stream, and synchronization failures.

`calculatePotentialEnergy(..., true)` can also propagate `std::out_of_range` if
a named energy component required by the formatter is absent.

Mutating operations are not transactional. An exception from a later CUDA or
initialization step does not guarantee rollback of earlier host-side changes.

### C ABI

Every status-returning entry point catches native exceptions. Native error codes
map to the corresponding `apo_status`; `std::invalid_argument` maps to
`APO_STATUS_INVALID_ARGUMENT`; other exceptions map to
`APO_STATUS_RUNTIME_ERROR`.

Each status call clears the current thread's previous diagnostic at entry. On
failure, `apo_last_error()` returns the current thread's diagnostic until the
next C ABI call on that thread or thread exit. Successful destruction is an
exception: the non-throwing destroy guard does not clear a stale diagnostic.

Owned-handle output slots are set to `NULL` before later validation. Scalar and
buffer outputs are written only after their direct validation and required
native transfer succeeds.

### Python

Python performs wrapper-level type, shape, enum, path, and uint64 checks before
calling the C ABI. Those checks raise `TypeError` or `ValueError`. Access to a
closed wrapper raises `RuntimeError`. Every nonzero native status is raised as
`ApoCharmmError` with the operation label and native diagnostic preserved.

## Important Behavior and Limitations

`setCoordinatesCharges()` and `setCoordinates()` transfer coordinate mirrors to
device and mark the images. The next force calculation images the groups and
rebuilds the neighbor list. Charge-only changes do not rebuild it.

`getCoordinatesVelocitiesRevision()` counts the coordinate and velocity changes
made through the context: every coordinate and velocity setter,
`assignVelocitiesAtTemperature()`, and `markCoordinatesVelocitiesChanged()`
increase it. Dynamics steps, integrator start-ups and restart loads, image
centering, and force evaluations leave it unchanged. An attached integrator
compares it with the value it last saw and, on a change, starts its next run
from the context's coordinates and velocities (see
[CUDA Integrators Internals](@ref cuda_integrators_internals)). Both functions
are native only, like `getFixedAtomsRevision()`; the C ABI and Python have no
counterpart.

`assignVelocitiesAtTemperature()` draws from the context's `std::mt19937`. The
PSF/parameter and force-manager constructors seed it from `std::random_device`
through `setRandomSeed()`, and the default constructor seeds it with zero.

`imageCentering()` mutates device storage only. It can change double-precision
coordinates, single-precision coordinates, velocity components, force
components, and the displacements of the registered integrators. It finishes
with a device-wide synchronization, but it does not update host mirrors.
Transfer affected containers from device before reading their host arrays.

The image-centering kernel treats each PSF group as one inclusive contiguous
atom-index range. It takes the center of the group's bounding box, in double
precision from the double-precision coordinates, and along each axis the whole
number of box lengths nearest to that center. The group moves along an axis by
that many box lengths only when the move brings its center strictly closer to
the origin. One call therefore brings a group back from any distance, and a
center that lies exactly on a box face stays. The single-precision
coordinates of a moved group are converted from its new double-precision ones.
The kernel reads the context's device copy of the groups, `getGroups()`, which
the context makes whenever it takes a PSF.

The bounding-box center and the strict test are those of CHARMM's image
centering (`PROCATOMS`). CHARMM differs in these points. It applies one of its
listed image transformations per update, the one that brings the center
closest, so a group that is several box lengths away comes back over several
updates there and in one call here. It compares whole distances, so when a
center lies exactly on a face while the group moves along another axis, its
list order decides whether the group also crosses that face, and here the
group stays on its side. Its `IMAGE` command chooses the atoms, the unit that
moves as a whole (segment, residue, group, or atom), and the point that the
images are centered on. Here every set of atoms that bonds connect moves as a
whole, and the point is the origin.

Under `PBC::P21`, a move by an odd number of box lengths along X is a screw
operation. It also reflects the Y and Z coordinates of the group, before its
moves along Y and Z are chosen, and the Y and Z components of its velocities
and forces. The integrators keep displacements between steps, which must be
reflected with them. The context therefore holds its integrators in
`m_Integrators`, a list of `std::weak_ptr<CudaIntegrator>`.
`CudaIntegrator::setCharmmContext()` adds the integrator through the private
`registerIntegrator()` as the last step of a successful attachment. At every
centering, `imageCentering()` locks each entry and drops the entries of
destroyed integrators. Under P21 it asks each live integrator for its arrays
through the protected virtual `CudaIntegrator::getImageCenteringArrays()` and
passes those device pointers by value to the kernel. No pointer is stored, so
an array may be resized between two centerings, and the context neither owns
an integrator nor keeps it alive. One launch takes eight arrays. With more,
the launches before the last one only reflect their arrays, with the test of
the last launch on the coordinates that only it moves. Whichever object starts
a centering, the context in a force calculation or an integrator on its update
schedule, the same launches reflect the same arrays. An integrator that no
`std::shared_ptr` owns has no weak pointer and cannot be held, so
`propagate()` rejects it under P21.

`calculatePotentialEnergy()` also calculates forces and virial; read them, and
the aggregate energy, through the attached `ForceManager`. In the Python
wrapper, reset mode is always disabled. Native and C ABI callers can pass reset
explicitly, but the current force manager reports
`ApoCharmmErrorCode::NotImplemented` or `APO_STATUS_NOT_IMPLEMENTED` when it is
enabled.

The mutable C++ container accessors intentionally bypass context invariants.
They do not synchronize mirrors, update state flags, rebuild neighbor lists, or
advance the coordinate and velocity revision. Code other than an integrator
that moves coordinates or changes velocities through them, as the minimizers
do, calls `markCoordinatesVelocitiesChanged()`.

The subsystem has no internal locking. External synchronization is required for
concurrent use, including concurrent access through returned collaborators or
mutable storage aliases.

## Developer Architecture

The public native class is declared in `include/CharmmContext.h` and implemented
in `src/CharmmContext.cu`. The implementation owns context-local CUDA
containers, performs velocity generation, and coordinates force-manager
initialization and neighbor-list state.

The public C ABI is declared in
`capi/include/apocharmm_c/CharmmContext.h`. Its private ownership payload is
defined in `capi/private_include/apocharmm_c/detail/CharmmContextHandle.h`, and
entry points are implemented in `capi/src/apocharmm_c/CharmmContext.cpp`. Every
status entry point uses the shared C ABI guard and validation helpers.
Constructor and force-manager output functions clear owned-handle output slots
before later validation.

The Python wrapper is `python/apocharmm/charmm_context.py`. It initializes
`ctypes` prototypes lazily, normalizes enums and paths, converts nested rows to
flat buffers, and retains Python collaborators. It deliberately exposes only a
subset of the native context: imaging, neighbor-list reset, direct force
access, virial access, and mutable native containers are not currently public
Python methods.

The setup lifecycle is:

```text
set a value or take a manager
        |
        v
store the value in the ForceManager
        |
        v
complete state? -- no --> remain uninitialized
        |
       yes
        |
        v
ForceManager::initialize()
        |
        v
import the atom data of the manager's PSF
        |
        v
recompute degrees of freedom
        |
        v
next force calculation: center marked images, rebuild the neighbor list and
the marked forces, check the nonbonded distances
```

The force-manager backlink is established with
`CharmmContext::weak_from_this()`. A stack-allocated or uniquely owned native
context therefore cannot establish the backlink, although it can still retain
and call its force manager. Its manager then stores a PSF, parameters, a box,
or a PBC that is set on the manager without telling the context.

Coordinate setters update host mirrors, enqueue their `CudaContainer` uploads
on the legacy default stream, which orders them before later work on every
blocking stream, and synchronize that stream before returning. Image centering
runs on the default stream and calls `cudaDeviceSynchronize()`. Force
calculation itself uses the force-manager's bonded, reciprocal, direct, and
aggregation streams.

Extension work should preserve these boundaries:

- Native public contracts belong in `include/CharmmContext.h`.
- Algorithms and synchronization constraints belong in
  `src/CharmmContext.cu`.
- New C ABI functions must validate borrowed handles and outputs, use the
  standard guard, define ownership, and preserve output state on failure.
- New Python methods must configure one status prototype, preserve required
  collaborator lifetimes, expose Python-native shapes, and distinguish
  wrapper-side `TypeError` or `ValueError` from native `ApoCharmmError`.
- Any operation that changes coordinates or velocities must define whether it
  transfers mirrors, images coordinates, invalidates or rebuilds the neighbor
  list, and advances the coordinate and velocity revision.
- A setter stores its value and does not depend on another setting. A value
  that changes force configuration after initialization marks the affected
  force objects for rebuilding, and a check across several settings belongs
  where they are used.

Relevant tests are:

- `test/unittests/unittest-charmmContext.cpp`;
- `test/unittests/unittest-capiCharmmContext.cpp`;
- `test/pytest/python_api_charmm_context.py`;
- the setup and force-manager tests exercised indirectly by those files.

`examples/energy.py` is the current user-facing energy-evaluation example.

Visible architectural constraints include nontransactional state transitions
and mutable invariant escape hatches.

## Reference

- Native C++: [CharmmContext](@ref CharmmContext), [PBC](@ref PBC), and
  [CRYSTAL](@ref CRYSTAL).
- Public C ABI: [apo_charmm_context](@ref apo_charmm_context),
  `apo_charmm_context_create()`,
  `apo_charmm_context_create_from_psf_parameters()`, and the
  `apo_charmm_context_*` functions in
  `capi/include/apocharmm_c/CharmmContext.h`.
- Related subsystems: [ForceManager Internals](@ref force_manager_internals),
  [DeviceRegistry](@ref device_registry) for the GPU choice,
  [CharmmPSF Internals](@ref charmm_psf_internals) for the topology, charges,
  masses, groups, bonds, water records, and exclusions,
  [CharmmParameters Internals](@ref charmm_parameters_internals),
  [CudaContainer](@ref cuda_container) for the context's paired host/device
  arrays, mirror coherence, transfers, synchronization, and reference
  invalidation, and [ApoCharmmError Internals](@ref apocharmm_error_internals)
  for native error codes and diagnostics.
