# CharmmContext {#charmm_context}

[TOC]

## Purpose

`apocharmm.CharmmContext` holds the state of one molecular system:
coordinates, charges, velocities, masses, the box, the periodic boundary
condition and crystal type, the random seed for velocities, and the
degree-of-freedom count. It evaluates forces through its
[ForceManager](@ref force_manager), and integrators and minimizers work on a
context.

The context is also where a [CharmmPsf](@ref charmm_psf), a
[CharmmParameters](@ref charmm_parameters) set, and the force manager come
together. Once everything the force manager needs is present, the context
initializes it.

## Restrictions

- `PeriodicBoundaryCondition.UNSET` and `CrystalType.UNSET` are unconfigured
  sentinels, not aperiodic systems. Runnable systems use `P1` or `P21`, and a
  Langevin piston or a restart file needs `CUBIC`, `TETRAGONAL`, or
  `ORTHORHOMBIC`.
- The Langevin piston rejects fixed atoms, and the integrators reject a water or
  SHAKE group that is only partly fixed.

## Quick Start

```{.py}
from pathlib import Path

import apocharmm as apo

data = Path("test/data")

parameters = apo.CharmmParameters("toppar/toppar_water_ions.str")
psf = apo.CharmmPsf(data / "waterbox.psf")
coordinates = apo.CharmmCrd(data / "waterbox.crd")

context = apo.CharmmContext(psf, parameters)
context.setCrystalType(apo.CrystalType.CUBIC)
context.setBoxDimensions((50.0, 50.0, 50.0))
context.setCoordinates(coordinates)
context.calculatePotentialEnergy(print_energy=True)
```

Run the example from the repository root. The final call computes forces,
potential energy, and virial and writes a CHARMM-style energy table to standard
output.

## Construction and Required State

There are two ways to construct a context:

1. `CharmmContext(psf, parameters)`. The context creates its own
   `ForceManager`, imports the PSF charges, masses, and fixed atoms, and waits
   for valid box dimensions before force-manager initialization.
2. `CharmmContext(force_manager)`. The context imports the charges, masses,
   and fixed atoms of the manager's PSF and uses the manager's parameters, box,
   periodic boundary condition, and nonbonded settings. A complete
   uninitialized manager is initialized during construction. A force manager
   serves one context, so a manager that another live context uses is refused.

Holonomic constraints are on by default. To run without them, call
`useHolonomicConstraints(False)` at any point before the run, also after an
integrator was attached. An integrator reads the setting at the start of every
`propagate()` call, and a setting that changed since it last read it starts
the trajectory again from the context's coordinates and velocities.

The force manager is complete, and is initialized, when it has a PSF,
parameters, and exactly three finite positive box dimensions. Coordinates are
not required for that, and the periodic boundary condition defaults to `P1`.
`PeriodicBoundaryCondition.UNSET` is rejected by
`setPeriodicBoundaryCondition()`.

Crystal symmetry is independent of periodic-boundary selection and edge lengths.
Call `setCrystalType()` on the context with `CUBIC`, `TETRAGONAL`, or
`ORTHORHOMBIC` before configuring a Langevin piston or reading/writing restart
state. The default `UNSET` is an unusable crystal configuration and does not
select an aperiodic system. Change the type only between completed propagation
calls, with no concurrent context use or subscriber callback in progress.
A cubic box requires equal X, Y, and Z lengths. A tetragonal box requires equal
X and Y lengths. An orthorhombic crystal may also have equal edges and remains
orthorhombic. No type is inferred from the lengths.

The type and the box can be set in either order, because neither setter
consults the other. A Langevin piston checks the pair when it is attached and
when it is initialized, and restart files check it when they are read and
written. The DCD cell record contains the orthogonal lattice matrix rather than
a crystal-type label and does not require a selected type.

For cubic heating followed by orthorhombic dynamics, keep the same context and
call `setCrystalType(ORTHORHOMBIC)` after the heating call finishes. Equal cubic
edge lengths are already valid orthorhombic lengths. If a piston is attached,
explicitly call its `initialize()` before using it again, then configure the
new phase's piston masses; scalar friction is retained unless changed explicitly.
Alternatively, attach a new piston to the context. Reinitializing the existing
integrator preserves its accumulated step count; a newly constructed integrator
starts a separate count. Type selection itself preserves coordinates, atomic velocities,
and random seeds; it does not require regenerating atomic velocities. Piston
initialization rebuilds dependent piston and half-step state. Do not change
the context type from inside a propagation callback.

The nonbonded settings can be made in any order: `setKappa()`, `setCutoff()`,
`setCtonnb()`, `setCtofnb()`, `setFFTGrid()`, `setPmeSplineOrder()`,
`setVdwType()`, and `setPeriodicBoundaryCondition()` can be called before or
after the box. A force calculation requires `ctonnb < ctofnb < cutoff` and a
cutoff of at most half the X box length, and reports values that do not fit.
Settings made before the box build the forces once. An FFT grid that was never
set with `setFFTGrid()` follows the box that `setBoxDimensions()` sets: each
dimension is the largest even number that does not exceed the box length. A
constant-pressure run and a restart file change the box and keep the grid.
These settings are stored in the force manager. `setForceManager()` hands
every one of them that was set to the new manager, also over a value that the
new manager was given itself, so they can be made before or after it, and a
setting that was never made stays as the new manager has it.

Coordinates can be supplied before or after the box and are stored as given.
The next force calculation, minimization, or dynamics run, or the attachment
of an integrator, centers the images and builds the neighbor list, so
coordinates that are read back before it are the ones that were set. Image
centering moves every bond-connected group of atoms whose bounding box has
its center outside the box, which is centered at the origin, to the image
closest to the origin, by as many box lengths as that takes. Under P21, a move
by an odd number of box lengths along X also reflects Y and Z, of the
coordinates, the velocities, the forces, and the displacements that the
attached integrators keep.

The degree-of-freedom count is established by `useHolonomicConstraints()` and is
recomputed automatically after successful force-manager initialization. It is
three per free atom minus the holonomic constraints. The integrators subtract
the net translations that they remove and compute temperatures from their own
count (see [CUDA Integrators](@ref cuda_integrators)).

## Data and Units

The per-atom data use these shapes:

| State | Shape | Component order | Units |
|---|---|---|---|
| Coordinates and charges | `(N, 4)` | `x, y, z, charge` | angstrom, elementary charge |
| Coordinates | `(N, 3)` | `x, y, z` | angstrom |
| Velocities and inverse masses | `(N, 4)` | `vx, vy, vz, 1/mass` | angstrom per AKMA time, reciprocal atomic mass unit |
| Velocities | `(N, 3)` | `vx, vy, vz` | angstrom per AKMA time |
| Masses | `(N,)` | atom order | atomic mass unit |
| Box dimensions | `(3,)` | X, Y, Z | angstrom |
| FFT grid | `(3,)` | X, Y, Z | dimensionless grid points |

`setCoordinates()` accepts a [CharmmCrd](@ref coordinates) or nested rows.
Coordinate-only setters preserve charge. Charge-only setters preserve
coordinates. Velocity-only setters preserve inverse mass. Mass setters store
the reciprocal and preserve velocity.

Temperature uses kelvin. Kappa uses inverse angstroms. Cutoff, `ctonnb`, and
`ctofnb` use angstroms. Volume uses cubic angstroms. Potential energy uses
kilocalories per mole. Force uses kilocalories per mole per angstrom.

`getVelocityMass()` returns inverse mass in the fourth component, not mass.

## Behavior and Limitations

`setCoordinatesCharges()`, `setCoordinates()`, `setBoxDimensions()`, and
`setPeriodicBoundaryCondition()` store their values. The next force
calculation images the groups and rebuilds the neighbor list. Charge-only
changes do not rebuild it.

`assignVelocitiesAtTemperature()` draws from the context's random generator,
so successive calls give new velocities. It does not remove center-of-mass
motion or rescale the result, and fixed atoms receive zero velocity. The
constructors seed the generator with an unpredictable value. `setRandomSeed()`
seeds it again, so setting the same seed repeats the sequence for the same
temperature, masses, and atom order.

An attached integrator starts its next `propagate()` from coordinates and
velocities changed after attachment, by a setter,
`assignVelocitiesAtTemperature()`, or a minimization (see
[CUDA Integrators](@ref cuda_integrators)).

`setFixedAtoms()` fixes the selected atoms (CHARMM `CONS FIX`): each call
replaces the fixed set, and an empty selection frees every atom. A PSF's IMOVE
fields set the starting set. Fixed atoms keep their positions in minimization
(see [CUDA Minimizers](@ref cuda_minimizers)) and dynamics. The context zeroes
their forces after every evaluation, once the virial has been accumulated, and
integrators zero their velocities and displacements before they propagate.
Fixed atoms anchor the system, so the integrators remove no center-of-mass
motion while any atom is fixed; each free atom contributes three degrees of
freedom, and only constraints that involve a free atom are subtracted.
Interactions among fixed
atoms are still computed; they add a constant to the energy and leave the
forces on free atoms unchanged. CHARMM drops the nonbonded pairs between fixed
atoms from its lists, so its energies differ from apoCHARMM's by their constant
contribution. SETTLE cannot constrain a partly fixed water and SHAKE cannot
constrain a group whose hydrogens are only partly fixed, so integrators reject
those configurations; the minimizers accept them, because their SHAKE
iterations weight each atom on its own. `CudaLangevinPistonIntegrator` rejects
fixed atoms, because its pressure coupling rescales every coordinate.

`writeCoordinates()` writes the current coordinates as an extended (`EXT`)
CHARMM coordinate card, with the PSF's residue names, atom names, segment
identifiers, and residue identifiers. Residue numbers advance where the segment
or residue identifier changes, and every weight is zero, since the context
stores no per-atom weights. [CharmmCrd](@ref coordinates) reads the file back.

`calculatePotentialEnergy()` also calculates forces and virial; read them, and
the aggregate energy, through the attached `ForceManager` from
`getForceManager()`.

Configuration setters for kappa, cutoff, `ctonnb`, `ctofnb`, FFT grid, PME
spline order, and van der Waals model pass the value to the force manager. Once
the manager is initialized, a change marks the affected forces, and they are
rebuilt before the next force calculation.

## GPUs

Each context runs on one GPU. When it is constructed, it takes the visible GPU
with the fewest live contexts in the process. On a tie it takes the GPU that is
current for the calling thread, which is GPU 0 unless something selected
another, and otherwise the lowest index. It then prints two lines that name the
GPU, for example:

```text
 GPU> CharmmContext uses CUDA device 1 of 4: NVIDIA A100-SXM4-80GB
 GPU> PCI 0000:41:00.0, compute capability 8.0, 81920 MiB, contexts on it: 2
```

The device number counts the GPUs that the process sees, and the PCI bus
identifier names the physical GPU, as `nvidia-smi` does. The last number counts
the live contexts on that GPU, this one included. The force manager,
integrators, and minimizers attached to the context run on its GPU, and a
restraint runs on the GPU of the force manager it is first used with and follows
that manager when a context moves it. To use a restraint with a force manager on
another GPU, create a new one. A context gives its GPU back when it is
destroyed, that is, once it is closed and no integrator, minimizer, or
subscriber still holds it.

Several contexts in one process therefore spread over the visible GPUs: with two
GPUs, the first two contexts run on GPUs 0 and 1. `CUDA_VISIBLE_DEVICES` selects
the GPUs that a process sees. Slurm sets it to the GPUs that a job requests with
`--gres` or `--gpus`, so a job that asks for two GPUs and builds two contexts
runs one on each. Separate processes do not count each other's contexts, so give
each process its own GPUs with `CUDA_VISIBLE_DEVICES`.

Once contexts run on two or more GPUs, those GPUs wait for their work by
sleeping instead of spinning (blocking synchronization), so the threads that
drive them do not keep the CPU busy while they wait. A process whose contexts
have only ever run on one GPU keeps CUDA's default.

## Related Examples

- [Energy Evaluation](@ref example_energy) builds a context and prints its
  energy.
- [Minimization](@ref example_minimization) fixes atoms with `setFixedAtoms()`
  and writes the result with `writeCoordinates()`.
- [NVE Dynamics with Leapfrog](@ref example_nve_leap_frog) assigns velocities
  and turns on holonomic constraints before attaching an integrator.
- [NPT Dynamics with the Langevin Piston](@ref example_npt_langevin_piston)
  selects the cubic crystal type the piston needs.

## Related Pages

- [ForceManager](@ref force_manager) performs bonded, direct-space, reciprocal,
  and subscribed force calculations.
- [CharmmPsf](@ref charmm_psf) supplies topology, charges, masses, and fixed
  atoms.
- [CharmmParameters](@ref charmm_parameters) supplies force-field parameters.
- [CharmmCrd](@ref coordinates) reads starting coordinates.
- [CUDA Integrators](@ref cuda_integrators) and
  [CUDA Minimizers](@ref cuda_minimizers) work on a context.

## Reference

- Python: [apocharmm.CharmmContext](@ref python_charmm_context),
  [apocharmm.PeriodicBoundaryCondition](@ref python_periodic_boundary_condition),
  [apocharmm.CrystalType](@ref python_crystal_type), and
  [apocharmm.VdwType](@ref python_vdw_type).
- The native class, the C ABI, ownership, errors, and the setup lifecycle:
  [CharmmContext Internals](@ref charmm_context_internals).
