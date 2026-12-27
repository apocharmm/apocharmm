# Changelog

All notable changes to apoCHARMM are documented in this file. The format is
based on [Keep a Changelog](https://keepachangelog.com/en/2.0.0/).

## [Unreleased]

### Added

- `CharmmContext::getCoordinatesVelocitiesRevision()` and
  `CharmmContext::markCoordinatesVelocitiesChanged()`. (#8)
- `.github/CONTRIBUTING.md`, a pull request template, and this changelog.
  (#10)
- `.clang-format` and `.github/black.toml`, the settings for clang-format and
  Black. (#10)
- A CI workflow that builds the library, the C ABI, and the tests with CUDA
  12.8 and CUDA 13.2, each in Release and in Debug, and compiles every Python
  file with Python 3.11. (#10)
- CUDA 13 builds, for Turing and newer GPUs: the default architectures are
  `75;80;90;100;120` with CUDA 13 and stay `60;70;80;90` with CUDA 12, and a
  CUDA 13 build asked for an architecture below 75 stops at configure time.
  (#10)
- A Formatting check in the CI workflow, which fails when clang-format 21.1.8
  or Black 26.3.1 would change a C, C++, CUDA, or Python file. (#10)
- `APOCHARMM_WARN`, which prints a warning banner and lets the run continue.
  (#11)

### Changed

- The C ABI, the `ctypes` Python package, the CMake-only build, and
  CHARMM-compatible output replace the pybind11-based version tagged
  `pre-merge-2026-12`. The pull request lists the breaking changes. (#5)
- The documentation site has five sections: Getting Started, Examples, User
  Guide, API Reference, and Developer Guide. The example scripts moved from
  `example/` to `examples/`. (#7)
- Assigned velocities come from one random-number sequence that the
  constructors and `setRandomSeed()` seed, so successive assignments continue
  it instead of repeating it. (#8)
- Leapfrog restart files hold the displacement to the next coordinates, as
  CHARMM's do. Files from earlier versions still load. (#9)
- The documentation site moved to https://apocharmm.github.io/apocharmm/, and
  the README and the documentation link to apocharmm/apocharmm. (#10)
- The documentation check runs on every pull request, and the site deploys
  only from apocharmm/apocharmm. (#10)
- Each build directory holds its own `bin/` and `lib/`, so builds with
  different toolkits or build types no longer overwrite each other, and
  `APOCHARMM_LIBRARY_PATH` points to `<build directory>/lib/libapocharmm_c.so`.
  (#10)
- `run_tests.sh` tests the first of `build-cuda<N>-release`,
  `build-cuda<N>-debug`, and `build-cuda<N>` that exists, where `N` is the major
  version of the `nvcc` on the `PATH`, and `build` otherwise. (#10)
- The code names CUDA's vector types through aliases such as `Float4` and
  `Double4`, and builds them with functions such as `MakeDouble3()`, all in
  `include/cuda_utils.h`. With CUDA 13, `Double4` and `LongLong4` are CUDA's
  16-byte-aligned `double4_16a` and `longlong4_16a`, so CUDA 13 builds print no
  deprecation warnings. (#10)
- Every C, C++, CUDA, and Python file is formatted with clang-format 21.1.8
  and Black 26.3.1, except the vendored `test/unittests/catch.hpp`. (#10)
- The launch helpers read each GPU's properties from a table of every visible
  GPU, and `start_gpu()` and its unused helpers are gone. (#11)
- `CharmmPSF` holds no GPU memory, and each `CharmmContext` keeps its own GPU
  copy of the groups. (#11)
- Every new `CharmmContext` takes the GPU with the fewest live contexts and
  prints a report of it, and the objects attached to it run on that GPU. (#11)
- The force, neighbor-list, PME, topology, PDB, and matrix code throws
  `ApoCharmmError` where it used to print a message and call `exit()`, and
  `cufftCheck` does the same for cuFFT failures. (#11)
- `setPmeSplineOrder()` accepts only the spline orders 4, 6, and 8 that the
  PME kernels implement. (#11)
- Every `CharmmContext` has a `ForceManager`, which alone stores the PSF, the
  parameters, the box, and the periodic boundary condition. (#PR)
- The box, cutoff, switching-distance, and crystal-type setters can be called
  in any order. A force calculation checks the distances against the box, and
  the piston and the restart files check the crystal type. (#PR)
- Setters store coordinates, the box, and the periodic boundary condition as
  given. The next force calculation centers the images and rebuilds the
  neighbor list. (#PR)
- An FFT grid that was never set follows every box that `setBoxDimensions()`
  sets. (#PR)
- Image centering follows CHARMM's rule: a group moves when the center of its
  bounding box gets closer to the origin, by as many box lengths as that
  takes. (#PR)
- `setForceManager()` carries the nonbonded settings that were set to the new
  manager. (#PR)
- An integrator follows a holonomic-constraint setting that changes after it
  was attached, and `useHolonomicConstraints()` can be called before the PSF
  is set. (#PR)
- `GeometricRestraintForce` can be used under P21, and the pages of the four
  restraints say how each one behaves there. (#PR)
- Under P21, DCD frames, restart files, and the DYNA crystal lines hold the
  full cell, which is twice the box along X, and restart files name the
  crystal `ORTH`. (#PR)
- Under P21, a restart load accepts `CUBI`, `TETR`, and `ORTH` files, halves
  the cell along X, and converts the cell displacements to the crystal type of
  the context. (#PR)

### Removed

- The neighbor list's self-test routines, which could not be enabled. (#11)
- The unused P21 neighbor-list builder sources and the unused P21 grid-filling
  code. (#PR)
- The copy constructor of `CharmmContext`, the writable `getBoxDimensions()`
  overloads, and the errors for a context without a force manager. (#PR)

### Fixed

- `CharmmContext(ForceManager)`, `apo_charmm_context_create()`, and Python's
  `CharmmContext(force_manager)` enable holonomic constraints and keep the
  PSF's fixed atoms. (#6)
- Corrections to the CharmmContext, ForceManager, ApoCharmmError, Subscriber,
  and CUDA Minimizers pages of the documentation. (#7)
- Velocities and coordinates set on a `CharmmContext` after a leapfrog
  integrator is attached change the trajectory. A heating loop that reassigns
  velocities between `propagate()` calls now works. (#8)
- The leapfrog integrators run in CHARMM's step order: DYNA block N shows step
  N, and a restart exchanged with CHARMM no longer gains or loses a force step.
  (#9)
- Each force manager passes its own direct-space settings to the kernels, so
  two systems in one process no longer compute with each other's box and
  cutoffs, and the clear graph is captured in thread-local mode. (#11)
- Debug builds no longer fail to launch the z-column kernel for systems with
  more than 896 neighbor-list columns. (#11)
- Under P21, the xy, xz, yx, and zx components of the direct-space virial are
  exact for the pairs that cross an x face and use the pair form CHARMM's image
  list keeps, so the full virial tensor matches CHARMM's. (#PR)
- The P21 reciprocal energy is halved only when an energy is computed, so the
  stored term no longer shrinks on force-only evaluations. (#PR)
- The `GRMS` of the `ENER` table divides by three times the number of free
  atoms, as CHARMM does. (#PR)
- A cutoff that the box no longer fits is reported, also after the cutoff or
  the box changed. (#PR)
- A force subscribed to a `ForceManager` receives the double-precision box at
  initialization, as at every box update. (#PR)
- Under P21, image centering reflects the displacements of every attached
  integrator, also velocity Verlet's and also when the context starts the
  centering. Such an integrator must be owned by a `std::shared_ptr`. (#PR)
- A force calculation that follows a restart load centers the images and
  rebuilds the neighbor list. (#PR)

[Unreleased]: https://github.com/apocharmm/apocharmm/compare/pre-merge-2026-12...HEAD
