# Changelog

All notable changes to apoCHARMM are documented in this file. The format is
based on [Keep a Changelog](https://keepachangelog.com/en/2.0.0/).

## [Unreleased]

### Added

- `CharmmContext::getCoordinatesVelocitiesRevision()` and
  `CharmmContext::markCoordinatesVelocitiesChanged()`. (#8)
- `.github/CONTRIBUTING.md`, a pull request template, and this changelog.
  (#PR)
- `.clang-format` and `.github/black.toml`, the settings for clang-format and
  Black. (#PR)

### Changed

- The C ABI, the `ctypes` Python package, the CMake-only build, and
  CHARMM-compatible output replace the pybind11-based version tagged
  `pre-merge-2026-12`; the pull request lists the breaking changes. (#5)
- The documentation site has five sections: Getting Started, Examples, User
  Guide, API Reference, and Developer Guide. The example scripts moved from
  `example/` to `examples/`. (#7)
- Assigned velocities come from one random-number sequence that the
  constructors and `setRandomSeed()` seed, so successive assignments continue
  it instead of repeating it. (#8)
- Leapfrog restart files hold the displacement to the next coordinates, as
  CHARMM's do; files from earlier versions still load. (#9)
- The documentation site moved to https://apocharmm.github.io/apocharmm/, and
  the README and the documentation link to apocharmm/apocharmm. (#PR)
- The documentation check runs on every pull request, and the site deploys
  only from apocharmm/apocharmm. (#PR)

### Fixed

- `CharmmContext(ForceManager)`, `apo_charmm_context_create()`, and Python's
  `CharmmContext(force_manager)` enable holonomic constraints and keep the
  PSF's fixed atoms. (#6)
- Corrections to the CharmmContext, ForceManager, ApoCharmmError, Subscriber,
  and CUDA Minimizers pages of the documentation. (#7)
- Velocities and coordinates set on a `CharmmContext` after a leapfrog
  integrator is attached change the trajectory; a heating loop that reassigns
  velocities between `propagate()` calls now works. (#8)
- The leapfrog integrators run in CHARMM's step order: DYNA block N shows step
  N, and a restart exchanged with CHARMM no longer gains or loses a force step.
  (#9)

[Unreleased]: https://github.com/apocharmm/apocharmm/compare/pre-merge-2026-12...HEAD

