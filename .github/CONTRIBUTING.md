# Contributing to apoCHARMM

Bugs, feature requests, and questions go to the
[issue tracker](https://github.com/apocharmm/apocharmm/issues). Changes to the
code and the documentation come in as pull requests, as this page describes.

## Building and Testing

The [Installation](/README.md#installation) and
[Testing and Examples](/README.md#testing-and-examples) sections of the README
show how to build apoCHARMM and run its tests. Before you open a pull request,
build in Release and run every test, which needs a machine with an NVIDIA GPU:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

When a change touches the documentation, a header, a Python module, or an
example script, also build the documentation. The build fails on any Doxygen
warning and writes the warnings to `build/docs/doxygen-warnings.log`:

```bash
cmake -S . -B build -DAPOCHARMM_ENABLE_DOCUMENTATION=ON
cmake --build build --target docs
```

Every pull request also runs the CI workflow on GitHub. It builds the library,
the C ABI, and the tests with CUDA 12.8 and CUDA 13.2, each in Release and in
Debug, compiles every Python file with Python 3.11, and checks the formatting
that the Formatting section describes. GitHub's runners have no GPU, so CI
doesn't run the tests. The ctest summary in the pull request comes from your
own GPU machine. The CI checks must pass before a pull request is merged.

## Pull Requests

Keep each pull request to one topic, such as one fix, one feature, or one
cleanup. Unrelated changes go in pull requests of their own. The pull request
template asks for:

- A summary of what changed and why, with "Closes #N" when the pull request
  resolves an issue.
- The ctest summary line from the Release build, with the build type and the
  GPU model.
- The documentation result: the docs target built with an empty
  `doxygen-warnings.log`, or no effect on the documentation.
- A line for the change in [CHANGELOG.md](/CHANGELOG.md), under Unreleased in
  the section that fits (Added, Changed, Removed, or Fixed), ending with the
  pull request number.

## Formatting

C, C++, and CUDA files follow the repository's [.clang-format](/.clang-format),
applied with clang-format 21.1.8. Python files follow Black 26.3.1 with
[.github/black.toml](/.github/black.toml). clang-format finds `.clang-format`
by itself. Black finds a project's settings only in a `pyproject.toml`, so pass
the file with `--config`:

```bash
clang-format -i src/CharmmContext.cu include/CharmmContext.h
black --config .github/black.toml python/apocharmm/charmm_context.py
```

`test/unittests/catch.hpp` is a vendored copy of Catch2 and is not reformatted.

The Formatting job of the CI workflow runs both tools on every C, C++, CUDA,
and Python file and fails when either would change one. These commands run
the same check from the repository root:

```bash
find include src capi test/unittests -type f \
  \( -name "*.h" -o -name "*.hpp" -o -name "*.cu" -o -name "*.cpp" \) \
  -not -name catch.hpp -exec clang-format --dry-run --Werror {} +
black --check --diff --config .github/black.toml python test/pytest examples
```

CI installs the exact versions listed in `.github/workflows/ci.yml`. Use the
same versions locally. A newer release of either tool comes in through a pull
request of its own, which updates the versions and reformats every file.

## Coding Conventions

The rules for code, tests, and documentation are on the
[Coding Conventions](https://apocharmm.github.io/apocharmm/coding_conventions.html)
page of the Developer Guide. Its source is
[docs/developer_guide/coding_conventions.md](/docs/developer_guide/coding_conventions.md).

## Commit Messages

A commit message starts with a summary in the imperative mood ("Add ...",
"Fix ...") under 72 characters. After a blank line, short sections describe
the change, each a heading followed by "- " bullets wrapped at 72 columns:

```text
Enable constraints and PSF fixed atoms in CharmmContext(ForceManager)

CharmmContext:
- Start every context with holonomic constraints enabled.
- Import the PSF's fixed-atom flags with its charges and masses.

Tests and documentation:
- Check the degree-of-freedom count of each constructor.
```

## License

apoCHARMM is distributed under the BSD 3-clause license in
[LICENSE](/LICENSE), and contributions are accepted under the same license.
