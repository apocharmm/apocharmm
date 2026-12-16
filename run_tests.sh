#!/bin/bash

# Runs the tests registered with CTest in the build directory: all of them by
# default, or only the C++ API or the Python API tests (see --help). Every test
# must pass before a pull request is opened or merged.

set -euo pipefail

show_usage() {
    echo "Usage: $0 [option]"
    echo
    echo "Options:"
    echo "  -a, --all     Run all tests"
    echo "  -c, --cpp     Run only the C++ API tests"
    echo "  -p, --python  Run only the Python API tests"
    echo "  -h, --help    Show this help message"
    echo
    echo "With no option, all tests are run. The tests come from the first of"
    echo "build-cuda<N>-release, build-cuda<N>-debug, and build-cuda<N> that"
    echo "exists, where N is the major version of the nvcc on the PATH, and"
    echo "from build otherwise."
}

# Test the first of build-cuda<N>-release, build-cuda<N>-debug, and
# build-cuda<N> that exists, where N is the major version of the nvcc on the
# PATH, or build when none does. ctest prints the directory it tests.
cuda_major="$(nvcc --version 2> /dev/null | sed -n 's/.*release \([0-9]*\)\..*/\1/p' || true)"
BUILD_DIR="build"
if [ -n "${cuda_major}" ]; then
    for dir in "build-cuda${cuda_major}-release" "build-cuda${cuda_major}-debug" "build-cuda${cuda_major}"; do
        if [ -d "${dir}" ]; then
            BUILD_DIR="${dir}"
            break
        fi
    done
fi

if [ "$#" -eq 0 ]; then
    ctest --test-dir "${BUILD_DIR}" --output-on-failure
    exit 0
fi

if [ "$#" -gt 1 ]; then
    echo "Error: Expected at most one option."
    echo
    show_usage
    exit 1
fi

case "$1" in
    -a|--all)
        ctest --test-dir "${BUILD_DIR}" --output-on-failure
        ;;
    -c|--cpp)
        ctest --test-dir "${BUILD_DIR}" -L cpp_api --output-on-failure
        ;;
    -p|--python)
        ctest --test-dir "${BUILD_DIR}" -L python_api --output-on-failure
        ;;
    -h|--help)
        show_usage
        ;;
    *)
        echo "Error: Unknown option '$1'."
        echo
        show_usage
        exit 1
        ;;
esac
