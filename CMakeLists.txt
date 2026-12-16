cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

project(apoCHARMM
  VERSION 1.0.0
  LANGUAGES C CXX CUDA
)

# Only do these if this is the main project, and not if it is included through
# add_subdirectory
if(CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)
  # Generate compile_commands.json by default for tools such as clangd.
  # Useres can disable this with: -DCMAKE_EXPORT_COMPILE_COMMANDS=OFF
  #
  # If an old build directory has an empty cached value, treat that as
  # "not configured" and reset it to the project default.
  if(DEFINED CMAKE_EXPORT_COMPILE_COMMANDS AND
      "${CMAKE_EXPORT_COMPILE_COMMANDS}" STREQUAL "")
    unset(CMAKE_EXPORT_COMPILE_COMMANDS CACHE)
  endif()
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE BOOL
    "Export compile_commands.json for language servers")

  # Specify language standards
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)

  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)

  # CUDA 13 can't compile for compute capabilities below 7.5 (Maxwell, Pascal,
  # and Volta), so the default architectures depend on the toolkit.
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13)
    set(APOCHARMM_DEFAULT_CUDA_ARCHITECTURES "60;70;80;90")
  else()
    set(APOCHARMM_DEFAULT_CUDA_ARCHITECTURES "75;80;90;100;120")
  endif()

  set(APOCHARMM_CUDA_ARCHITECTURES "${APOCHARMM_DEFAULT_CUDA_ARCHITECTURES}"
    CACHE STRING "CUDA architectures to build for"
  )

  # Stop at configure time, rather than in nvcc, when a CUDA 13 build is asked
  # for an architecture it can't compile.
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13)
    set(APOCHARMM_UNSUPPORTED_CUDA_ARCHITECTURES)
    foreach(architecture ${APOCHARMM_CUDA_ARCHITECTURES})
      string(REGEX MATCH "^[0-9]+" compute_capability "${architecture}")
      if(compute_capability AND compute_capability LESS 75)
        list(APPEND APOCHARMM_UNSUPPORTED_CUDA_ARCHITECTURES ${architecture})
      endif()
    endforeach()

    if(APOCHARMM_UNSUPPORTED_CUDA_ARCHITECTURES)
      list(JOIN APOCHARMM_UNSUPPORTED_CUDA_ARCHITECTURES ", " unsupported)
      message(FATAL_ERROR
        "CUDA ${CMAKE_CUDA_COMPILER_VERSION} can't compile for compute "
        "capabilities below 7.5, but APOCHARMM_CUDA_ARCHITECTURES contains "
        "${unsupported}. Build those architectures with CUDA 12.x (12.9 is the "
        "last CUDA 12 release), or remove them from "
        "APOCHARMM_CUDA_ARCHITECTURES."
      )
    endif()
  endif()

  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
  endif()

  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY
    ${apoCHARMM_BINARY_DIR}/bin
  )

  set(CMAKE_LIBRARY_OUTPUT_DIRECTORY
    ${apoCHARMM_BINARY_DIR}/lib
  )

  # Compiler flags
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -Wpedantic")
  set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g3 -O0")
  set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3")
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Wall -Wextra -Wno-deprecated-gpu-targets")
  set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -g3 -G -O0")
  set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O3 -lineinfo")
endif()

# CUDA Toolkit
find_package(CUDAToolkit REQUIRED)
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES OFF)

# Build the C++/CUDA apoCHARMM library
add_subdirectory(${apoCHARMM_SOURCE_DIR}/src)

option(APOCHARMM_ENABLE_PYTHON_API "Build apoCHARMM Python interface (C ABI)" ON)
if(APOCHARMM_ENABLE_PYTHON_API)
  add_subdirectory(${apoCHARMM_SOURCE_DIR}/capi)
endif()

# Register optional tests and documentation only for the top-level project.
if(CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)
  option(APOCHARMM_ENABLE_DOCUMENTATION
    "Enable the apoCHARMM Doxygen documentation target"
    OFF
  )
  if(APOCHARMM_ENABLE_DOCUMENTATION)
    add_subdirectory(${apoCHARMM_SOURCE_DIR}/docs)
  endif()

  include(CTest)

  if(BUILD_TESTING)
    add_subdirectory(${apoCHARMM_SOURCE_DIR}/test)
  endif()
endif()
