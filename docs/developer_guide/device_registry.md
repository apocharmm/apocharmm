# DeviceRegistry {#device_registry}

## Purpose

`DeviceRegistry` records the GPUs that a process can see and how many live
[CharmmContext](@ref CharmmContext) objects run on each. A new context asks the
process-wide registry for a GPU and gives its slot back when it is destroyed, so
several contexts in one process spread over the visible GPUs. The registry also
holds the properties of every visible GPU, which the kernel-launch helpers in
`include/cuda_utils.h` read.

`DeviceRegistry` is a native C++ class. The C ABI and the Python package do not
expose it. The report that a new context prints names the GPU it took.

## Quick Start

The following native example builds a registry over three made-up GPUs and
follows its choices:

```cpp
#include "DeviceRegistry.h"

#include <vector>

int main(void) {
  DeviceRegistry registry(std::vector<cudaDeviceProp>(3));

  // No GPU has a context, so the current one, GPU 0, wins the tie.
  const int first = registry.acquireDevice(0);

  // GPUs 1 and 2 have the fewest contexts, and the lower index wins.
  const int second = registry.acquireDevice(0);

  // Once GPU 0 is free again, it has the fewest contexts.
  registry.releaseDevice(first);
  const int third = registry.acquireDevice(1);

  return (first == 0 && second == 1 && third == 0) ? 0 : 1;
}
```

Link the example against apoCHARMM. It returns zero when the choices are as the
comments say, and it needs no GPU, because a registry built from given
properties does no CUDA work.

## Construction and Required State

`getInstance()` returns the process-wide registry. Its first call counts the
visible GPUs with `cudaGetDeviceCount()` and reads their properties with
`cudaGetDeviceProperties()`. C++ runs that initialization once, even if several
threads make the first call. In a process without a visible GPU, that call
raises `ApoCharmmErrorCode::Cuda`.

The constructor takes the properties of every GPU, in CUDA device order, and
starts with no live contexts. Tests use it to check the choice without the GPUs.
An empty table raises `ApoCharmmErrorCode::InvalidArgument`. Copy construction
and copy assignment are deleted.

## Ownership and Lifetime

The process-wide registry lives until the process ends. A context calls
`acquireDevice()` once, when it is constructed (also as a copy), and
`releaseDevice()` once, in its destructor. It records the index it received in
between. Nothing else changes the counts.

## Errors

`getProperties()` and `getNumContexts()` raise
`ApoCharmmErrorCode::InvalidArgument` for an index outside
`[0, getNumDevices())`. `acquireDevice()` lets the lowest index win ties when
the current GPU it is given lies outside that range. `releaseDevice()` ignores
an index outside the range and a GPU without live contexts, and it never throws.

## Important Behavior and Limitations

The choice is the GPU with the fewest live contexts. The search starts from the
current GPU, so the current GPU wins a tie and a process with one context uses
the GPU that its CUDA work would use without the registry. A GPU with fewer
contexts replaces the current GPU, and among several such GPUs the lowest index
wins.

The counts cover one process. Separate processes do not see each other's
contexts, so processes that share a node should each be given their own GPUs
with `CUDA_VISIBLE_DEVICES`.

The registry chooses only when a context is created. A context never moves to
another GPU, and destroying a context does not move others onto the GPU it
freed.

A mutex guards the counts, so contexts may be created and destroyed on several
threads. The properties never change after construction and are read without the
lock.

## Related Subsystems

- [CharmmContext Internals](@ref charmm_context_internals) describes how a
  context takes, reports, and gives back its GPU.
- [CudaContainer](@ref cuda_container) and [DeviceVector](@ref device_vector)
  hold the arrays that live on that GPU.

## Developer Architecture

The class is declared in `include/DeviceRegistry.h` and implemented in
`src/DeviceRegistry.cu`. `current_device_properties()` in `src/cuda_utils.cu`
returns the registry's entry for the current GPU, and the launch helpers in
`include/cuda_utils.h` take their limits from it.

`CharmmContext::acquireDevice()` calls `acquireDevice()` with the calling
thread's current GPU and records the result. Once `getNumDevicesInUse()` reaches
two, it sets `cudaDeviceScheduleBlockingSync` on every GPU with a live context.
It then makes the GPU current and prints the report. A failure after the
registry counted the context gives the slot back.

Placement rules for other hardware layouts belong in `acquireDevice()`. The
contexts only call it.

`test/unittests/unittest-deviceRegistry.cpp` checks the choice on made-up GPUs,
and `test/unittests/unittest-charmmContext.cpp` checks it on the visible ones.

## API Reference

- [DeviceRegistry](@ref DeviceRegistry)
