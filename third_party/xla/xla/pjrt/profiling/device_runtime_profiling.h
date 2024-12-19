/* Copyright 2024 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef XLA_PJRT_PROFILING_DEVICE_RUNTIME_PROFILING_H_
#define XLA_PJRT_PROFILING_DEVICE_RUNTIME_PROFILING_H_

#include <cstdint>
#include <functional>
#include <optional>

#include "xla/pjrt/profiling/device_time_measurement.h"

namespace xla {

// Returns a callback that records the time between `start_time_ns` and the
// execution of the callback as the device time for the given underlying device
// type. Currently only records device time for GPU in internal, non-cloud
// builds.
//
// Is a no-op for non-GPU devices and cloud, OSS builds.
std::function<void()> MaybeRecordDeviceTimeMeasurement(
    uint64_t start_time_ns,
    std::optional<DeviceTimeMeasurement::DeviceType> device_type);

}  // namespace xla
#endif  // XLA_PJRT_PROFILING_DEVICE_RUNTIME_PROFILING_H_
