/* Copyright 2025 The OpenXLA Authors.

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

#ifndef XLA_PJRT_PJRT_STREAM_EXECUTOR_CLIENT_TEST_UTIL_H_
#define XLA_PJRT_PJRT_STREAM_EXECUTOR_CLIENT_TEST_UTIL_H_

#include <memory>
#include <optional>

#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/pjrt/pjrt_stream_executor_client.h"
#include "xla/pjrt/profiling/device_time_measurement.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace test_util {

absl::StatusOr<std::unique_ptr<PjRtStreamExecutorClient>> GetClient();

absl::Status ExecuteWithSameInputBuffer(
    absl::AnyInvocable<void(XlaBuilder&)> set_up_aliases,
    std::optional<xla::DeviceTimeMeasurement::DeviceType> device_type =
        std::nullopt);

}  // namespace test_util
}  // namespace xla

#endif  // XLA_PJRT_PJRT_STREAM_EXECUTOR_CLIENT_TEST_UTIL_H_
