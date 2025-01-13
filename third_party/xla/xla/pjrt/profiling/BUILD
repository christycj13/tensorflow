# Device runtime profiling.
load(
    "//xla/tsl:tsl.bzl",
    "internal_visibility",
)

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = internal_visibility([
        "//learning/brain/tpu/runtime/hal/internal:__subpackages__",
        "//learning/serving/model_servers:__subpackages__",
        "//xla:internal",
    ]),
    licenses = ["notice"],
)

exports_files(
    [
        "device_runtime_profiling.h",
        "device_time_measurement.h",
    ],
    visibility = internal_visibility([
        "//learning/brain/google/runtime:__subpackages__",
        "//learning/brain/tpu/runtime/hal/internal:__subpackages__",
        "//tensorflow:__subpackages__",
    ]),
)

cc_library(
    name = "device_time_measurement",
    hdrs = ["device_time_measurement.h"],
    compatible_with = ["//buildenv/target:non_prod"],
    deps = [
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
    ],
)

cc_library(
    name = "device_runtime_profiling",
    # copybara:comment_begin(oss-only)
    srcs = ["device_runtime_profiling.cc"],
    compatible_with = ["//buildenv/target:non_prod"],
    # copybara:comment_end
    textual_hdrs = ["device_runtime_profiling.h"],
    deps = [
        ":device_time_measurement",
        # copybara:uncomment_begin(google-only)
        # "//learning/brain/google/runtime:device_runtime_profiling",
        # copybara:uncomment_end
    ],
)

cc_library(
    name = "device_runtime_profiling_cc",
    srcs = ["device_runtime_profiling.cc"],
    hdrs = ["device_runtime_profiling.h"],
    deps = [":device_time_measurement"],
)
