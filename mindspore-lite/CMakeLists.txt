cmake_minimum_required(VERSION 3.12)
project(MindSpore-Lite LANGUAGES C CXX ASM)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

set(BUILD_LITE "on")
add_compile_definitions(BUILD_LITE)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/secure_option.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/compile_link_option.cmake)

# =================================== [Lite build options] ===================================
# === part 1. basic options ===
# kernel
option(MSLITE_ENABLE_SSE "enable SSE instruction set, only x86_64 support" off)
option(MSLITE_ENABLE_AVX "enable AVX instruction set, only x86_64 support" off)
option(MSLITE_ENABLE_AVX512 "enable AVX512 instruction set, only x86_64 support" off)
option(MSLITE_ENABLE_SET_FLUSH "enable setting flush zero mode for intel instruction set, only x86_64 support" on)

option(MSLITE_ENABLE_FP16 "Whether to compile Fp16 operator" off)
option(MSLITE_ENABLE_INT8 "Whether to compile Int8 operator" on)

option(MSLITE_ENABLE_STRING_KERNEL "enable string kernel" on)
option(MSLITE_ENABLE_HIGH_PERFORMANCE "enable high performance" off)
option(MSLITE_ENABLE_SPARSE_COMPUTE "enable sparse kernel" off)

# runtime
option(MSLITE_ENABLE_MINDRT "enable mindrt use" on)
option(MSLITE_ENABLE_CONTROLFLOW "enable tensorlist" on)

option(MSLITE_ENABLE_DELEGATE "enable delegate use" on)
option(MSLITE_ENABLE_CUSTOM_KERNEL "enable extend kernel registry" on)
option(MSLITE_ENABLE_KERNEL_EXECUTOR "enable kernel executor" off)
set(MSLITE_ENABLE_GRAPH_KERNEL off)

option(MSLITE_ENABLE_RUNTIME_CONVERT "enable runtime convert" off)
option(MSLITE_ENABLE_RUNTIME_PASS "enable runtime pass" on)

option(MSLITE_ENABLE_BFC_MEMORY "enable distribute BFC memory" off)

option(MSLITE_ENABLE_RUNTIME_GLOG "enable runtime glog" off)
option(MSLITE_ENABLE_MODEL_PRE_INFERENCE "enable model do pre-inference when Build interface is called" on)

# tools
option(MSLITE_ENABLE_CONVERTER "enable converter" on)
option(MSLITE_ENABLE_TOOLS "enable tools" on)
set(MSLITE_MICRO_PLATFORM "auto" CACHE STRING "Platform of micro static library micro static, \
    currently supported : cortex-m7/cortex-m4/cortex-m33/auto")
option(MSLITE_ENABLE_CONVERT_PYTORCH_MODEL "enable to convert pytorch model" off)
option(MSLITE_ENABLE_FAST_HASH_TABLE "enable fast hash table" ON)
option(MSLITE_ENABLE_CROPPER "enable cropper" on)

# pre/post process
option(MSLITE_ENABLE_OPENCV "enable opencv" on)

# tests
option(MSLITE_ENABLE_TESTCASES "enable testcase" off)
option(MSLITE_ENABLE_COVERAGE "enable code coverage" off)

# third-party dependency source
option(MSLITE_ENABLE_GITEE_MIRROR "enable download third_party from gitee mirror" off)

# compile
option(MSLITE_ENABLE_W_NO_ERROR "enable W_NO_ERROR" off)

# === part 2. device-only options ===

# backends
set(MSLITE_GPU_BACKEND "" CACHE STRING "enable gpu backend, \
    opencl only support arm64 and x86_64 , opencl/off")
option(MSLITE_ENABLE_COREML "enable coreML, only apple ios devices support" off)
option(MSLITE_ENABLE_NPU "enable npu, only arm64 or arm32 support" off)

# runtime
option(MSLITE_TARGET_RISCV "target riscv32" off)
option(MSLITE_ENABLE_TRAIN "enable train" on)
option(MSLITE_ENABLE_WEIGHT_DECODE "enable weight decode" on)

# supported custom platform
option(MSLITE_TARGET_SITEAI "enable simple inference (prune unified-runtime executor/decomposer/ops, no pybind11)" off)
set(MSLITE_REGISTRY_DEVICE "off" CACHE STRING "Compile Mindspore Lite that supports specific devices, \
    currently supported devices: Hi3516D/Hi3519A/Hi3559A/SD3403")

# === part 3. cloud-only options ===

# backends
option(MSLITE_ENABLE_ACL "enable ACL" off)
option(MSLITE_ENABLE_ACL_QUANT_PARAM "enable ACL_QUANT_PARAM" off)

# runtime
option(MSLITE_ENABLE_SHARING_MODEL_WEIGHT "enable sharing model weight" off)
option(MSLITE_ENABLE_DYNAMIC_THREAD_DISTRIBUTE "enable distribute thread dynamically" off)
option(MSLITE_ENABLE_AUTO_PARALLEL "enable automatic parallelism" on)
option(MSLITE_ENABLE_CLOUD_FUSION_INFERENCE "enable cloud and device fusion inference architecture" off)
option(MSLITE_ENABLE_CLOUD_INFERENCE "alias to MSLITE_ENABLE_CLOUD_FUSION_INFERENCE" off)

# archives
option(MSLITE_ENABLE_PACKAGE_WHEEL "enable package python wheel" off)

# ============================ [Lite build env] ============================
option(ENABLE_VERBOSE "" off)
set(VERSION_STR "2.4.0" CACHE STRING "get from version")

add_definitions(-DVERSION_STR=\"${VERSION_STR}\")
set(TOP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../")

if(MACHINE_LINUX_ARM64)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -march=armv8-a+fp16")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=armv8-a+fp16")
endif()

if(DEFINED ENV{MSLITE_ENABLE_CLOUD_FUSION_INFERENCE})
    set(MSLITE_ENABLE_CLOUD_FUSION_INFERENCE $ENV{MSLITE_ENABLE_CLOUD_FUSION_INFERENCE})
endif()

if(DEFINED ENV{MSLITE_TARGET_RISCV})
    set(MSLITE_TARGET_RISCV $ENV{MSLITE_TARGET_RISCV})
endif()

if(MSLITE_TARGET_RISCV)
    add_definitions(-DMSLITE_TARGET_RISCV)
endif()

if(DEFINED ENV{MSLITE_ENABLE_CLOUD_INFERENCE})
    set(MSLITE_ENABLE_CLOUD_INFERENCE $ENV{MSLITE_ENABLE_CLOUD_INFERENCE})
endif()

if(DEFINED ENV{MSLITE_REGISTRY_DEVICE})
    set(MSLITE_REGISTRY_DEVICE $ENV{MSLITE_REGISTRY_DEVICE})
endif()
if(DEFINED ENV{MSLITE_USE_CXX_ABI})
    set(MSLITE_USE_CXX_ABI $ENV{MSLITE_USE_CXX_ABI})
endif()
if(DEFINED ENV{MSLITE_MICRO_PLATFORM})
    set(MSLITE_MICRO_PLATFORM $ENV{MSLITE_MICRO_PLATFORM})
endif()
if(DEFINED ENV{MSLITE_ENABLE_NPU})
    set(MSLITE_ENABLE_NPU $ENV{MSLITE_ENABLE_NPU})
endif()
if(DEFINED ENV{MSLITE_ENABLE_COREML})
    set(MSLITE_ENABLE_COREML $ENV{MSLITE_ENABLE_COREML})
endif()
if(DEFINED ENV{MSLITE_ENABLE_TRAIN})
    set(MSLITE_ENABLE_TRAIN $ENV{MSLITE_ENABLE_TRAIN})
endif()
if(DEFINED ENV{MSLITE_GPU_BACKEND})
    set(MSLITE_GPU_BACKEND $ENV{MSLITE_GPU_BACKEND})
endif()

if(MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE)
    set(MSLITE_ENABLE_TRAIN OFF)
endif()


if(MSLITE_ENABLE_SERVER_INFERENCE OR MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE)
    set(MSLITE_ENABLE_DYNAMIC_THREAD_DISTRIBUTE on)
    set(MSLITE_ENABLE_BFC_MEMORY on)
    set(MSLITE_ENABLE_SHARING_MODEL_WEIGHT on)
    set(MSLITE_ENABLE_RUNTIME_GLOG on)
    set(MSLITE_ENABLE_AVX512 on)
    set(MSLITE_ENABLE_CAPTURE_SIGNALS off)
    set(MSLITE_ENABLE_PACKAGE_WHEEL on)
endif()

if(DEFINED ENV{MSLITE_ENABLE_PACKAGE_WHEEL})
    set(MSLITE_ENABLE_PACKAGE_WHEEL $ENV{MSLITE_ENABLE_PACKAGE_WHEEL})
endif()

if(DEFINED ENV{MSLITE_ENABLE_CAPTURE_SIGNALS})
    set(MSLITE_ENABLE_CAPTURE_SIGNALS $ENV{MSLITE_ENABLE_CAPTURE_SIGNALS})
endif()

if(MSLITE_ENABLE_CAPTURE_SIGNALS)
    add_compile_definitions(CAPTURE_SIGNALS)
endif()
if(DEFINED ENV{MSLITE_ENABLE_SSE})
    set(MSLITE_ENABLE_SSE $ENV{MSLITE_ENABLE_SSE})
endif()
if(DEFINED ENV{MSLITE_ENABLE_AVX})
    set(MSLITE_ENABLE_AVX $ENV{MSLITE_ENABLE_AVX})
endif()
if(DEFINED ENV{MSLITE_ENABLE_AVX512})
    set(MSLITE_ENABLE_AVX512 $ENV{MSLITE_ENABLE_AVX512})
endif()
if(DEFINED ENV{MSLITE_ENABLE_SET_FLUSH})
    set(MSLITE_ENABLE_SET_FLUSH $ENV{MSLITE_ENABLE_SET_FLUSH})
endif()
if(DEFINED ENV{MSLITE_ENABLE_CONVERTER})
    set(MSLITE_ENABLE_CONVERTER $ENV{MSLITE_ENABLE_CONVERTER})
endif()
if(DEFINED ENV{MSLITE_ENABLE_MICRO})
    set(MSLITE_ENABLE_MICRO $ENV{MSLITE_ENABLE_MICRO})
endif()
if(DEFINED ENV{MSLITE_ENABLE_RUNTIME_CONVERT})
    set(MSLITE_ENABLE_RUNTIME_CONVERT $ENV{MSLITE_ENABLE_RUNTIME_CONVERT})
endif()
if(DEFINED ENV{MSLITE_ENABLE_TOOLS})
    set(MSLITE_ENABLE_TOOLS $ENV{MSLITE_ENABLE_TOOLS})
endif()
if(DEFINED ENV{MSLITE_ENABLE_TESTCASES})
    set(MSLITE_ENABLE_TESTCASES $ENV{MSLITE_ENABLE_TESTCASES})
endif()
if(DEFINED ENV{MSLITE_ENABLE_RUNTIME_PASS})
    set(MSLITE_ENABLE_RUNTIME_PASS $ENV{MSLITE_ENABLE_RUNTIME_PASS})
endif()
if(DEFINED ENV{MSLITE_ENABLE_HIGH_PERFORMANCE})
    set(MSLITE_ENABLE_HIGH_PERFORMANCE $ENV{MSLITE_ENABLE_HIGH_PERFORMANCE})
endif()
if(DEFINED ENV{MSLITE_ENABLE_STRING_KERNEL})
    set(MSLITE_ENABLE_STRING_KERNEL $ENV{MSLITE_ENABLE_STRING_KERNEL})
endif()
if(DEFINED ENV{MSLITE_ENABLE_CONTROLFLOW})
    set(MSLITE_ENABLE_CONTROLFLOW $ENV{MSLITE_ENABLE_CONTROLFLOW})
endif()
if(DEFINED ENV{MSLITE_ENABLE_AUTO_PARALLEL})
    set(MSLITE_ENABLE_AUTO_PARALLEL $ENV{MSLITE_ENABLE_AUTO_PARALLEL})
endif()
if(DEFINED ENV{MSLITE_ENABLE_WEIGHT_DECODE})
    set(MSLITE_ENABLE_WEIGHT_DECODE $ENV{MSLITE_ENABLE_WEIGHT_DECODE})
endif()
if(DEFINED ENV{MSLITE_ENABLE_CUSTOM_KERNEL})
    set(MSLITE_ENABLE_CUSTOM_KERNEL $ENV{MSLITE_ENABLE_CUSTOM_KERNEL})
endif()
if(DEFINED ENV{MSLITE_ENABLE_MINDRT})
    set(MSLITE_ENABLE_MINDRT $ENV{MSLITE_ENABLE_MINDRT})
endif()
if(DEFINED ENV{MSLITE_ENABLE_DELEGATE})
    set(MSLITE_ENABLE_DELEGATE $ENV{MSLITE_ENABLE_DELEGATE})
endif()
if(DEFINED ENV{MSLITE_ENABLE_FP16})
    set(MSLITE_ENABLE_FP16 $ENV{MSLITE_ENABLE_FP16})
endif()
if(DEFINED ENV{MSLITE_ENABLE_INT8})
    set(MSLITE_ENABLE_INT8 $ENV{MSLITE_ENABLE_INT8})
endif()
# nnacl_c mounts under this top-level dir, so OP_INT8_CLIP must be
# defined here; a definition inside src/ never reaches it.
if(NOT MSLITE_ENABLE_INT8)
    add_compile_definitions(OP_INT8_CLIP)
endif()
if(DEFINED ENV{MSLITE_ENABLE_MICRO})
    set(MSLITE_ENABLE_MICRO $ENV{MSLITE_ENABLE_MICRO})
endif()
if(MSLITE_ENABLE_MICRO)
    add_compile_definitions(MSLITE_ENABLE_MICRO)
endif()
if(DEFINED ENV{MSLITE_ENABLE_SPARSE_COMPUTE})
    set(MSLITE_ENABLE_SPARSE_COMPUTE $ENV{MSLITE_ENABLE_SPARSE_COMPUTE})
endif()
if(DEFINED ENV{MSLITE_ENABLE_ACL})
    set(MSLITE_ENABLE_ACL $ENV{MSLITE_ENABLE_ACL})
endif()
if(DEFINED ENV{MSLITE_ASCEND_TARGET})
    set(MSLITE_ASCEND_TARGET $ENV{MSLITE_ASCEND_TARGET})
endif()

if(DEFINED ENV{MSLITE_ENABLE_ACL_QUANT_PARAM})
    set(MSLITE_ENABLE_ACL_QUANT_PARAM $ENV{MSLITE_ENABLE_ACL_QUANT_PARAM})
endif()
if(DEFINED ENV{MSLITE_ENABLE_OPENCV})
    set(MSLITE_ENABLE_OPENCV $ENV{MSLITE_ENABLE_OPENCV})
endif()

if(DEFINED ENV{MSLITE_TARGET_SITEAI})
    set(MSLITE_TARGET_SITEAI $ENV{MSLITE_TARGET_SITEAI})
endif()
if(DEFINED ENV{MSLITE_ENABLE_W_NO_ERROR})
    set(MSLITE_ENABLE_W_NO_ERROR $ENV{MSLITE_ENABLE_W_NO_ERROR})
endif()
# Env entry for -T to declare an arm-Linux (non-Android) target,
# which skips the Android-only -llog link.
if(DEFINED ENV{MACHINE_LINUX_ARM32})
    set(MACHINE_LINUX_ARM32 $ENV{MACHINE_LINUX_ARM32})
endif()
if(DEFINED ENV{MACHINE_LINUX_ARM64})
    set(MACHINE_LINUX_ARM64 $ENV{MACHINE_LINUX_ARM64})
endif()

if(DEFINED ENV{MSLITE_ENABLE_MODEL_PRE_INFERENCE})
    set(MSLITE_ENABLE_MODEL_PRE_INFERENCE $ENV{MSLITE_ENABLE_MODEL_PRE_INFERENCE})
endif()

if(MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE)
    set(MSLITE_ENABLE_CONVERTER ON)
    set(MSLITE_ENABLE_TRAIN off)
endif()

if(MSLITE_ENABLE_MICRO)
    set(MSLITE_ENABLE_OPENCV off)
endif()

if(DEFINED ENV{MSLITE_ENABLE_COVERAGE})
    set(MSLITE_ENABLE_COVERAGE $ENV{MSLITE_ENABLE_COVERAGE})
endif()

if(DEFINED ENV{MSLITE_ENABLE_SERVING})
    set(MSLITE_ENABLE_SERVING $ENV{MSLITE_ENABLE_SERVING})
endif()
if(DEFINED ENV{MSLITE_ENABLE_KERNEL_EXECUTOR})
    set(MSLITE_ENABLE_KERNEL_EXECUTOR $ENV{MSLITE_ENABLE_KERNEL_EXECUTOR})
endif()

if(DEFINED ENV{MSLITE_ENABLE_CONVERT_PYTORCH_MODEL} AND DEFINED ENV{LIB_TORCH_PATH})
    set(ENABLE_CONVERT_PYTORCH_MODEL $ENV{MSLITE_ENABLE_CONVERT_PYTORCH_MODEL})
    set(LIB_TORCH_PATH $ENV{LIB_TORCH_PATH})
endif()

if(DEFINED ENV{MSLITE_ENABLE_GITEE_MIRROR})
    set(MSLITE_ENABLE_GITEE_MIRROR $ENV{MSLITE_ENABLE_GITEE_MIRROR})
endif()
# MSLITE_ENABLE_FAST_HASH_TABLE
if(DEFINED ENV{MSLITE_ENABLE_FAST_HASH_TABLE})
    set(MSLITE_ENABLE_FAST_HASH_TABLE $ENV{MSLITE_ENABLE_FAST_HASH_TABLE})
endif()
if(MSLITE_ENABLE_GITEE_MIRROR)
    set(ENABLE_GITEE ON)
endif()

if(DEFINED ENV{ENABLE_FAST_HASH_TABLE})
    add_compile_definitions(ENABLE_FAST_HASH_TABLE)
endif()


if(DEFINED ENV{MSLITE_ENABLE_CROPPER})
    set(MSLITE_ENABLE_CROPPER $ENV{MSLITE_ENABLE_CROPPER})
endif()

if(MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE)
    add_compile_definitions(ENABLE_CLOUD_FUSION_INFERENCE)
    add_compile_definitions(ENABLE_CLOUD_INFERENCE)
    add_compile_definitions(SUPPORT_GPU)
    add_compile_definitions(USE_GLOG)
endif()

if(MSLITE_ENABLE_ACL AND (MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE))
    set(PLATFORM_ARM32 off)
endif()

if(MACHINE_LINUX_ARM64)
    add_compile_definitions(MACHINE_LINUX_ARM64)
    add_compile_definitions(LINUX_RUNTIME)
endif()
if(MACHINE_LINUX_ARM32)
    add_compile_definitions(MACHINE_LINUX_ARM32)
    add_compile_definitions(LINUX_RUNTIME)
endif()
if(PLATFORM_X86_64)
    add_compile_definitions(LINUX_RUNTIME)
endif()
if(PLATFORM_MCU)
    add_compile_definitions(ENABLE_MCU)
endif()
if(TOOLCHAIN_NAME STREQUAL "himix200")
    set(TARGET_HIMIX on)
    set(TARGET_HIMIX200 on)
    add_compile_definitions(SUPPORT_NNIE)
elseif(TOOLCHAIN_NAME STREQUAL "himix100")
    set(TARGET_HIMIX on)
    set(TARGET_HIMIX100 on)
    add_compile_definitions(SUPPORT_NNIE)
elseif(TOOLCHAIN_NAME STREQUAL "mix210")
    set(TARGET_MIX210 on)
    add_compile_definitions(SUPPORT_34XX)
elseif(TOOLCHAIN_NAME STREQUAL "ohos-lite")
    set(TARGET_OHOS_LITE on)
    SET_PROPERTY(GLOBAL PROPERTY TARGET_SUPPORTS_SHARED_LIBS TRUE)
elseif(TOOLCHAIN_NAME STREQUAL "ohos")
    set(TARGET_OHOS on)
    add_compile_definitions(MS_COMPILE_OHOS)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wno-unused-command-line-argument -Wno-c++17-extensions")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unused-command-line-argument -Wno-c++17-extensions")
elseif(TOOLCHAIN_NAME STREQUAL "cortex-a15")
    if((${MSLITE_REGISTRY_DEVICE} STREQUAL "ft78"))
        set(TARGET_FT78 on)
        add_compile_definitions(SUPPORT_FT78)
    elseif((${MSLITE_REGISTRY_DEVICE} STREQUAL "ft04"))
        set(TARGET_FT04 on)
        add_compile_definitions(SUPPORT_FT04)
    endif()
    set(MSLITE_ENABLE_DSP ON)
    add_compile_definitions(ENABLE_DSP)
endif()

if(TARGET_OHOS)
    if((NOT MSLITE_GPU_BACKEND STREQUAL "off") AND (NOT MSLITE_GPU_BACKEND STREQUAL "OFF"))
        message(FATAL_ERROR "MSLite on ohos-aarch64 not support gpu backend, please reconfigure your build options!")
    endif()
    if((NOT MSLITE_ENABLE_NPU STREQUAL "off") AND (NOT MSLITE_ENABLE_NPU STREQUAL "OFF"))
        message(FATAL_ERROR "MSLite on ohos-aarch64 not support npu backend, please reconfigure your build options!")
    endif()
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 7.3.0
        AND NOT TARGET_HIMIX AND NOT TARGET_MIX210)
    message(FATAL_ERROR "GCC version ${CMAKE_CXX_COMPILER_VERSION} must not be less than 7.3.0")
endif()

if(PLATFORM_ARM64)
    if(MSLITE_GPU_BACKEND STREQUAL "")
        if(MACHINE_LINUX_ARM64)
            # arm-Linux target has no OpenCL runtime; the opencl default only fits Android
            set(MSLITE_GPU_BACKEND "off")
        else()
            set(MSLITE_GPU_BACKEND "opencl")
        endif()
    endif()
    if((NOT MSLITE_GPU_BACKEND STREQUAL "opencl") AND (NOT MSLITE_GPU_BACKEND STREQUAL "off"))
        message("invalid MSLITE_GPU_BACKEND value ${MSLITE_GPU_BACKEND} for arm64, MSLITE_GPU_BACKEND is set to off.")
        set(MSLITE_GPU_BACKEND "off")
    endif()
elseif(PLATFORM_ARM32)
    if((NOT MSLITE_GPU_BACKEND STREQUAL "opencl") AND (NOT MSLITE_GPU_BACKEND STREQUAL "off") AND
    (NOT MSLITE_GPU_BACKEND STREQUAL ""))
        message("invalid MSLITE_GPU_BACKEND value ${MSLITE_GPU_BACKEND} for arm32, MSLITE_GPU_BACKEND is set to off.")
        set(MSLITE_GPU_BACKEND "off")
    endif()
elseif(WIN32)
else()
    if(${MSLITE_REGISTRY_DEVICE}  STREQUAL "SD3403" AND (NOT MSLITE_ENABLE_ACL))
        set(MSLITE_ENABLE_DPICO_ATC_ADAPTER on)
        add_definitions(-DENABLE_LITE_DPICO)
    endif()
    if(MSLITE_GPU_BACKEND STREQUAL "")
        set(MSLITE_GPU_BACKEND "off")
    endif()
    if((NOT MSLITE_GPU_BACKEND STREQUAL "off") AND
    (NOT MSLITE_GPU_BACKEND STREQUAL "cuda") AND (NOT MSLITE_GPU_BACKEND STREQUAL "opencl"))
        message("invalid MSLITE_GPU_BACKEND value ${MSLITE_GPU_BACKEND} for x86_64, MSLITE_GPU_BACKEND is set to off.")
        set(MSLITE_GPU_BACKEND "off")
    endif()
endif()

if(PLATFORM_ARM64 OR PLATFORM_ARM32)
    set(PLATFORM_ARM "on")
    set(MSLITE_ENABLE_SSE off)
    set(MSLITE_ENABLE_AVX off)
    set(MSLITE_ENABLE_AVX512 off)
    if(NOT MACHINE_LINUX_ARM64 AND NOT MACHINE_LINUX_ARM32)
        set(MSLITE_ENABLE_CONVERTER off)
    endif()
    if(MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE)
        set(MSLITE_ENABLE_RUNTIME_GLOG on)
    else()
        set(MSLITE_ENABLE_RUNTIME_GLOG off)
    endif()
    set(MSLITE_ENABLE_RUNTIME_CONVERT off)
#set for cross - compiling toolchain
    set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY BOTH)
    set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE BOTH)
    set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE BOTH)
else()
    set(MSLITE_ENABLE_NPU off)
endif()

if(NOT APPLE)
    set(MSLITE_ENABLE_COREML off)
endif()

if(WIN32)
    set(MSLITE_ENABLE_RUNTIME_GLOG on)
endif()

if(DEFINED ENV{MSLITE_ENABLE_RUNTIME_GLOG})
    set(MSLITE_ENABLE_RUNTIME_GLOG $ENV{MSLITE_ENABLE_RUNTIME_GLOG})
endif()

if(DEFINED ENV{MSLITE_ENABLE_DYNAMIC_THREAD_DISTRIBUTE})
    set(MSLITE_ENABLE_DYNAMIC_THREAD_DISTRIBUTE $ENV{MSLITE_ENABLE_DYNAMIC_THREAD_DISTRIBUTE})
endif()
if(MSLITE_ENABLE_DYNAMIC_THREAD_DISTRIBUTE)
    add_compile_definitions(DYNAMIC_THREAD_DISTRIBUTE)
endif()

if(DEFINED ENV{MSLITE_ENABLE_BFC_MEMORY})
    set(MSLITE_ENABLE_BFC_MEMORY $ENV{MSLITE_ENABLE_BFC_MEMORY})
endif()
if(MSLITE_ENABLE_BFC_MEMORY)
    add_compile_definitions(BFC_MEMORY)
endif()

if(DEFINED ENV{MSLITE_ENABLE_SHARING_MODEL_WEIGHT})
    set(MSLITE_ENABLE_SHARING_MODEL_WEIGHT $ENV{MSLITE_ENABLE_SHARING_MODEL_WEIGHT})
endif()
if(MSLITE_ENABLE_SHARING_MODEL_WEIGHT)
    add_compile_definitions(SHARING_MODEL_WEIGHT)
endif()

if(DEFINED ENV{MSLITE_ENABLE_MULTI_LAYOUT})
    set(MSLITE_ENABLE_MULTI_LAYOUT $ENV{MSLITE_ENABLE_MULTI_LAYOUT})
endif()

if(MSLITE_ENABLE_SSE OR MSLITE_ENABLE_AVX OR MSLITE_ENABLE_AVX512 OR WIN32)
    set(MSLITE_ENABLE_RUNTIME_CONVERT off)
endif()

if(MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE)
    set(MSLITE_ENABLE_RUNTIME_GLOG on)
    set(MSLITE_ENABLE_TRAIN off)
endif()

if(MSLITE_ENABLE_TRAIN AND NOT MSLITE_ENABLE_WEIGHT_DECODE)
    message(FATAL_ERROR "If MSLITE_ENABLE_WEIGHT_DECODE use if configured as off, "
            "MSLITE_ENABLE_TRAIN must also be configured as off")
endif()

if(NOT MSLITE_TARGET_SITEAI AND MSLITE_ENABLE_CONTROLFLOW AND NOT MSLITE_ENABLE_MINDRT)
    message(FATAL_ERROR "If MSLITE_ENABLE_MINDRT use if configured as off, "
            "MSLITE_ENABLE_CONTROLFLOW must also be configured as off")
endif()

if(MSLITE_ENABLE_RUNTIME_CONVERT)
    set(MSLITE_ENABLE_RUNTIME_GLOG on)
    set(MSLITE_ENABLE_CONVERTER on)
endif()

if(MSLITE_ENABLE_TRAIN)
    set(SUPPORT_TRAIN on)
endif()

if(MSLITE_ENABLE_NPU AND NOT (MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE))
    set(SUPPORT_NPU on)
    if(NOT PLATFORM_ARM)
        message(FATAL_ERROR "NPU only support platform arm.")
    endif()
    if(DEFINED ENV{HWHIAI_DDK})
        message("HWHIAI_DDK=$ENV{HWHIAI_DDK}")
    else()
        message(FATAL_ERROR "please set HWHIAI_DDK, example: export HWHIAI_DDK=/root/usr/hwhiai-ddk-100.510.010.010/")
    endif()
endif()

if(TARGET_HIMIX OR TARGET_OHOS_LITE)
  set(MSLITE_ENABLE_MINDRT off)
endif()

if(MSVC)
  set(MSLITE_ENABLE_CONVERTER off)
  if(MSLITE_ENABLE_RUNTIME_GLOG)
    add_definitions(-DNOMINMAX)
    add_definitions(-DNOGDI)
  endif()
endif()

if(MSLITE_GPU_BACKEND STREQUAL cuda)
    set(MSLITE_ENABLE_CONVERTER on)
    set(MSLITE_ENABLE_RUNTIME_GLOG on)
endif()

if(MSLITE_TARGET_SITEAI)
    # The prune profile provides defaults, not mandates: converter and train
    # stay off unless enabled via their env switches. Kept after the
    # converter-on forcing sites so the default wins over automatic enabling.
    if(NOT DEFINED ENV{MSLITE_ENABLE_CONVERTER})
        set(MSLITE_ENABLE_CONVERTER off)
    endif()
    if(NOT DEFINED ENV{MSLITE_ENABLE_TRAIN})
        set(MSLITE_ENABLE_TRAIN off)
        set(SUPPORT_TRAIN off)
    endif()
endif()

if(MSLITE_ENABLE_CONVERTER)
    set(MSLITE_ENABLE_RUNTIME_GLOG on)
    add_compile_definitions(ENABLE_CONVERTER)
endif()

if(MSLITE_ENABLE_KERNEL_EXECUTOR)
    set(MSLITE_ENABLE_RUNTIME_GLOG on)
endif()

if(MSLITE_ENABLE_FP16 AND PLATFORM_ARM32 AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9.0 OR CMAKE_CXX_COMPILER_VERSION VERSION_GREATER 12.0)
        message(STATUS "If you want to build fp16 in arm82_a32, please use android nkd r21e or r22b!")
        set(MSLITE_ENABLE_FP16 off)
    endif()
endif()

if(MSLITE_ENABLE_MODEL_PRE_INFERENCE)
    add_compile_definitions(ENABLE_PRE_INFERENCE)
endif()

if(TARGET_AOS_ARM)
    if(TOOLCHAIN_NAME STREQUAL "gcc")
        add_compile_definitions(USE_AOS_GCC_TOOLCHAIN)
    endif()
    add_compile_definitions(ENABLE_AOS_ARM)
endif()

if(MSLITE_ENABLE_W_NO_ERROR)
    set(CMAKE_C_FLAGS  "${CMAKE_C_FLAGS} -Wno-error")
    set(CMAKE_CXX_FLAGS  "${CMAKE_CXX_FLAGS} -Wno-error")
endif()

message(STATUS "************MindSpore Lite Build Option:************")
message(STATUS "\tMSLITE_GPU_BACKEND                         = \t${MSLITE_GPU_BACKEND}")
message(STATUS "\tMSLITE_REGISTRY_DEVICE                     = \t${MSLITE_REGISTRY_DEVICE}")
message(STATUS "\tMSLITE_ENABLE_NPU                          = \t${MSLITE_ENABLE_NPU}")
message(STATUS "\tMSLITE_ENABLE_COREML                       = \t${MSLITE_ENABLE_COREML}")
message(STATUS "\tMSLITE_ENABLE_TRAIN                        = \t${MSLITE_ENABLE_TRAIN}")
message(STATUS "\tMSLITE_MICRO_PLATFORM                      = \t${MSLITE_MICRO_PLATFORM}")
message(STATUS "\tMSLITE_ENABLE_SSE                          = \t${MSLITE_ENABLE_SSE}")
message(STATUS "\tMSLITE_ENABLE_AVX                          = \t${MSLITE_ENABLE_AVX}")
message(STATUS "\tMSLITE_ENABLE_AVX512                       = \t${MSLITE_ENABLE_AVX512}")
message(STATUS "\tMSLITE_ENABLE_SET_FLUSH                    = \t${MSLITE_ENABLE_SET_FLUSH}")
message(STATUS "\tMSLITE_ENABLE_CONVERTER                    = \t${MSLITE_ENABLE_CONVERTER}")
message(STATUS "\tMSLITE_ENABLE_TOOLS                        = \t${MSLITE_ENABLE_TOOLS}")
message(STATUS "\tMSLITE_ENABLE_TESTCASES                    = \t${MSLITE_ENABLE_TESTCASES}")
message(STATUS "\tMSLITE_ENABLE_HIGH_PERFORMANCE             = \t${MSLITE_ENABLE_HIGH_PERFORMANCE}")
message(STATUS "\tMSLITE_ENABLE_RUNTIME_PASS                 = \t${MSLITE_ENABLE_RUNTIME_PASS}")
message(STATUS "\tMSLITE_ENABLE_STRING_KERNEL                = \t${MSLITE_ENABLE_STRING_KERNEL}")
message(STATUS "\tMSLITE_ENABLE_CONTROLFLOW                  = \t${MSLITE_ENABLE_CONTROLFLOW}")
message(STATUS "\tMSLITE_ENABLE_AUTO_PARALLEL                = \t${MSLITE_ENABLE_AUTO_PARALLEL}")
message(STATUS "\tMSLITE_ENABLE_WEIGHT_DECODE                = \t${MSLITE_ENABLE_WEIGHT_DECODE}")
message(STATUS "\tMSLITE_ENABLE_CUSTOM_KERNEL                = \t${MSLITE_ENABLE_CUSTOM_KERNEL}")
message(STATUS "\tMSLITE_ENABLE_MINDRT                       = \t${MSLITE_ENABLE_MINDRT}")
message(STATUS "\tMSLITE_ENABLE_DELEGATE                     = \t${MSLITE_ENABLE_DELEGATE}")
message(STATUS "\tMSLITE_ENABLE_ACL                          = \t${MSLITE_ENABLE_ACL}")
message(STATUS "\tMSLITE_ENABLE_FP16                         = \t${MSLITE_ENABLE_FP16}")
message(STATUS "\tMSLITE_ENABLE_INT8                         = \t${MSLITE_ENABLE_INT8}")
message(STATUS "\tMSLITE_ENABLE_SPARSE_COMPUTE               = \t${MSLITE_ENABLE_SPARSE_COMPUTE}")
message(STATUS "\tMSLITE_ENABLE_RUNTIME_CONVERT              = \t${MSLITE_ENABLE_RUNTIME_CONVERT}")
message(STATUS "\tMSLITE_ENABLE_RUNTIME_GLOG                 = \t${MSLITE_ENABLE_RUNTIME_GLOG}")
message(STATUS "\tMSLITE_ENABLE_COVERAGE                     = \t${MSLITE_ENABLE_COVERAGE}")
message(STATUS "\tMSLITE_ENABLE_DYNAMIC_THREAD_DISTRIBUTE    = \t${MSLITE_ENABLE_DYNAMIC_THREAD_DISTRIBUTE}")
message(STATUS "\tMSLITE_ENABLE_BFC_MEMORY                   = \t${MSLITE_ENABLE_BFC_MEMORY}")
message(STATUS "\tMSLITE_ENABLE_SHARING_MODEL_WEIGHT         = \t${MSLITE_ENABLE_SHARING_MODEL_WEIGHT}")
message(STATUS "\tMSLITE_ENABLE_KERNEL_EXECUTOR              = \t${MSLITE_ENABLE_KERNEL_EXECUTOR}")
message(STATUS "\tMSLITE_ENABLE_CLOUD_FUSION_INFERENCE       = \t${MSLITE_ENABLE_CLOUD_FUSION_INFERENCE}")
message(STATUS "\tMSLITE_ENABLE_CLOUD_INFERENCE              = \t${MSLITE_ENABLE_CLOUD_INFERENCE}")
message(STATUS "\tMSLITE_ENABLE_CAPTURE_SIGNALS              = \t${MSLITE_ENABLE_CAPTURE_SIGNALS}")
message(STATUS "\tMSLITE_ENABLE_MODEL_PRE_INFERENCE          = \t${MSLITE_ENABLE_MODEL_PRE_INFERENCE}")
message(STATUS "\tMSLITE_ENABLE_PACKAGE_WHEEL                = \t${MSLITE_ENABLE_PACKAGE_WHEEL}")
message(STATUS "\tMSLITE_ENABLE_OPENCV                       = \t${MSLITE_ENABLE_OPENCV}")
message(STATUS "\tMSLITE_ENABLE_MICRO                        = \t${MSLITE_ENABLE_MICRO}")
message(STATUS "\tMSLITE_TARGET_SITEAI                       = \t${MSLITE_TARGET_SITEAI}")
message(STATUS "\tMSLITE_USE_CXX_ABI                         = \t${MSLITE_USE_CXX_ABI}")
message(STATUS "\tMSLITE_ENABLE_W_NO_ERROR                   = \t${MSLITE_ENABLE_W_NO_ERROR}")
message(STATUS "\tMSLITE_ENABLE_FAST_HASH_TABLE              = \t${MSLITE_ENABLE_FAST_HASH_TABLE}")
message(STATUS "\tMSLITE_TARGET_RISCV                        = \t${MSLITE_TARGET_RISCV}")
message(STATUS "\tMSLITE_ENABLE_CROPPER                      = \t${MSLITE_ENABLE_CROPPER}")

# MINDRT is not a link-level prerequisite of the converter (its sources are
# pruned cleanly when off). Testcases need the full feature set as well.
if(MSLITE_ENABLE_CONVERTER AND (
        NOT MSLITE_ENABLE_STRING_KERNEL
        OR NOT MSLITE_ENABLE_CONTROLFLOW
        OR NOT MSLITE_ENABLE_WEIGHT_DECODE
        OR NOT MSLITE_ENABLE_CUSTOM_KERNEL))
    message(FATAL_ERROR "If one of 'MSLITE_ENABLE_STRING_KERNEL "
            "MSLITE_ENABLE_CONTROLFLOW MSLITE_ENABLE_WEIGHT_DECODE MSLITE_ENABLE_CUSTOM_KERNEL'"
            "is configured as off, MSLITE_ENABLE_CONVERTER must also be configured as
            off")
endif()
if(MSLITE_ENABLE_TESTCASES AND (
        NOT MSLITE_ENABLE_MINDRT
        OR NOT MSLITE_ENABLE_STRING_KERNEL
        OR NOT MSLITE_ENABLE_CONTROLFLOW
        OR NOT MSLITE_ENABLE_WEIGHT_DECODE
        OR NOT MSLITE_ENABLE_CUSTOM_KERNEL))
    message(FATAL_ERROR "If one of 'MSLITE_ENABLE_MINDRT MSLITE_ENABLE_STRING_KERNEL "
            "MSLITE_ENABLE_CONTROLFLOW MSLITE_ENABLE_WEIGHT_DECODE MSLITE_ENABLE_CUSTOM_KERNEL'"
            "is configured as off, MSLITE_ENABLE_TESTCASES must also be configured as
            off")
endif()

if((MSLITE_ENABLE_NPU OR MSLITE_ENABLE_COREML) AND (
        NOT MSLITE_ENABLE_DELEGATE))
    message(FATAL_ERROR "If MSLITE_ENABLE_DELEGATE use is configured as off, MSLITE_ENABLE_NPU and MSLITE_ENABLE_COREML
    must also be configured as off.")
endif()

if(MSLITE_ENABLE_HIGH_PERFORMANCE)
    add_compile_definitions(ENABLE_HIGH_PERFORMANCE)
endif()

if(MSLITE_TARGET_RISCV)
    include(ExternalProject)
    set(RISCV_PREFIX "${CMAKE_BINARY_DIR}/riscv")
    set(RISCV_BINARY_DIR "${RISCV_PREFIX}/build")
    ExternalProject_Add(nnacl_riscv
            SOURCE_DIR "${TOP_DIR}/mindspore-lite/src/litert/kernel/cpu/nnacl_c"
            PREFIX ${RISCV_PREFIX}
            BINARY_DIR  "${RISCV_BINARY_DIR}/nnacl"
            BUILD_BYPRODUCTS "${RISCV_BINARY_DIR}/nnacl/libnnacl.a"
            CMAKE_ARGS
            -DRISCV32=ON
            -DNNACL_STANDALONE_BUILD=ON
            -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
            -DCMAKE_BUILD_TYPE=Release
            -DCMAKE_TOOLCHAIN_FILE=${CMAKE_SOURCE_DIR}/cmake/riscv.toolchain.cmake
            BUILD_COMMAND ${CMAKE_MAKE_PROGRAM}
            INSTALL_COMMAND ""
            STEP_TARGETS build
            LOG_BUILD 1
    )
    ExternalProject_Add(wrapper_riscv
            SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tools/converter/micro/coder/wrapper"
            PREFIX ${RISCV_PREFIX}
            BINARY_DIR  "${RISCV_BINARY_DIR}/wrapper"
            BUILD_BYPRODUCTS "${RISCV_BINARY_DIR}/wrapper/libwrapper.a"
            CMAKE_ARGS
            -DRISCV32=ON
            -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
            -DCMAKE_BUILD_TYPE=Release
            -DTOP_DIR=${TOP_DIR}
            -DCMAKE_TOOLCHAIN_FILE=${CMAKE_SOURCE_DIR}/cmake/riscv.toolchain.cmake
            -DCMAKE_INSTALL_PREFIX=${RISCV_INSTALL_DIR}
            BUILD_COMMAND ${CMAKE_MAKE_PROGRAM}
            INSTALL_COMMAND ""
            STEP_TARGETS build
            LOG_BUILD 1
    )

    add_custom_target(ensure_riscv_libs
            DEPENDS
            nnacl_riscv-build
            wrapper_riscv-build
            COMMENT "Ensuring RISC-V libraries are built"
    )

    add_dependencies(ensure_riscv_libs nnacl_riscv wrapper_riscv)
endif()

# Build the optional ARM archives alongside the host Micro libraries.
if(MSLITE_ENABLE_MICRO AND NOT "$ENV{HISPARK_ARM_TOOLCHAIN_PATH}" STREQUAL "")
    include(ExternalProject)
    set(MICRO_ARM_DIR "${CMAKE_BINARY_DIR}/micro_arm")
    set(MICRO_ARM_TOOLCHAIN "${CMAKE_CURRENT_SOURCE_DIR}/cmake/arm.toolchain.cmake")
    set(nnacl_arm_source "${CMAKE_CURRENT_SOURCE_DIR}/src/litert/kernel/cpu/nnacl_c")
    set(wrapper_arm_source "${CMAKE_CURRENT_SOURCE_DIR}/tools/converter/micro/coder/wrapper")
    foreach(lib IN ITEMS nnacl wrapper)
        ExternalProject_Add(${lib}_arm
            SOURCE_DIR "${${lib}_arm_source}"
            BINARY_DIR "${MICRO_ARM_DIR}/${lib}"
            BUILD_BYPRODUCTS "${MICRO_ARM_DIR}/${lib}/lib${lib}.a"
            CMAKE_ARGS
                -DCMAKE_BUILD_TYPE=Release
                -DCMAKE_TOOLCHAIN_FILE=${MICRO_ARM_TOOLCHAIN}
                -DNNACL_STANDALONE_BUILD=ON
                -DTOP_DIR=${TOP_DIR}
            INSTALL_COMMAND ""
        )
    endforeach()
    add_custom_target(ensure_arm_libs DEPENDS nnacl_arm wrapper_arm)
endif()

if(ENABLE_ASAN)
    add_definitions(-fsanitize=address -fno-omit-frame-pointer)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        add_definitions(-mllvm -asan-use-private-alias=1)
    endif()
    add_link_options(-fsanitize=address)
endif()

if(MSLITE_ENABLE_COVERAGE)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -g --coverage -fprofile-arcs -ftest-coverage -lgcov")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g --coverage -fprofile-arcs -ftest-coverage -lgcov")
endif()

#
if("${EXAMPLE_TARGET}" STREQUAL "Ascend" OR MSLITE_ENABLE_ACL)
    set(ENABLE_ACL ON)
    include(${TOP_DIR}/mindspore/cmake/ascend_variables.cmake)
    include(${TOP_DIR}/mindspore/cmake/metadef_variables.cmake)
    unset(ENABLE_ACL)
endif()

if(MSLITE_ENABLE_ACL)
    add_definitions(-D ENABLE_LITE_ACL)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wl,--allow-shlib-undefined")

    if(MSLITE_ENABLE_ACL_QUANT_PARAM)
        add_definitions(-D ENABLE_ACL_QUANT_PARAM)
    endif()

    if("${MSLITE_REGISTRY_DEVICE}" STREQUAL "SD3403")
        # only support < cann 8.5
        if(PLATFORM_ARM64)
            set(ASCEND_CANN_RUNTIME_PATH ${ASCEND_PATH}/arm64-lmixlinux200/lib64)
        elseif(PLATFORM_ARM32 OR WIN32)
            message(FATAL_ERROR "SD3403 compilation only supports x86 and arm64 platform")
        else()
            add_compile_definitions(SUPPORT_SD3403_DAVINCI)
            set(ASCEND_CANN_RUNTIME_PATH ${ASCEND_PATH}/x86_64-linux/lib64)
        endif()
    endif()
endif()

set(PKG_NAME_PREFIX mindspore-lite-${VERSION_STR})

if(SUPPORT_NPU)
    set(DDK_PATH "$ENV{HWHIAI_DDK}/ddk/ai_ddk_lib")
    set(DDK_INCLUDE_PATH "$ENV{HWHIAI_DDK}/ddk/ai_ddk_lib/include")
    if(PLATFORM_ARM64)
        set(DDK_LIB_PATH ${DDK_PATH}/lib64)
    elseif(PLATFORM_ARM32)
        set(DDK_LIB_PATH ${DDK_PATH}/lib)
    endif()
    add_compile_definitions(SUPPORT_NPU)
endif()

add_compile_definitions(NO_DLIB)

if(NOT MSVC)
    add_compile_options(-fPIC)
endif()

if(PLATFORM_ARM64)
    if(TARGET_HIMIX100 OR TARGET_MIX210 OR MACHINE_LINUX_ARM64)
        set(RUNTIME_COMPONENT_NAME "linux-aarch64")
    elseif(TARGET_OHOS)
        set(RUNTIME_COMPONENT_NAME "ohos-aarch64")
    elseif(TARGET_AOS_ARM)
        set(RUNTIME_COMPONENT_NAME "aos-aarch64")
    else()
        set(RUNTIME_COMPONENT_NAME "android-aarch64")
    endif()
elseif(PLATFORM_ARM32)
    set(RUNTIME_COMPONENT_NAME "android-aarch32")
    if(TARGET_HIMIX200 OR TARGET_FT04 OR TARGET_FT78 OR MACHINE_LINUX_ARM32)
        set(RUNTIME_COMPONENT_NAME "linux-aarch32")
    elseif(TARGET_OHOS_LITE)
        set(RUNTIME_COMPONENT_NAME "ohos-aarch32")
    elseif(TARGET_OHOS)
        set(RUNTIME_COMPONENT_NAME "ohos-aarch32")
    endif()
elseif(WIN32)
    if(CMAKE_SIZEOF_VOID_P EQUAL 4)
        set(RUNTIME_COMPONENT_NAME "win-x86")
    else()
        set(RUNTIME_COMPONENT_NAME "win-x64")
    endif()
elseif(PLATFORM_MCU)
    set(RUNTIME_COMPONENT_NAME "none-${TOOLCHAIN_NAME}")
else()
    if((CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64") AND MSLITE_ENABLE_ACL)
        set(RUNTIME_COMPONENT_NAME "linux-aarch64")
    else()
        set(RUNTIME_COMPONENT_NAME "linux-x64")
    endif()
endif()

set(LITE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(CORE_DIR ${TOP_DIR}/mindspore/mindspore/core)
set(CORE_INC_DIR ${TOP_DIR}/mindspore/mindspore/core/include)
set(CCSRC_DIR ${TOP_DIR}/mindspore/mindspore/ccsrc)
set(OPS_DIR ${TOP_DIR}/mindspore/mindspore/ops)
set(NNACL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/litert/kernel/cpu/nnacl_c)

if(PLATFORM_MCU)
    set(CMAKE_C_FLAGS  "${CMAKE_C_FLAGS} -Wno-incompatible-pointer-types")
    add_subdirectory(${NNACL_DIR} build/nnacl_c)
    include(${TOP_DIR}/cmake/package_lite.cmake)
    return()
endif()

function(find_required_package pkg_name)
    find_package(${pkg_name})
    if(NOT ${pkg_name}_FOUND)
        message(FATAL_ERROR "Required package ${pkg_name} not found, "
                "please install the package and try building MindSpore again.")
    endif()
endfunction()

find_required_package(Patch)

include_directories(${TOP_DIR})
include_directories(${TOP_DIR}/mindspore)
include_directories(${TOP_DIR}/mindspore/mindspore/ops/include)
include_directories(${CORE_INC_DIR})
include_directories(${CCSRC_DIR})
include_directories(${CCSRC_DIR}/include)
include_directories(${CMAKE_SOURCE_DIR}/tools/converter/adapter/acl/cxx_api_lite)
include_directories(${OPS_DIR})
include_directories(${OPS_DIR}/kernel/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src/litert/kernel/cpu)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src/)
include_directories(${TOP_DIR}/third_party)
include_directories(${CMAKE_BINARY_DIR})
include(${TOP_DIR}/cmake/utils.cmake)
include(${TOP_DIR}/cmake/dependency_utils.cmake)
include(${TOP_DIR}/cmake/external_libs/securec.cmake)

find_and_use_mold()

set(MSLITE_DEPS_FLATBUFFERS on)

if(MSLITE_GPU_BACKEND STREQUAL opencl)
    set(MSLITE_DEPS_OPENCL on)
endif()

if(MSLITE_ENABLE_FAST_HASH_TABLE AND (MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE))
    set(ENABLE_FAST_HASH_TABLE ON)
    add_definitions(-DENABLE_FAST_HASH_TABLE)
    include(${TOP_DIR}/mindspore/cmake/external_libs/robin.cmake)
endif()

if(MSLITE_ENABLE_COREML)
    if(PLATFORM_ARM32)
        message(FATAL_ERROR "CoreML not support arm32 platform!")
    endif()
    add_compile_definitions(ENABLE_COREML)
    include(${TOP_DIR}/cmake/external_libs/protobuf.cmake)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -arch arm64")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -arch arm64")
    set(CMAKE_OSX_DEPLOYMENT_TARGET "11.0")
    include(${TOP_DIR}/cmake/external_libs/protobuf_arm.cmake)
endif()

if(MSLITE_ENABLE_CONVERTER OR MSLITE_ENABLE_TOOLS OR MSLITE_ENABLE_KERNEL_EXECUTOR
    OR(NOT (MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE)))
    set(MSLITE_DEPS_JSON on)
endif()

if(DEFINED ARCHS)
    add_definitions(-DMS_COMPILE_IOS)
endif()

if(ENABLE_VERBOSE)
    set(CMAKE_VERBOSE_MAKEFILE on)
endif()
if(SUPPORT_TRAIN)
    add_compile_definitions(SUPPORT_TRAIN)
endif()
if(ENABLE_NEON)
    add_compile_definitions(ENABLE_NEON)
endif()

if(${CMAKE_SYSTEM_NAME} MATCHES "Linux")
    if((${MSLITE_REGISTRY_DEVICE} STREQUAL "off") OR (${MSLITE_REGISTRY_DEVICE} STREQUAL "OFF"))
        set(ENABLE_GLIBCXX OFF)
    else()
        set(ENABLE_GLIBCXX ON)
    endif()
else()
    set(ENABLE_GLIBCXX ON)
endif()

if(MSLITE_GPU_BACKEND STREQUAL cuda)
    add_compile_definitions(SUPPORT_GPU)
    set(SUPPORT_CUDA on)
    if(DEFINED ENV{CUDA_HOME})
        message("CUDA_HOME = $ENV{CUDA_HOME}")
    else()
        message(FATAL_ERROR "please set CUDA_HOME, example: export CUDA_HOME=/usr/local/cuda-10.1/")
    endif()
    find_package(CUDAToolkit)
    if(NOT CUDAToolkit_FOUND)
        message(FATAL_ERROR "Required package CUDAToolkit not found, "
                "please install the package and try building MindSpore again.")
    endif()
    if((${CMAKE_SYSTEM_NAME} MATCHES "Linux") AND (${CUDAToolkit_VERSION} VERSION_GREATER "10.1.168"))
        set(ENABLE_GLIBCXX OFF)
    else()
        message(WARNING "Current CUDAToolkit version (${CUDAToolkit_VERSION}) is less than 10.1.168, "
                "might have unfixed issues with std string, set ENABLE_GLIBCXX = ON automatically to prevent errors. "
                "However, import mindspore and import mindspore_lite in Python API at the same time cannot be used, "
                "if you need to import them at the same time, the version higher than 10.1.168 is recommended.")
        set(ENABLE_GLIBCXX ON)
    endif()
endif()

if(DEFINED ENV{MSLITE_USE_CXX_ABI})
    if(MSLITE_USE_CXX_ABI)
        set(ENABLE_GLIBCXX ON)
    else()
        set(ENABLE_GLIBCXX OFF)
    endif()
endif()

if(${CMAKE_SYSTEM_NAME} MATCHES "Linux")
    if(NOT ENABLE_GLIBCXX)
        add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)
    else()
        add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=1)
    endif()
endif()

if(WIN32)
    add_compile_definitions(BUILDING_DLL)
    add_compile_definitions(BUILDING_CORE_DLL)
    add_compile_definitions(OPS_DLL)
    add_compile_definitions(OPS_KERNEL_COMMON_DLL)
    add_compile_definitions(BACKEND_COMMON_DLL)
endif()

include_directories(${CORE_DIR}/mindrt)
include_directories(${CORE_DIR}/mindrt/include)

if((MSLITE_ENABLE_CONVERTER OR MSLITE_ENABLE_RUNTIME_GLOG))
    set(MSLITE_DEPS_GLOG on)
endif()

if(MSLITE_ENABLE_CONVERTER OR MSLITE_ENABLE_KERNEL_EXECUTOR)
    set(MSLITE_DEPS_PROTOBUF on)
endif()

if(NOT APPLE)
    if(PLATFORM_X86_64 OR MACHINE_LINUX_ARM64)
        if(NOT MSLITE_TARGET_SITEAI)
            set(MSLITE_DEPS_PYBIND11 on)
        else()
            set(MSLITE_DEPS_PYBIND11 off)
        endif()
    endif()
endif()

if(MSLITE_ENABLE_CONVERTER OR MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE)
    if(MSLITE_ENABLE_OPENCV)
        set(MSLITE_DEPS_OPENCV on)
        add_definitions(-DMSLITE_DEPS_OPENCV)
    endif()
    set(MSLITE_DEPS_EIGEN on)
endif()

if(MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE)
    if(NOT MSLITE_TARGET_SITEAI)
        set(MSLITE_DEPS_PYBIND11 on)
    else()
        set(MSLITE_DEPS_PYBIND11 off)
    endif()
endif()

include(${LITE_DIR}/cmake/lite_dependences.cmake)

if(MSLITE_GPU_BACKEND STREQUAL opencl AND NOT (MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE))
    add_definitions(-DGPU_OPENCL)
    gene_opencl(${CMAKE_CURRENT_SOURCE_DIR}/src/litert/kernel/opencl/cl)
    gene_opencl(${CMAKE_CURRENT_SOURCE_DIR}/src/litert/kernel/opencl/cl/int8)
    add_definitions(-DUSE_OPENCL_WRAPPER)
    add_definitions(-DMS_OPENCL_PROFILE=false)
    add_definitions(-DCL_TARGET_OPENCL_VERSION=200)
    add_definitions(-DCL_HPP_TARGET_OPENCL_VERSION=120)
    add_definitions(-DCL_HPP_MINIMUM_OPENCL_VERSION=120)
    add_compile_definitions(SUPPORT_GPU)
    include_directories(${OpenCL-Headers_SOURCE_DIR}/)
    include_directories(${OpenCL-CLHPP_SOURCE_DIR}/include)
endif()

file(GLOB FBS_FILES ${CMAKE_CURRENT_SOURCE_DIR}/schema/*.fbs)

ms_build_flatbuffers_lite(FBS_FILES ${CMAKE_CURRENT_SOURCE_DIR}/schema/ fbs_src ${CMAKE_BINARY_DIR}/schema "")
ms_build_flatbuffers_lite(FBS_FILES ${CMAKE_CURRENT_SOURCE_DIR}/schema/ fbs_inner_src ${CMAKE_BINARY_DIR}/schema/inner
        "inner")

if(MSLITE_ENABLE_CONVERTER)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/tools/converter)
endif()


if(MSLITE_ENABLE_FP16)
    add_compile_definitions(ENABLE_FP16)
    if(PLATFORM_ARM32)
        add_compile_definitions(ENABLE_ARM82_A32)
    endif()
endif()

if(MSLITE_ENABLE_MINDRT)
    add_compile_definitions(ENABLE_MINDRT)
endif()

if(PLATFORM_ARM32)
    if(NOT TARGET_FT04 AND NOT TARGET_FT78)
        add_definitions(-mfloat-abi=softfp -mfpu=neon)
    endif()
    add_compile_definitions(ENABLE_ARM32)
    add_compile_definitions(ENABLE_ARM)
endif()
if(PLATFORM_ARM64)
    add_compile_definitions(ENABLE_ARM64)
    add_compile_definitions(ENABLE_ARM)
endif()

if(NOT PLATFORM_ARM)
    if(MSLITE_ENABLE_SET_FLUSH)
        add_compile_definitions(ENABLE_SET_FLUSH)
    endif()
    if(MSLITE_ENABLE_AVX512)
        set(X86_64_SIMD "avx512")
        add_compile_definitions(ENABLE_SSE)
        add_compile_definitions(ENABLE_AVX)
        add_compile_definitions(ENABLE_AVX512)
    elseif(MSLITE_ENABLE_AVX)
        set(X86_64_SIMD "avx")
        add_compile_definitions(ENABLE_SSE)
        add_compile_definitions(ENABLE_AVX)
    elseif(MSLITE_ENABLE_SSE)
        set(X86_64_SIMD "sse")
        add_compile_definitions(ENABLE_SSE)
        if(NOT MSVC)
            set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -msse4.1")
            set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -msse4.1")
        endif()
    endif()
endif()

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/src/common/ops)
if(ANDROID_NDK_TOOLCHAIN_INCLUDED OR TARGET_OHOS_LITE OR TARGET_HIMIX)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/tools/converter/micro/coder)
endif()

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/src)
add_subdirectory(${NNACL_DIR} build)

if(MSLITE_ENABLE_TOOLS)
    if(NOT MSLITE_COMPILE_TWICE)
        add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/tools/benchmark)
        if(TARGET_HIMIX)
            add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/tools/converter/micro/providers/nnie nnie_micro)
        endif()
    endif()
    if(SUPPORT_TRAIN AND (NOT MSLITE_TARGET_SITEAI))
        add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/tools/benchmark_train)
    endif()
    if(NOT PLATFORM_ARM AND NOT WIN32 AND NOT (MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE))
        if(MSLITE_ENABLE_CROPPER)
            add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/tools/cropper)
        endif()
        add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/tools/schema_gen)
        add_dependencies(fbs_src gen_ops)
        add_dependencies(fbs_inner_src gen_ops)
    endif()
endif()

if(NOT WIN32 AND MSLITE_ENABLE_TESTCASES)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/test)
endif()

if(NOT APPLE)
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/file_list.cmake)
    include(${TOP_DIR}/cmake/package_lite.cmake)

    if(MSLITE_ENABLE_PACKAGE_WHEEL)
        if(PLATFORM_X86_64 OR MACHINE_LINUX_ARM64)
            add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/python)
        endif()
    else()
        message("MSLITE_ENABLE_PACKAGE_WHEEL=${MSLITE_ENABLE_PACKAGE_WHEEL} will not package python wheel")
    endif()
endif()
