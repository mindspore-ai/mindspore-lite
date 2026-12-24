# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
# lite_llm engine: mslite_llm shared library (libmindspore-lite-llm.so).
#
# Sources are collected per subsystem with file(GLOB ... CONFIGURE_DEPENDS), so
# new .cc files are picked up automatically on the next build. The NNRT backend
# directory is compiled in only when MSLITE_LLM_ENABLE_NNRT is on
# (backend-per-switch, directory per backend API).

# Module version is read once in the top-level CMakeLists.txt from
# export/version.txt (single source of truth, also used by the wheel and the
# release archive).

# Backends are a subsystem of their own: common/ holds the GraphExecutor
# contract shared by the graph pipeline, plus per-backend implementations,
# exposed to both engine libraries as OBJECT libraries.
# MSLITE_LLM_BACKENDS collects every backend OBJECT library; each backend
# directory appends its own object (see backend/nnrt/CMakeLists.txt) and the
# engine links the whole list.
set(MSLITE_LLM_BACKENDS "")
add_subdirectory(backend)

# Graph-pipeline engine (docs/GRAPH_PIPELINE.md): the API layer
# (pipeline + graph) is the only engine implementation.
file(GLOB LLM_PIPELINE_SOURCES CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/pipeline/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/graph/*.cc
)

file(GLOB_RECURSE LLM_SPECULATIVE_SOURCES CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/speculative/*.cc
)

file(GLOB LLM_TOKENIZER_SOURCES CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/tokenizer/*.cc
)

file(GLOB LLM_SOURCES CONFIGURE_DEPENDS
    ${LLM_PIPELINE_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/manifest/*.cc
    ${LLM_TOKENIZER_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/sampler/*.cc
    ${LLM_SPECULATIVE_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/vision/*.cc
)

if(MSLITE_LLM_IMAGE_DECODE)
    # The real embed pixel path (embed_pixels_decode.cc) replaces the stub and
    # pulls in the system image decoder (vision/image_decode.cc).
    list(REMOVE_ITEM LLM_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/pipeline/embed_pixels_stub.cc")
else()
    list(REMOVE_ITEM LLM_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/pipeline/embed_pixels_decode.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/vision/image_decode.cc")
endif()

add_library(mslite_llm SHARED ${LLM_SOURCES})
set_target_properties(mslite_llm PROPERTIES
    OUTPUT_NAME mindspore-lite-llm
)
target_compile_features(mslite_llm PUBLIC cxx_std_17)

# Merge the backend OBJECT libraries collected by backend/ and its subdirectories.
# securec supplies memcpy_s/memset_s/snprintf_s (statically linked).
target_link_libraries(mslite_llm PRIVATE
    ${MSLITE_LLM_BACKENDS} securec::securec mindspore::json ${MSLITE_LLM_IMAGE_LIBS})

target_include_directories(mslite_llm PUBLIC
    ${MSLITE_LLM_ROOT}/include
)

target_include_directories(mslite_llm PRIVATE
    ${MSLITE_LLM_ROOT}/src
    ${MSLITE_LLM_ROOT}/include
)

# Archive securec objects into the static engine so the released .a is
# self-contained (downstream links lib/libmindspore-lite-llm.a from the
# release tarball, where no libsecurec.a is shipped) — mirrors the main-repo
# fix in mindspore-lite/src/CMakeLists.txt.
if(NOT MSVC AND securec_LIB)
    set(SECUREC_OBJ_DIR ${CMAKE_BINARY_DIR}/securec_obj)
    file(REMOVE_RECURSE "${SECUREC_OBJ_DIR}")
    file(MAKE_DIRECTORY "${SECUREC_OBJ_DIR}")
    execute_process(COMMAND "${CMAKE_AR}" -x "${securec_LIB}"
            WORKING_DIRECTORY "${SECUREC_OBJ_DIR}"
            RESULT_VARIABLE _securec_extract_ret)
    if(NOT _securec_extract_ret EQUAL 0)
        message(FATAL_ERROR "Failed to extract objects from ${securec_LIB}")
    endif()
    file(GLOB SECUREC_OBJS "${SECUREC_OBJ_DIR}/*.o")
    if(NOT SECUREC_OBJS)
        message(FATAL_ERROR "No object files extracted from ${securec_LIB}; "
                "the static engine would miss securec symbols")
    endif()
endif()

# Static engine library: the device example links it statically so the
# packaged mslite-chat has no runtime .so dependency on the engine (the
# BinRunner memory loader on HarmonyOS cannot dlopen engine deps).
add_library(mslite_llm_static STATIC ${LLM_SOURCES})
set_target_properties(mslite_llm_static PROPERTIES
    OUTPUT_NAME mindspore-lite-llm
)
target_compile_features(mslite_llm_static PUBLIC cxx_std_17)

# Unit tests link against internal C++ symbols in the shared library.
if(CMAKE_SYSTEM_NAME STREQUAL "OHOS" AND CMAKE_BUILD_TYPE STREQUAL "Release" AND NOT MSLITE_LLM_BUILD_TESTS)
    foreach(target IN ITEMS mslite_llm mslite_llm_static ${MSLITE_LLM_BACKENDS})
        target_compile_options(${target} PRIVATE -Oz -fvisibility=hidden -fvisibility-inlines-hidden)
    endforeach()
    # Override -Oz for the tokenizer to preserve text encoding performance.
    set_property(SOURCE ${LLM_TOKENIZER_SOURCES} APPEND PROPERTY COMPILE_OPTIONS -Os)

    # Keep LLVM bitcode out of the archive, including the backend objects.
    target_compile_options(mslite_llm_static PRIVATE -fno-lto)
    foreach(backend IN LISTS MSLITE_LLM_BACKENDS)
        target_sources(mslite_llm_static PRIVATE $<TARGET_PROPERTY:${backend},SOURCES>)
        target_include_directories(mslite_llm_static PRIVATE $<TARGET_PROPERTY:${backend},INCLUDE_DIRECTORIES>)
        target_compile_options(${backend} PRIVATE -flto)
    endforeach()
    target_compile_options(mslite_llm PRIVATE -flto)
    target_link_options(mslite_llm PRIVATE -flto -Wl,--exclude-libs,ALL,--gc-sections,--icf=all,-s)
else()
    target_link_libraries(mslite_llm_static PRIVATE ${MSLITE_LLM_BACKENDS})
endif()

target_link_libraries(mslite_llm_static PRIVATE securec::securec mindspore::json ${MSLITE_LLM_IMAGE_LIBS})
target_sources(mslite_llm_static PRIVATE ${SECUREC_OBJS})

target_include_directories(mslite_llm_static PUBLIC
    ${MSLITE_LLM_ROOT}/include
)

target_include_directories(mslite_llm_static PRIVATE
    ${MSLITE_LLM_ROOT}/src
)

# ─── Install rules (consumed by build.sh packaging) ────────────────────
# Engine libs land in lib/, public headers in include/; the example binary
# (bin/) is installed by examples/CMakeLists.txt.  build.sh runs
# `cmake --install` into a staging dir and collects the wheel / .run
# packages itself — C++/Python/op.run joint packaging is not CPack's job.
install(TARGETS mslite_llm LIBRARY DESTINATION lib)
install(TARGETS mslite_llm_static ARCHIVE DESTINATION lib)
install(DIRECTORY ${MSLITE_LLM_ROOT}/include/llm DESTINATION include)
