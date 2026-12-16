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
# lite_llm tests: gtest unit tests, reusing the main repo's third-party gtest
# provisioning (cmake/external_libs/gtest.cmake) instead of a hand-rolled
# system fallback.
#
# ST (model-based end-to-end: export -> real-device inference) is not part of
# the CTest suite; run it via pytest, see tests/st/conftest.py.

# Reuse the main repo's third-party build infrastructure: mindspore_add_pkg
# (cmake/utils.cmake) provisions gtest from source (downloaded once, cached in
# $MSLIBS_CACHE_PATH or <build>/.mslib).  TOP_DIR anchors the strip/cache
# logic used inside utils.cmake.  gtest.cmake builds gtest with
# -D_GLIBCXX_USE_CXX11_ABI=0 unless ENABLE_GLIBCXX is set; default it to ON
# here so the provisioned gtest matches this module's ABI (the main repo sets
# the variable itself when integrating, which is then respected).
if(NOT DEFINED ENABLE_GLIBCXX)
    set(ENABLE_GLIBCXX ON)
endif()
include(${MSLITE_LLM_REPO_ROOT}/cmake/utils.cmake)
set(TOP_DIR ${MSLITE_LLM_REPO_ROOT})
# gtest cross-compilation for the OHOS target is not wired up (the main repo's
# gtest.cmake is reused as-is; a custom CMAKE_OPTION seed would leak into the
# shared third-party configure and break the Android STL linkage).  Cross
# builds therefore run the host gtest, which is fine for the unit-test
# harness used here.
include(${MSLITE_LLM_REPO_ROOT}/cmake/external_libs/gtest.cmake)

# golden.msl is gitignored (deterministically regenerable via
# data/gen_golden.py).  Generate it at configure time when missing so a
# fresh checkout works for both this CTest suite and the pytest suite;
# an existing file is left untouched.  msl_pack.py is stdlib-only, so any
# Python3 interpreter suffices.
find_package(Python3 QUIET COMPONENTS Interpreter)
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/golden.msl")
    if(Python3_Interpreter_FOUND)
        message(STATUS "Generating tests/data/golden.msl via gen_golden.py")
        execute_process(
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/data/gen_golden.py"
            RESULT_VARIABLE _golden_gen_result
        )
        if(NOT _golden_gen_result EQUAL 0)
            message(WARNING "gen_golden.py failed (${_golden_gen_result}); "
                "llm_msl_golden will fail until tests/data/golden.msl exists")
        endif()
    else()
        message(WARNING "Python3 interpreter not found; cannot auto-generate "
            "tests/data/golden.msl — llm_msl_golden will fail until it exists")
    endif()
endif()

if(Python3_Interpreter_FOUND AND NOT CMAKE_CROSSCOMPILING)
    add_test(NAME llm_embed_cli_json
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/py/embed_cli_json.py" $<TARGET_FILE:mslite-embed>)
endif()

# Every test executable links the shared entry (ut/gtest_main.cc) plus the
# provisioned gtest; there is no gtest_main library involved.
set(MSLITE_LLM_GTEST_MAIN ${CMAKE_CURRENT_SOURCE_DIR}/ut/gtest_main.cc)

# Unit test harness: executable + engine link + shared include dirs.
# add_test name derives from the target ("test_foo" -> "llm_foo").
function(mslite_llm_add_unit_test target_name source_file)
    add_executable(${target_name} ${source_file} ${MSLITE_LLM_GTEST_MAIN})
    target_link_libraries(${target_name} PRIVATE mslite_llm mindspore::gtest securec::securec)
    target_include_directories(${target_name} PRIVATE
        ${MSLITE_LLM_ROOT}/include
        ${MSLITE_LLM_ROOT}/src
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
    string(REGEX REPLACE "^test_" "" llm_test_name ${target_name})
    add_test(NAME llm_${llm_test_name} COMMAND ${target_name})
endfunction()

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/py/make_dflash_fixture.py"
    "${MSLITE_LLM_ROOT}/export/models/qwen3_4b_dflash/dflash_manifest.py")
execute_process(COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/py/make_dflash_fixture.py"
    "${CMAKE_CURRENT_BINARY_DIR}/dflash-fixture"
    RESULT_VARIABLE DFLASH_FIXTURE_RESULT)
if(NOT DFLASH_FIXTURE_RESULT EQUAL 0)
    message(FATAL_ERROR "Failed to generate DFlash test resources")
endif()
mslite_llm_add_unit_test(test_dflash_pipeline ut/test_dflash_pipeline.cc)
target_compile_definitions(test_dflash_pipeline PRIVATE
    DFLASH_FIXTURE="${CMAKE_CURRENT_BINARY_DIR}/dflash-fixture")

# Descriptor validation is host-testable through the NNRT function table.
mslite_llm_add_unit_test(test_nnrt_input_desc ut/test_nnrt_input_desc.cc)
if(NOT MSLITE_LLM_ENABLE_NNRT)
    target_sources(test_nnrt_input_desc PRIVATE
        ${MSLITE_LLM_ROOT}/src/backend/nnrt/nnrt_graph_executor.cc
        ${MSLITE_LLM_ROOT}/src/backend/nnrt/nnrt_wrapper.cc)
    target_link_libraries(test_nnrt_input_desc PRIVATE ${CMAKE_DL_LIBS})
endif()

mslite_llm_add_unit_test(test_sampler ut/test_sampler.cc)
mslite_llm_add_unit_test(test_bpe_codec ut/test_bpe_codec.cc)
mslite_llm_add_unit_test(test_lm_api ut/test_lm_api.cc)
mslite_llm_add_unit_test(test_llm_chat_template ut/test_llm_chat_template.cc)
mslite_llm_add_unit_test(test_manifest_validate ut/test_manifest_validate.cc)
mslite_llm_add_unit_test(test_lora_package ut/test_lora_package.cc)
mslite_llm_add_unit_test(test_manifest_lora ut/test_manifest_lora.cc)
# Engine-level LoRA contract through the public API (MSLLMBuildModel /
# MSLLMSetLora / MSLLMResetLora) over a fake graph executor.
mslite_llm_add_unit_test(test_llm_lora ut/test_llm_lora.cc)
# LlmGraphNode load-time configuration checks (no executor needed).
mslite_llm_add_unit_test(test_llm_graph_node ut/test_llm_graph_node.cc)
# Golden files live in tests/data/image_preprocess (regenerated by
# tests/py/gen_image_preprocess_golden.py); anchor the absolute path.
mslite_llm_add_unit_test(test_image_preprocess ut/test_image_preprocess.cc)
if(MSLITE_LLM_IMAGE_DECODE)
    target_compile_definitions(test_image_preprocess PRIVATE MSLITE_LLM_TEST_IMAGE_DECODE)
endif()
target_compile_definitions(test_image_preprocess PRIVATE
    MSL_PREPROCESS_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data/image_preprocess")

# Golden-file test: embeds the golden package path; no unit-test fixture include.
add_executable(test_msl_golden ut/test_msl_golden.cc ${MSLITE_LLM_GTEST_MAIN})
target_link_libraries(test_msl_golden PRIVATE mslite_llm mindspore::gtest securec::securec)
target_include_directories(test_msl_golden PRIVATE ${MSLITE_LLM_ROOT}/src)
target_compile_definitions(test_msl_golden PRIVATE
    MSL_GOLDEN_FILE="${CMAKE_CURRENT_SOURCE_DIR}/data/golden.msl")
add_test(NAME llm_msl_golden COMMAND test_msl_golden)
