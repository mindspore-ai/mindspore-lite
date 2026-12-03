remove_definitions(-DUSE_GLOG)

if(MSLITE_DEPS_OPENCV)
  link_directories(${opencv_INC}/../lib)
endif()

add_executable(converter_lite main.cc converter_flags.cc
              ${TOP_DIR}/mindspore-lite/src/common/log.cc
              ${TOP_DIR}/mindspore-lite/src/common/utils.cc
              ${CMAKE_CURRENT_SOURCE_DIR}/../../common/flag_parser.cc
              ${CMAKE_CURRENT_SOURCE_DIR}/../../common/string_util.cc
              ${TOP_DIR}/mindspore-lite/src/common/file_utils.cc
              # file_utils.cc calls MSLiteMalloc; compile the dispatch next to it so the executable
              # does not depend on libmindspore_converter.so exporting the symbol at runtime
              # (same self-contained pattern as benchmark/cropper/schema_gen).
              ${TOP_DIR}/mindspore-lite/src/litert/allocator_dispatch.cc)

target_link_libraries(converter_lite mindspore_converter mindspore_core mindspore::securec)
