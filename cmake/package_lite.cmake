include(CMakePackageConfigHelpers)

set(RUNTIME_PKG_NAME ${PKG_NAME_PREFIX}-${RUNTIME_COMPONENT_NAME})

set(CONVERTER_ROOT_DIR ${RUNTIME_PKG_NAME}/tools/converter)
set(CROPPER_ROOT_DIR ${RUNTIME_PKG_NAME}/tools/cropper)
set(BUILD_DIR ${TOP_DIR}/build)
set(TEST_CASE_DIR ${TOP_DIR}/mindspore-lite/test/build)
set(EXTENDRT_BUILD_DIR ${BUILD_DIR}/src/extendrt)
set(EXECUTOR_BUILD_DIR ${BUILD_DIR}/src/extendrt/unified_executor)

set(RUNTIME_DIR ${RUNTIME_PKG_NAME}/runtime)
set(RUNTIME_INC_DIR ${RUNTIME_PKG_NAME}/runtime/include)
set(RUNTIME_LIB_DIR ${RUNTIME_PKG_NAME}/runtime/lib)
set(PROVIDERS_LIB_DIR ${RUNTIME_PKG_NAME}/providers)
set(MIND_DATA_INC_DIR ${RUNTIME_PKG_NAME}/runtime/include/dataset)
set(TURBO_DIR ${RUNTIME_PKG_NAME}/runtime/third_party/libjpeg-turbo)
set(GLOG_DIR ${RUNTIME_PKG_NAME}/runtime/third_party/glog)
set(DNNL_DIR ${RUNTIME_PKG_NAME}/runtime/third_party/dnnl)
set(SECUREC_DIR ${RUNTIME_PKG_NAME}/runtime/third_party/securec)
set(MINDSPORE_LITE_LIB_NAME libmindspore-lite)
set(MINDSPORE_LITE_EXTENDRT_LIB_NAME libmindspore-lite)
set(MINDSPORE_CORE_LIB_NAME libmindspore_core)
set(MINDSPORE_OPS_LIB_NAME libmindspore_ops)
set(MINDSPORE_GE_LITERT_LIB_NAME libmsplugin-ge-litert)
set(MINDSPORE_LITE_ASCEND_NATIVE_PLUGIN libascend_native_plugin)
set(MINDSPORE_LITE_EXECUTOR_LIB_NAME liblite-unified-executor)
set(BENCHMARK_NAME benchmark)
set(MSLITE_NNIE_LIB_NAME libmslite_nnie)
set(MSLITE_PROPOSAL_LIB_NAME libmslite_proposal)
set(MICRO_NNIE_LIB_NAME libmicro_nnie)
set(DPICO_ACL_ADAPTER_LIB_NAME libdpico_acl_adapter)
set(BENCHMARK_ROOT_DIR ${RUNTIME_PKG_NAME}/tools/benchmark)
set(CUSTOM_KERNELS_ROOT_DIR ${RUNTIME_PKG_NAME}/tools/custom_kernels)

set(MINDSPORE_LITE_TRAIN_LIB_NAME libmindspore-lite-train)
set(BENCHMARK_TRAIN_NAME benchmark_train)
set(BENCHMARK_TRAIN_ROOT_DIR ${RUNTIME_PKG_NAME}/tools/benchmark_train)
file(GLOB JPEGTURBO_LIB_LIST ${jpeg_turbo_LIBPATH}/*.so*)

include(${TOP_DIR}/cmake/package_micro.cmake)

function(__install_white_list_ops)
    install(FILES
            ${TOP_DIR}/mindspore/mindspore/core/include/ops/base_operator.h
            DESTINATION ${CONVERTER_ROOT_DIR}/include/ops
            COMPONENT ${RUNTIME_COMPONENT_NAME}
            )
    install(FILES
            ${TOP_DIR}/mindspore/mindspore/ops/op_def/nn_op_name.h
            ${TOP_DIR}/mindspore/mindspore/ops/op_def/op_name.h
            DESTINATION ${CONVERTER_ROOT_DIR}/include/op_def
            COMPONENT ${RUNTIME_COMPONENT_NAME}
            )
    install(FILES
            ${TOP_DIR}/mindspore/mindspore/ops/ops_utils/op_constants.h
            DESTINATION ${CONVERTER_ROOT_DIR}/include/ops_utils
            COMPONENT ${RUNTIME_COMPONENT_NAME}
            )
    install(FILES
            ${TOP_DIR}/mindspore/mindspore/ops/infer/adam.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/all.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/apply_momentum.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/assert.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/audio_spectrogram.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/batch_to_space.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/batch_to_space_nd.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/ops_func_impl/communication/broadcast.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/clip.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/attention.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/constant_of_shape.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/crop.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/custom_extract_features.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/custom_normalize.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/custom_predict.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/depend.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/depth_to_space.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/detection_post_process.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/eltwise.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/fake_quant_with_min_max_vars.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/fake_quant_with_min_max_vars_per_channel.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/fake_quant_with_min_max_vars.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/fft_real.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/fft_imag.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/fill.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/fused_batch_norm.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/hashtable_lookup.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/instance_norm.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/leaky_relu.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/lp_normalization.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/lrn.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/lsh_projection.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/lstm.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/switch_layer.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/mfcc.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/mod.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/non_max_suppression.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/prior_box.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/quant_dtype_cast.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/resize.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/reverse_sequence.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/rfft.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/roi_pooling.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/sgd.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/sigmoid_cross_entropy_with_logits.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/skip_gram.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/softmax_cross_entropy_with_logits.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/space_to_batch.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/space_to_batch_nd.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/space_to_depth.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/sparse_softmax_cross_entropy_with_logits.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/sparse_to_dense.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/squared_difference.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/stack.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/switch.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/tensor_list_from_tensor.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/tensor_list_get_item.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/tensor_list_reserve.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/tensor_list_set_item.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/tensor_list_stack.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/unique.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/unsqueeze.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/unstack.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/where.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/scatter_nd_update.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/gru.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/invert_permutation.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/size.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/random_standard_normal.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/crop_and_resize.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/uniform_real.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/splice.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/call.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/custom.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/split_with_overlap.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/ragged_range.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/tensor_array.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/tensor_array_read.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/tensor_array_write.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/affine.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/ops_func_impl/communication/all_gather.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/ops_func_impl/communication/reduce_scatter.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/dynamic_quant.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/random_normal.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/tuple_get_item.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/tuple_get_item.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/scale.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/sub.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/conv2d_transpose.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/conv2d.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/topk.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/reduce.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/max_pool.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/make_tuple.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/return.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/pad.h
            DESTINATION ${CONVERTER_ROOT_DIR}/include/infer
            COMPONENT ${RUNTIME_COMPONENT_NAME}
            )
    install(FILES
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/activation.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/add_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/adder_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/arg_max_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/arg_min_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/avg_pool_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/conv2d_backprop_filter_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/conv2d_backprop_input_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/conv2d_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/conv2d_transpose_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/div_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/embedding_lookup_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/exp_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/full_connection.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/layer_norm_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/l2_normalize_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/mat_mul_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/max_pool_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/mul_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/pad_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/partial_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/pow_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/prelu_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/reduce_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/scale_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/slice_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/sub_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/tile_fusion.h
            ${TOP_DIR}/mindspore-lite/src/common/ops/primitive/topk_fusion.h
            DESTINATION ${CONVERTER_ROOT_DIR}/include/infer/cxx_api
            COMPONENT ${RUNTIME_COMPONENT_NAME}
            )
    file(GLOB GEN_OPS_NAME_H ${TOP_DIR}/mindspore/mindspore/ops/op_def/auto_generate/gen_ops_name_*.h)
    install(FILES
            ${TOP_DIR}/mindspore/mindspore/ops/include/primitive/auto_generate/gen_lite_ops.h
            ${GEN_OPS_NAME_H}
            DESTINATION ${CONVERTER_ROOT_DIR}/include/op_def/auto_generate
            COMPONENT ${RUNTIME_COMPONENT_NAME}
            )
endfunction()

if(WIN32)
    install(FILES ${TOP_DIR}/build/.commit_id DESTINATION ${RUNTIME_PKG_NAME}
            COMPONENT ${RUNTIME_COMPONENT_NAME})
else()
    install(FILES ${BUILD_DIR}/.commit_id DESTINATION ${RUNTIME_PKG_NAME}
            COMPONENT ${RUNTIME_COMPONENT_NAME})
endif()
if(NOT PLATFORM_MCU)
    install(DIRECTORY ${flatbuffers_INC}/ DESTINATION ${RUNTIME_INC_DIR}/third_party
            COMPONENT ${RUNTIME_COMPONENT_NAME})
endif()

if(ANDROID_NDK)
    set(glog_name libmindspore_glog.so)
else()
    set(glog_name libmindspore_glog.so.0.7.1)
endif()

if(PLATFORM_ARM64)
    if(SUPPORT_NPU)
        install(FILES ${DDK_LIB_PATH}/libhiai.so DESTINATION ${RUNTIME_DIR}/third_party/hiai_ddk/lib
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${DDK_LIB_PATH}/libhiai_ir.so DESTINATION ${RUNTIME_DIR}/third_party/hiai_ddk/lib
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${DDK_LIB_PATH}/libhiai_ir_build.so DESTINATION ${RUNTIME_DIR}/third_party/hiai_ddk/lib
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        if(EXISTS "${DDK_LIB_PATH}/libhiai_hcl_model_runtime.so")
            install(FILES ${DDK_LIB_PATH}/libhiai_hcl_model_runtime.so
                    DESTINATION ${RUNTIME_DIR}/third_party/hiai_ddk/lib COMPONENT ${RUNTIME_COMPONENT_NAME})
        endif()
    endif()
    install(FILES ${TOP_DIR}/mindspore-lite/include/kernel_interface.h DESTINATION ${RUNTIME_INC_DIR}
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(DIRECTORY ${TOP_DIR}/mindspore-lite/include/registry/ DESTINATION ${RUNTIME_INC_DIR}/registry
            COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "register_kernel_interface.h"
            PATTERN "register_kernel.h")
    if(SUPPORT_TRAIN)
        install(FILES ${BUILD_DIR}/src/${MINDSPORE_LITE_TRAIN_LIB_NAME}.so DESTINATION
                ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${BUILD_DIR}/src/${MINDSPORE_LITE_TRAIN_LIB_NAME}.a DESTINATION
                ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
    endif()
    install(FILES ${BUILD_DIR}/schema/model_generated.h DESTINATION ${RUNTIME_INC_DIR}/schema
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(FILES ${BUILD_DIR}/schema/ops_generated.h DESTINATION ${RUNTIME_INC_DIR}/schema
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(FILES ${BUILD_DIR}/schema/ops_types_generated.h DESTINATION ${RUNTIME_INC_DIR}/schema
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    if(MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE)
        install(FILES ${BUILD_DIR}/src/extendrt/${MINDSPORE_LITE_EXTENDRT_LIB_NAME}.so
                DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${EXTENDRT_BUILD_DIR}/delegate/graph_executor/litert/${MINDSPORE_GE_LITERT_LIB_NAME}.so
                DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        if(NOT MSLITE_TARGET_SITEAI)
            install(FILES ${EXECUTOR_BUILD_DIR}/${MINDSPORE_LITE_EXECUTOR_LIB_NAME}.so
                    DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        endif()
        install(FILES ${glog_LIBPATH}/${glog_name} DESTINATION ${RUNTIME_LIB_DIR}
                RENAME libmindspore_glog.so.0 COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(TARGETS mindspore_core mindspore_ops DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${BUILD_DIR}/src/extendrt/convert/libruntime_convert_plugin.so
                DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        if(MSLITE_ENABLE_ACL)
            install(FILES ${BUILD_DIR}/src/extendrt/delegate/ascend_acl/libascend_acl_plugin.so
                    DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
            if(NOT MSLITE_TARGET_SITEAI)
                install(FILES ${BUILD_DIR}/src/extendrt/delegate/ascend_ge/libascend_ge_plugin.so
                        DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
            endif()
            # AscendC custom-op vendor (one folder per SoC) + source-style activator.
            # Built by build_all_ops.sh into ${BUILD_DIR}/custom_ops_out AFTER cmake
            # configure and BEFORE `make package` (see build_lite.sh), so the existence
            # check MUST run at install time (CPack preinstall), not configure time. A
            # configure-time if(EXISTS) is always false here (the dir is created only
            # later), which silently drops tools/custom_kernels from the tar while the
            # wheel (a bash cp at build_all_ops time) still gets it. install(CODE) runs
            # during cmake --install, when the vendor is already built. Mirrors the
            # wheel's custom_ops_vendor/ tree (python/setup.py).
            # NOTE: COMPONENT ${RUNTIME_COMPONENT_NAME} is mandatory here. Without
            # it, install(CODE) falls into CMake's default "Unspecified" component,
            # while every other rule is in ${RUNTIME_COMPONENT_NAME} ("linux-aarch64").
            # CPack (CPACK_COMPONENTS_ALL = "linux-aarch64", set by user) only installs
            # that component during `make package`, so an untagged install(CODE) is
            # silently skipped -- the tar ships without tools/custom_kernels even though
            # the wheel (a plain bash cp) does. Mirrors the COMPONENT on the surrounding
            # install() rules so CPack picks it up.
            install(CODE "
                if(IS_DIRECTORY \"${BUILD_DIR}/custom_ops_out\")
                    message(STATUS \"[custom_kernels] install AscendC vendor + install.sh\")
                    file(INSTALL \"${BUILD_DIR}/custom_ops_out/\"
                        DESTINATION \"\${CMAKE_INSTALL_PREFIX}/${CUSTOM_KERNELS_ROOT_DIR}\"
                        USE_SOURCE_PERMISSIONS)
                    file(INSTALL \"${TOP_DIR}/mindspore-lite/tools/custom_kernels/ascend_ops/install.sh\"
                        DESTINATION \"\${CMAKE_INSTALL_PREFIX}/${CUSTOM_KERNELS_ROOT_DIR}\"
                        PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE
                            GROUP_READ GROUP_EXECUTE
                            WORLD_READ WORLD_EXECUTE)
                else()
                    message(STATUS \"[custom_kernels] no vendor at ${BUILD_DIR}/custom_ops_out; skipping\")
                endif()
            " COMPONENT ${RUNTIME_COMPONENT_NAME})
        endif()
        install(DIRECTORY ${TOP_DIR}/mindspore-lite/include/api DESTINATION ${RUNTIME_INC_DIR}/api
            COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "*.h")
    else()
        install(FILES ${BUILD_DIR}/src/${MINDSPORE_LITE_LIB_NAME}.so DESTINATION ${RUNTIME_LIB_DIR}
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${BUILD_DIR}/src/${MINDSPORE_LITE_LIB_NAME}.a DESTINATION ${RUNTIME_LIB_DIR}
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        if(MSLITE_ENABLE_ACL)
            install(FILES ${BUILD_DIR}/src/extendrt/delegate/ascend_acl/libascend_acl_plugin.so
                    DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        endif()
    endif()
    install(FILES ${TOP_DIR}/mindspore/mindspore/core/include/ir/dtype/type_id.h DESTINATION ${RUNTIME_INC_DIR}/ir/dtype
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(FILES
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/format.h
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/type_id.h
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/types.h
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/macros.h
            DESTINATION ${RUNTIME_INC_DIR}/mindapi/base
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(DIRECTORY ${TOP_DIR}/include/api/ DESTINATION ${RUNTIME_INC_DIR}/api
            COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "*.h" PATTERN "ops*" EXCLUDE)
    install(DIRECTORY ${TOP_DIR}/include/c_api/ DESTINATION ${RUNTIME_INC_DIR}/c_api
            COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "*.h")
    if(ANDROID_NDK_TOOLCHAIN_INCLUDED OR MSLITE_ENABLE_CONVERTER OR TARGET_HIMIX)
        __install_micro_wrapper()
    endif()
    if(MSLITE_ENABLE_RUNTIME_GLOG)
        # The .so is required at runtime by lite's DT_NEEDED; always shipped, not gated by profile.
        install(FILES ${glog_LIBPATH}/${glog_name} DESTINATION ${GLOG_DIR} RENAME libmindspore_glog.so.0
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        if(MSLITE_TARGET_SITEAI)
            # SAIE fallback .a: for direct glog use only; lite.a pulls in the .so through transitive deps.
            install(FILES ${glog_static_LIBPATH}/libmindspore_glog.a DESTINATION ${GLOG_DIR}
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
        endif()
    endif()
    if(MSLITE_ENABLE_TOOLS)
        if(NOT MSLITE_COMPILE_TWICE)
            install(TARGETS ${BENCHMARK_NAME} RUNTIME DESTINATION ${BENCHMARK_ROOT_DIR}
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
            if(TARGET_HIMIX)
                if(${MSLITE_REGISTRY_DEVICE}  STREQUAL "Hi3559A")
                    install(FILES ${BUILD_DIR}/tools/benchmark/nnie/${MSLITE_NNIE_LIB_NAME}.so
                            DESTINATION ${PROVIDERS_LIB_DIR}/${MSLITE_REGISTRY_DEVICE}
                            COMPONENT ${RUNTIME_COMPONENT_NAME})
                    install(FILES
                            ${BUILD_DIR}/tools/benchmark/nnie_proposal/${MSLITE_PROPOSAL_LIB_NAME}.so
                            DESTINATION ${PROVIDERS_LIB_DIR}/${MSLITE_REGISTRY_DEVICE}
                            COMPONENT ${RUNTIME_COMPONENT_NAME})
                    install(FILES
                            ${BUILD_DIR}/nnie_micro/${MICRO_NNIE_LIB_NAME}.so
                            DESTINATION ${PROVIDERS_LIB_DIR}/${MSLITE_REGISTRY_DEVICE}
                            COMPONENT ${RUNTIME_COMPONENT_NAME})
                endif()
            elseif(TARGET_MIX210)
                if(${MSLITE_REGISTRY_DEVICE}  STREQUAL "SD3403" AND (NOT MSLITE_ENABLE_ACL))
                    install(FILES ${BUILD_DIR}/tools/benchmark/dpico/${DPICO_ACL_ADAPTER_LIB_NAME}.so
                            DESTINATION ${PROVIDERS_LIB_DIR}/${MSLITE_REGISTRY_DEVICE}
                            COMPONENT ${RUNTIME_COMPONENT_NAME})
                endif()
            endif()
        endif()
        if(SUPPORT_TRAIN AND (NOT MSLITE_TARGET_SITEAI))
            install(TARGETS ${BENCHMARK_TRAIN_NAME} RUNTIME DESTINATION ${BENCHMARK_TRAIN_ROOT_DIR} COMPONENT
                    ${RUNTIME_COMPONENT_NAME})
        endif()
        if(MSLITE_ENABLE_CONVERTER)
            install(DIRECTORY ${TOP_DIR}/mindspore-lite/include/registry/ DESTINATION
                    ${CONVERTER_ROOT_DIR}/include/registry COMPONENT ${RUNTIME_COMPONENT_NAME}
                    PATTERN "opencl_runtime_wrapper.h" EXCLUDE)
            install(FILES ${API_HEADER}  DESTINATION ${CONVERTER_ROOT_DIR}/include/api
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
            install(FILES ${MINDAPI_BASE_HEADER} DESTINATION ${CONVERTER_ROOT_DIR}/include/mindapi/base
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
            install(FILES ${MINDAPI_IR_HEADER} DESTINATION ${CONVERTER_ROOT_DIR}/include/mindapi/ir
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
            __install_white_list_ops()
            install(DIRECTORY ${BUILD_DIR}/schema/
                    DESTINATION ${CONVERTER_ROOT_DIR}/include/schema
                    COMPONENT ${RUNTIME_COMPONENT_NAME}
                    FILES_MATCHING PATTERN "*.h" PATTERN "schema_generated.h" EXCLUDE)
            install(DIRECTORY ${flatbuffers_INC}/ DESTINATION ${CONVERTER_ROOT_DIR}/include/third_party
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
            install(DIRECTORY ${glog_LIBPATH}/../include/glog/
                    DESTINATION ${CONVERTER_ROOT_DIR}/include/third_party/glog
                    COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "*.h")
            install(DIRECTORY ${securec_INC}
                    DESTINATION ${CONVERTER_ROOT_DIR}/include/third_party/securec
                    COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "*.h")
            install(TARGETS converter_lite RUNTIME DESTINATION ${CONVERTER_ROOT_DIR}/converter
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
            install(FILES ${BUILD_DIR}/tools/converter/libmindspore_converter.so
                    DESTINATION ${CONVERTER_ROOT_DIR}/lib COMPONENT ${RUNTIME_COMPONENT_NAME})
            install(FILES ${BUILD_DIR}/tools/converter/registry/libmslite_converter_plugin.so
                    DESTINATION ${CONVERTER_ROOT_DIR}/lib COMPONENT ${RUNTIME_COMPONENT_NAME})
            install(DIRECTORY ${TOP_DIR}/third_party/proto/ DESTINATION ${CONVERTER_ROOT_DIR}/third_party/proto
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
            # converter_lite and mindspore_core.so both depend on shared glog, so the .so is always shipped.
            install(FILES ${glog_LIBPATH}/${glog_name} DESTINATION ${CONVERTER_ROOT_DIR}/lib
                    RENAME libmindspore_glog.so.0 COMPONENT ${RUNTIME_COMPONENT_NAME})
            if(MSLITE_TARGET_SITEAI)
                install(FILES ${glog_static_LIBPATH}/libmindspore_glog.a DESTINATION ${CONVERTER_ROOT_DIR}/lib
                        COMPONENT ${RUNTIME_COMPONENT_NAME})
            endif()
            install(TARGETS mindspore_core mindspore_ops DESTINATION ${CONVERTER_ROOT_DIR}/lib
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
            if(MSLITE_ENABLE_OPENCV)
                install(FILES ${opencv_LIBPATH}/libopencv_core.so.4.11.0
                        DESTINATION ${CONVERTER_ROOT_DIR}/lib RENAME libopencv_core.so.411
                        COMPONENT ${RUNTIME_COMPONENT_NAME})
                install(FILES ${opencv_LIBPATH}/libopencv_imgcodecs.so.4.11.0
                        DESTINATION ${CONVERTER_ROOT_DIR}/lib RENAME libopencv_imgcodecs.so.411
                        COMPONENT ${RUNTIME_COMPONENT_NAME})
                install(FILES ${opencv_LIBPATH}/libopencv_imgproc.so.4.11.0
                        DESTINATION ${CONVERTER_ROOT_DIR}/lib RENAME libopencv_imgproc.so.411
                        COMPONENT ${RUNTIME_COMPONENT_NAME})
            endif()
            if(MSLITE_ENABLE_ACL)
                set(LITE_ACL_DIR ${BUILD_DIR}/tools/converter/adapter/acl)
                if(MSLITE_ENABLE_RUNTIME_CONVERT)
                    install(FILES ${glog_LIBPATH}/${glog_name} DESTINATION ${RUNTIME_LIB_DIR}
                            RENAME libmindspore_glog.so.0 COMPONENT ${RUNTIME_COMPONENT_NAME})
                    install(TARGETS mindspore_core mindspore_ops DESTINATION ${CONVERTER_ROOT_DIR}/lib
                            COMPONENT ${RUNTIME_COMPONENT_NAME})
                endif()
                install(FILES ${LITE_ACL_DIR}/libascend_pass_plugin.so DESTINATION ${CONVERTER_ROOT_DIR}/lib
                        COMPONENT ${RUNTIME_COMPONENT_NAME})
                install(FILES ${LITE_ACL_DIR}/_mindspore_transform_graph_ir/libmindspore_graph_ir_lite.so DESTINATION
                        ${CONVERTER_ROOT_DIR}/lib COMPONENT ${RUNTIME_COMPONENT_NAME})
                install(FILES ${LITE_ACL_DIR}/_mindspore_transform_graph_ir/libmindspore_graph_ir_lite.so DESTINATION
                        ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
            endif()

            if(MSLITE_ENABLE_DPICO_ATC_ADAPTER)
                install(FILES ${BUILD_DIR}/tools/converter/adapter/dpico/libdpico_atc_adapter.so
                        DESTINATION ${CONVERTER_ROOT_DIR}/providers/SD3403 COMPONENT ${RUNTIME_COMPONENT_NAME})
                if(MSLITE_ENABLE_TOOLS)
                    install(TARGETS ${BENCHMARK_NAME} RUNTIME DESTINATION ${BENCHMARK_ROOT_DIR}
                            COMPONENT ${RUNTIME_COMPONENT_NAME})
                endif()
            endif()

            if(MSLITE_ENABLE_RUNTIME_GLOG)
                install(DIRECTORY ${glog_LIBPATH}/../include/glog/ DESTINATION ${RUNTIME_INC_DIR}/third_party/glog
                        COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "*.h")
                # The .so is required at runtime by lite's DT_NEEDED; always shipped, not gated by profile.
                install(FILES ${glog_LIBPATH}/${glog_name} DESTINATION ${GLOG_DIR}
                        RENAME libmindspore_glog.so.0 COMPONENT ${RUNTIME_COMPONENT_NAME})
                if(MSLITE_TARGET_SITEAI)
                    install(FILES ${glog_static_LIBPATH}/libmindspore_glog.a DESTINATION ${GLOG_DIR}
                            COMPONENT ${RUNTIME_COMPONENT_NAME})
                endif()
            endif()
            if(MSLITE_ENABLE_RUNTIME_CONVERT)
                install(FILES ${BUILD_DIR}/tools/converter/registry/libmslite_converter_plugin.so
                        DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
                if(MSLITE_ENABLE_OPENCV)
                    install(FILES ${opencv_LIBPATH}/libopencv_core.so.4.11.0
                            DESTINATION ${RUNTIME_LIB_DIR} RENAME libopencv_core.so.411
                            COMPONENT ${RUNTIME_COMPONENT_NAME})
                    install(FILES ${opencv_LIBPATH}/libopencv_imgcodecs.so.4.11.0
                            DESTINATION ${RUNTIME_LIB_DIR} RENAME libopencv_imgcodecs.so.411
                            COMPONENT ${RUNTIME_COMPONENT_NAME})
                    install(FILES ${opencv_LIBPATH}/libopencv_imgproc.so.4.11.0
                            DESTINATION ${RUNTIME_LIB_DIR} RENAME libopencv_imgproc.so.411
                            COMPONENT ${RUNTIME_COMPONENT_NAME})
                endif()
            endif()
            if((MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE)
                AND MSLITE_ENABLE_GRAPH_KERNEL AND CMAKE_SYSTEM_NAME MATCHES "Linux")
                if(EXISTS ${BUILD_DIR}/akg)
                    set(AKG_PATH ${BUILD_DIR}/akg)
                    file(REMOVE_RECURSE ${AKG_PATH}/build/akg/lib)
                    install(DIRECTORY  ${AKG_PATH}/build/akg
                            DESTINATION ${BUILD_DIR}/package/mindspore_lite
                            COMPONENT ${RUNTIME_COMPONENT_NAME})
                    install(FILES ${AKG_PATH}/${AKG_PKG_PATH}
                            DESTINATION ${RUNTIME_PKG_NAME}/tools/akg
                            COMPONENT ${RUNTIME_COMPONENT_NAME})
                    install(FILES ${AKG_PATH}/${AKG_PKG_PATH}.sha256
                            DESTINATION ${RUNTIME_PKG_NAME}/tools/akg
                            COMPONENT ${RUNTIME_COMPONENT_NAME})
                    install(FILES ${AKG_PATH}/build/libakg.so
                            DESTINATION ${BUILD_DIR}/package/mindspore_lite/lib
                            COMPONENT ${RUNTIME_COMPONENT_NAME})
                endif()
            endif()
        endif()
    endif()
    if(MSLITE_ENABLE_TESTCASES)
        install(FILES ${BUILD_DIR}/test/lite-test DESTINATION ${TEST_CASE_DIR}
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(DIRECTORY ${BUILD_DIR}/src/ DESTINATION ${TEST_CASE_DIR}
                COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "*.so")
        install(FILES ${JPEGTURBO_LIB_LIST} DESTINATION ${TEST_CASE_DIR})
        if(SUPPORT_NPU)
            install(FILES ${DDK_LIB_PATH}/libhiai.so DESTINATION ${TEST_CASE_DIR}
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
            install(FILES ${DDK_LIB_PATH}/libhiai_ir.so DESTINATION ${TEST_CASE_DIR}
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
            install(FILES ${DDK_LIB_PATH}/libhiai_ir_build.so DESTINATION ${TEST_CASE_DIR}
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
            if(EXISTS "${DDK_LIB_PATH}/libhiai_hcl_model_runtime.so")
                install(FILES ${DDK_LIB_PATH}/libhiai_hcl_model_runtime.so
                        DESTINATION ${TEST_CASE_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
            endif()
        endif()
    endif()
elseif(PLATFORM_ARM32)
    if(SUPPORT_NPU)
        install(FILES ${DDK_LIB_PATH}/libhiai.so DESTINATION ${RUNTIME_DIR}/third_party/hiai_ddk/lib
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${DDK_LIB_PATH}/libhiai_ir.so DESTINATION ${RUNTIME_DIR}/third_party/hiai_ddk/lib
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${DDK_LIB_PATH}/libhiai_ir_build.so DESTINATION ${RUNTIME_DIR}/third_party/hiai_ddk/lib
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        if(EXISTS "${DDK_LIB_PATH}/libhiai_hcl_model_runtime.so")
            install(FILES ${DDK_LIB_PATH}/libhiai_hcl_model_runtime.so
                    DESTINATION ${RUNTIME_DIR}/third_party/hiai_ddk/lib COMPONENT ${RUNTIME_COMPONENT_NAME})
        endif()
    endif()
    install(FILES ${TOP_DIR}/mindspore-lite/include/kernel_interface.h DESTINATION ${RUNTIME_INC_DIR}
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(DIRECTORY ${TOP_DIR}/mindspore-lite/include/registry/ DESTINATION ${RUNTIME_INC_DIR}/registry
            COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "register_kernel_interface.h"
            PATTERN "register_kernel.h")
    if(SUPPORT_TRAIN)
        install(FILES ${BUILD_DIR}/src/${MINDSPORE_LITE_TRAIN_LIB_NAME}.so DESTINATION
                ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${BUILD_DIR}/src/${MINDSPORE_LITE_TRAIN_LIB_NAME}.a DESTINATION
                ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
    endif()
    install(FILES ${BUILD_DIR}/schema/model_generated.h DESTINATION ${RUNTIME_INC_DIR}/schema
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(FILES ${BUILD_DIR}/schema/ops_generated.h DESTINATION ${RUNTIME_INC_DIR}/schema
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(FILES ${BUILD_DIR}/schema/ops_types_generated.h DESTINATION ${RUNTIME_INC_DIR}/schema
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    if(MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE)
        install(FILES ${BUILD_DIR}/src/extendrt/${MINDSPORE_LITE_EXTENDRT_LIB_NAME}.so
                DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${EXTENDRT_BUILD_DIR}/delegate/graph_executor/litert/${MINDSPORE_GE_LITERT_LIB_NAME}.so
                DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        if(NOT MSLITE_TARGET_SITEAI)
            install(FILES ${EXECUTOR_BUILD_DIR}/${MINDSPORE_LITE_EXECUTOR_LIB_NAME}.so
                    DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        endif()
        install(FILES ${glog_LIBPATH}/${glog_name} DESTINATION ${RUNTIME_LIB_DIR}
                RENAME libmindspore_glog.so.0 COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(TARGETS mindspore_core mindspore_ops DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${BUILD_DIR}/src/extendrt/convert/libruntime_convert_plugin.so
                DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        if(MSLITE_ENABLE_ACL)
            install(FILES ${BUILD_DIR}/src/extendrt/delegate/ascend_acl/libascend_acl_plugin.so
                    DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
            if(NOT MSLITE_TARGET_SITEAI)
                install(FILES ${BUILD_DIR}/src/extendrt/delegate/ascend_ge/libascend_ge_plugin.so
                        DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
            endif()
        endif()
    else()
        install(FILES ${BUILD_DIR}/src/${MINDSPORE_LITE_LIB_NAME}.so DESTINATION ${RUNTIME_LIB_DIR}
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${BUILD_DIR}/src/${MINDSPORE_LITE_LIB_NAME}.a DESTINATION ${RUNTIME_LIB_DIR}
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        if(MSLITE_ENABLE_ACL)
            install(FILES ${BUILD_DIR}/src/extendrt/delegate/ascend_acl/libascend_acl_plugin.so
                    DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        endif()
    endif()
    install(FILES ${TOP_DIR}/mindspore/mindspore/core/include/ir/dtype/type_id.h DESTINATION ${RUNTIME_INC_DIR}/ir/dtype
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(FILES
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/format.h
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/type_id.h
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/types.h
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/macros.h
            DESTINATION ${RUNTIME_INC_DIR}/mindapi/base
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(DIRECTORY ${TOP_DIR}/include/api/ DESTINATION ${RUNTIME_INC_DIR}/api
            COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "*.h" PATTERN "ops*" EXCLUDE)
    install(DIRECTORY ${TOP_DIR}/include/c_api/ DESTINATION ${RUNTIME_INC_DIR}/c_api
            COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "*.h")
    if(ANDROID_NDK_TOOLCHAIN_INCLUDED OR MSLITE_ENABLE_CONVERTER OR TARGET_OHOS_LITE OR TARGET_HIMIX)
        __install_micro_wrapper()
    endif()
    if(MSLITE_ENABLE_RUNTIME_GLOG)
        # The .so is required at runtime by lite's DT_NEEDED; always shipped, not gated by profile.
        install(FILES ${glog_LIBPATH}/${glog_name} DESTINATION ${GLOG_DIR} RENAME libmindspore_glog.so.0
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        if(MSLITE_TARGET_SITEAI)
            # SAIE fallback .a: for direct glog use only; lite.a pulls in the .so through transitive deps.
            install(FILES ${glog_static_LIBPATH}/libmindspore_glog.a DESTINATION ${GLOG_DIR}
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
        endif()
    endif()
    if(MSLITE_ENABLE_TOOLS AND NOT TARGET_OHOS_LITE)
        if(NOT MSLITE_COMPILE_TWICE)
            install(TARGETS ${BENCHMARK_NAME} RUNTIME
                    DESTINATION ${BENCHMARK_ROOT_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
            if(TARGET_HIMIX)
                if(${MSLITE_REGISTRY_DEVICE}  STREQUAL "Hi3516D" OR ${MSLITE_REGISTRY_DEVICE}  STREQUAL "Hi3519A")
                    install(FILES ${BUILD_DIR}/tools/benchmark/nnie/${MSLITE_NNIE_LIB_NAME}.so
                            DESTINATION ${PROVIDERS_LIB_DIR}/${MSLITE_REGISTRY_DEVICE}
                            COMPONENT ${RUNTIME_COMPONENT_NAME})
                    install(FILES
                            ${BUILD_DIR}/tools/benchmark/nnie_proposal/${MSLITE_PROPOSAL_LIB_NAME}.so
                            DESTINATION ${PROVIDERS_LIB_DIR}/${MSLITE_REGISTRY_DEVICE}
                            COMPONENT ${RUNTIME_COMPONENT_NAME})
                    install(FILES
                            ${BUILD_DIR}/nnie_micro/${MICRO_NNIE_LIB_NAME}.so
                            DESTINATION ${PROVIDERS_LIB_DIR}/${MSLITE_REGISTRY_DEVICE}
                            COMPONENT ${RUNTIME_COMPONENT_NAME})
                endif()
            endif()
        endif()
        if(SUPPORT_TRAIN AND (NOT MSLITE_TARGET_SITEAI))
            install(TARGETS ${BENCHMARK_TRAIN_NAME} RUNTIME DESTINATION ${BENCHMARK_TRAIN_ROOT_DIR} COMPONENT
                    ${RUNTIME_COMPONENT_NAME})
        endif()
    endif()
elseif(WIN32)
    get_filename_component(CXX_DIR ${CMAKE_CXX_COMPILER} PATH)
    file(GLOB LIB_LIST ${CXX_DIR}/libstdc++-6.dll ${CXX_DIR}/libwinpthread-1.dll
            ${CXX_DIR}/libssp-0.dll ${CXX_DIR}/libgcc_s_*-1.dll)
    if(MSLITE_ENABLE_CONVERTER)
        install(FILES ${TOP_DIR}/build/mindspore/tools/converter/converter_lite/converter_lite.exe
                DESTINATION ${CONVERTER_ROOT_DIR}/converter COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${TOP_DIR}/build/mindspore/tools/converter/libmindspore_converter.dll
                DESTINATION ${CONVERTER_ROOT_DIR}/lib COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${LIB_LIST} DESTINATION ${CONVERTER_ROOT_DIR}/lib COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${TOP_DIR}/build/mindspore/tools/converter/registry/libmslite_converter_plugin.dll
                DESTINATION ${CONVERTER_ROOT_DIR}/lib COMPONENT ${RUNTIME_COMPONENT_NAME})
        file(GLOB GLOG_LIB_LIST ${glog_LIBPATH}/../bin/*.dll)
        install(FILES ${GLOG_LIB_LIST} DESTINATION ${CONVERTER_ROOT_DIR}/lib
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(TARGETS mindspore_core mindspore_ops DESTINATION ${CONVERTER_ROOT_DIR}/lib
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        if(MSLITE_ENABLE_OPENCV)
            file(GLOB_RECURSE OPENCV_LIB_LIST
                    ${opencv_LIBPATH}/../bin/libopencv_core*
                    ${opencv_LIBPATH}/../bin/libopencv_imgcodecs*
                    ${opencv_LIBPATH}/../bin/libopencv_imgproc*
                    )
            install(FILES ${OPENCV_LIB_LIST} DESTINATION ${CONVERTER_ROOT_DIR}/lib COMPONENT ${RUNTIME_COMPONENT_NAME})
        endif()
        if(NOT MSVC AND NOT (MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE))
            __install_micro_wrapper()
        endif()
    endif()
    if(MSLITE_ENABLE_TOOLS)
        if(MSVC)
            install(FILES ${TOP_DIR}/build/mindspore/tools/benchmark/${BENCHMARK_NAME}.exe
                    DESTINATION ${BENCHMARK_ROOT_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        else()
            install(TARGETS ${BENCHMARK_NAME} RUNTIME DESTINATION ${BENCHMARK_ROOT_DIR}
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
        endif()
        if(SUPPORT_TRAIN AND (NOT MSLITE_TARGET_SITEAI))
            install(TARGETS ${BENCHMARK_TRAIN_NAME} RUNTIME DESTINATION ${BENCHMARK_TRAIN_ROOT_DIR} COMPONENT
                    ${RUNTIME_COMPONENT_NAME})
        endif()
    endif()
    if(MSLITE_ENABLE_RUNTIME_GLOG)
        file(GLOB GLOG_LIB_LIST ${glog_LIBPATH}/../bin/*.dll)
        install(FILES ${GLOG_LIB_LIST} DESTINATION ${GLOG_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
    endif()
    install(FILES ${TOP_DIR}/mindspore-lite/include/kernel_interface.h DESTINATION ${RUNTIME_INC_DIR}
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(DIRECTORY ${TOP_DIR}/mindspore-lite/include/registry/ DESTINATION ${RUNTIME_INC_DIR}/registry
            COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "register_kernel_interface.h"
            PATTERN "register_kernel.h")
    install(FILES ${TOP_DIR}/build/mindspore/schema/model_generated.h DESTINATION ${RUNTIME_INC_DIR}/schema
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(FILES ${TOP_DIR}/build/mindspore/schema/ops_generated.h DESTINATION ${RUNTIME_INC_DIR}/schema
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(FILES ${TOP_DIR}/build/mindspore/schema/ops_types_generated.h DESTINATION ${RUNTIME_INC_DIR}/schema
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(FILES ${TOP_DIR}/mindspore/mindspore/core/include/ir/dtype/type_id.h DESTINATION ${RUNTIME_INC_DIR}/ir/dtype
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(FILES
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/format.h
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/type_id.h
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/types.h
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/macros.h
            DESTINATION ${RUNTIME_INC_DIR}/mindapi/base
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(DIRECTORY ${TOP_DIR}/include/api/ DESTINATION ${RUNTIME_INC_DIR}/api
            COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "*.h" PATTERN "ops*" EXCLUDE)
    install(DIRECTORY ${TOP_DIR}/include/c_api/ DESTINATION ${RUNTIME_INC_DIR}/c_api
            COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "*.h")
    if(MSVC)
        install(FILES ${TOP_DIR}/build/mindspore/src/${MINDSPORE_LITE_LIB_NAME}.lib DESTINATION ${RUNTIME_LIB_DIR}
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${TOP_DIR}/build/mindspore/src/${MINDSPORE_LITE_LIB_NAME}.dll DESTINATION ${RUNTIME_LIB_DIR}
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${TOP_DIR}/build/mindspore/src/${MINDSPORE_LITE_LIB_NAME}.dll.lib DESTINATION ${RUNTIME_LIB_DIR}
                COMPONENT ${RUNTIME_COMPONENT_NAME})
    else()
        install(FILES ${TOP_DIR}/build/mindspore/src/${MINDSPORE_LITE_LIB_NAME}.a DESTINATION ${RUNTIME_LIB_DIR}
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${TOP_DIR}/build/mindspore/src/${MINDSPORE_LITE_LIB_NAME}.dll.a DESTINATION ${RUNTIME_LIB_DIR}
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${TOP_DIR}/build/mindspore/src/${MINDSPORE_LITE_LIB_NAME}.dll DESTINATION ${RUNTIME_LIB_DIR}
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${LIB_LIST} DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
    endif()
elseif(PLATFORM_MCU)
    __install_micro_wrapper()
    install(DIRECTORY ${TOP_DIR}/include/c_api/ DESTINATION ${RUNTIME_INC_DIR}/c_api
            COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "*.h")
else()
    install(FILES ${TOP_DIR}/mindspore-lite/include/kernel_interface.h DESTINATION ${RUNTIME_INC_DIR}
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(DIRECTORY ${TOP_DIR}/mindspore-lite/include/registry/ DESTINATION ${RUNTIME_INC_DIR}/registry
            COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "register_kernel_interface.h"
            PATTERN "register_kernel.h")
    if(SUPPORT_TRAIN)
        install(FILES ${BUILD_DIR}/src/${MINDSPORE_LITE_TRAIN_LIB_NAME}.so DESTINATION
                ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${BUILD_DIR}/src/${MINDSPORE_LITE_TRAIN_LIB_NAME}.a DESTINATION
                ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
    endif()
    install(FILES ${BUILD_DIR}/schema/model_generated.h DESTINATION ${RUNTIME_INC_DIR}/schema
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(FILES ${BUILD_DIR}/schema/ops_generated.h DESTINATION ${RUNTIME_INC_DIR}/schema
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(FILES ${BUILD_DIR}/schema/ops_types_generated.h DESTINATION ${RUNTIME_INC_DIR}/schema
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(FILES ${TOP_DIR}/mindspore/mindspore/core/include/ir/dtype/type_id.h DESTINATION ${RUNTIME_INC_DIR}/ir/dtype
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(FILES
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/format.h
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/type_id.h
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/types.h
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/macros.h
            DESTINATION ${RUNTIME_INC_DIR}/mindapi/base
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(DIRECTORY ${TOP_DIR}/include/api/ DESTINATION ${RUNTIME_INC_DIR}/api
            COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "*.h" PATTERN "ops*" EXCLUDE)
    install(DIRECTORY ${TOP_DIR}/include/c_api/ DESTINATION ${RUNTIME_INC_DIR}/c_api
            COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "*.h")
    if(MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE)
        install(DIRECTORY ${TOP_DIR}/mindspore-lite/include/api/ DESTINATION ${RUNTIME_INC_DIR}/api
            COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "*.h")
        install(FILES ${BUILD_DIR}/src/extendrt/${MINDSPORE_LITE_EXTENDRT_LIB_NAME}.so
                DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${EXTENDRT_BUILD_DIR}/delegate/graph_executor/litert/${MINDSPORE_GE_LITERT_LIB_NAME}.so
                DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        if(NOT MSLITE_TARGET_SITEAI)
            install(FILES ${EXECUTOR_BUILD_DIR}/${MINDSPORE_LITE_EXECUTOR_LIB_NAME}.so
                    DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        endif()
        install(FILES ${glog_LIBPATH}/${glog_name} DESTINATION ${RUNTIME_LIB_DIR}
                RENAME libmindspore_glog.so.0 COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(TARGETS mindspore_core mindspore_ops DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${BUILD_DIR}/src/extendrt/convert/libruntime_convert_plugin.so
                DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        if(MSLITE_ENABLE_ACL)
            install(FILES ${BUILD_DIR}/src/extendrt/delegate/ascend_acl/libascend_acl_plugin.so
                    DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
            if(NOT MSLITE_TARGET_SITEAI)
                install(FILES ${BUILD_DIR}/src/extendrt/delegate/ascend_ge/libascend_ge_plugin.so
                        DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
            endif()
            if(MSLITE_ASCEND_TARGET)
                install(TARGETS ascend_native_plugin
                DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
                if(TARGET ascend_native_kernels_impl)
                        install(TARGETS ascend_native_kernels_impl
                        DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
                endif()
                install(TARGETS hccl_plugin
                DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
            endif()
        endif()
    else()
        install(FILES ${BUILD_DIR}/src/${MINDSPORE_LITE_LIB_NAME}.so DESTINATION ${RUNTIME_LIB_DIR}
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${BUILD_DIR}/src/${MINDSPORE_LITE_LIB_NAME}.a DESTINATION ${RUNTIME_LIB_DIR}
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        if(MSLITE_ENABLE_ACL)
            install(FILES ${BUILD_DIR}/src/extendrt/delegate/ascend_acl/libascend_acl_plugin.so
                    DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        endif()
    endif()
    if(MSLITE_ENABLE_RUNTIME_GLOG)
        # The .so is required at runtime by lite's DT_NEEDED; always shipped, not gated by profile.
        install(FILES ${glog_LIBPATH}/${glog_name} DESTINATION ${GLOG_DIR} RENAME libmindspore_glog.so.0
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        if(MSLITE_TARGET_SITEAI)
            # SAIE fallback .a: for direct glog use only; lite.a pulls in the .so through transitive deps.
            install(FILES ${glog_static_LIBPATH}/libmindspore_glog.a DESTINATION ${GLOG_DIR}
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
        endif()
        install(DIRECTORY ${glog_LIBPATH}/../include/glog/ DESTINATION ${RUNTIME_INC_DIR}/third_party/glog
                COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "*.h")
    endif()
    if(MSLITE_ENABLE_CONVERTER)
        install(FILES ${TOP_DIR}/mindspore-lite/include/kernel_interface.h DESTINATION ${CONVERTER_ROOT_DIR}/include
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(DIRECTORY ${TOP_DIR}/mindspore-lite/include/registry/ DESTINATION ${CONVERTER_ROOT_DIR}/include/registry
                COMPONENT ${RUNTIME_COMPONENT_NAME}
                PATTERN "opencl_runtime_wrapper.h" EXCLUDE)
        install(FILES ${API_HEADER}  DESTINATION ${CONVERTER_ROOT_DIR}/include/api
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${MINDAPI_BASE_HEADER} DESTINATION ${CONVERTER_ROOT_DIR}/include/mindapi/base
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${MINDAPI_IR_HEADER} DESTINATION ${CONVERTER_ROOT_DIR}/include/mindapi/ir
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        __install_white_list_ops()
        install(DIRECTORY ${BUILD_DIR}/schema/ DESTINATION ${CONVERTER_ROOT_DIR}/include/schema
                COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "*.h" PATTERN "schema_generated.h" EXCLUDE)
        install(DIRECTORY ${flatbuffers_INC}/ DESTINATION ${CONVERTER_ROOT_DIR}/include/third_party
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(DIRECTORY ${TOP_DIR}/third_party/proto/ DESTINATION ${CONVERTER_ROOT_DIR}/third_party/proto
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(DIRECTORY ${glog_LIBPATH}/../include/glog/ DESTINATION ${CONVERTER_ROOT_DIR}/include/third_party/glog
                COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "*.h")
        install(DIRECTORY ${securec_INC}
                DESTINATION ${CONVERTER_ROOT_DIR}/include/third_party/securec
                COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "*.h")
        install(TARGETS converter_lite RUNTIME DESTINATION ${CONVERTER_ROOT_DIR}/converter
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${BUILD_DIR}/tools/converter/libmindspore_converter.so
                DESTINATION ${CONVERTER_ROOT_DIR}/lib COMPONENT ${RUNTIME_COMPONENT_NAME})
        install(FILES ${BUILD_DIR}/tools/converter/registry/libmslite_converter_plugin.so
                DESTINATION ${CONVERTER_ROOT_DIR}/lib COMPONENT ${RUNTIME_COMPONENT_NAME})
        # converter_lite and mindspore_core.so both depend on shared glog, so the .so is always shipped.
        install(FILES ${glog_LIBPATH}/${glog_name} DESTINATION ${CONVERTER_ROOT_DIR}/lib
                RENAME libmindspore_glog.so.0 COMPONENT ${RUNTIME_COMPONENT_NAME})
        if(MSLITE_TARGET_SITEAI)
            install(FILES ${glog_static_LIBPATH}/libmindspore_glog.a DESTINATION ${CONVERTER_ROOT_DIR}/lib
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
        endif()
        install(TARGETS mindspore_core mindspore_ops DESTINATION ${CONVERTER_ROOT_DIR}/lib
                COMPONENT ${RUNTIME_COMPONENT_NAME})
        if(MSLITE_ENABLE_OPENCV)
            install(FILES ${opencv_LIBPATH}/libopencv_core.so.4.11.0
                    DESTINATION ${CONVERTER_ROOT_DIR}/lib RENAME libopencv_core.so.411
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
            install(FILES ${opencv_LIBPATH}/libopencv_imgcodecs.so.4.11.0
                    DESTINATION ${CONVERTER_ROOT_DIR}/lib RENAME libopencv_imgcodecs.so.411
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
            install(FILES ${opencv_LIBPATH}/libopencv_imgproc.so.4.11.0
                    DESTINATION ${CONVERTER_ROOT_DIR}/lib RENAME libopencv_imgproc.so.411
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
        endif()

        if(MSLITE_ENABLE_ACL)
            set(LITE_ACL_DIR ${BUILD_DIR}/tools/converter/adapter/acl)
            if(MSLITE_ENABLE_RUNTIME_CONVERT)
                install(FILES ${glog_LIBPATH}/${glog_name} DESTINATION ${RUNTIME_LIB_DIR}
                        RENAME libmindspore_glog.so.0 COMPONENT ${RUNTIME_COMPONENT_NAME})
                install(TARGETS mindspore_core mindspore_ops DESTINATION ${RUNTIME_LIB_DIR}
                        COMPONENT ${RUNTIME_COMPONENT_NAME})
            endif()
            install(FILES ${LITE_ACL_DIR}/libascend_pass_plugin.so DESTINATION ${CONVERTER_ROOT_DIR}/lib
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
            install(FILES ${LITE_ACL_DIR}/_mindspore_transform_graph_ir/libmindspore_graph_ir_lite.so DESTINATION
                    ${CONVERTER_ROOT_DIR}/lib COMPONENT ${RUNTIME_COMPONENT_NAME})
            install(FILES ${LITE_ACL_DIR}/_mindspore_transform_graph_ir/libmindspore_graph_ir_lite.so DESTINATION
                    ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
        endif()

        if(MSLITE_ENABLE_DPICO_ATC_ADAPTER)
            install(FILES ${BUILD_DIR}/tools/converter/adapter/dpico/libdpico_atc_adapter.so
                    DESTINATION ${CONVERTER_ROOT_DIR}/providers/SD3403 COMPONENT ${RUNTIME_COMPONENT_NAME})
            if(MSLITE_ENABLE_TOOLS)
                install(TARGETS ${BENCHMARK_NAME} RUNTIME DESTINATION ${BENCHMARK_ROOT_DIR}
                        COMPONENT ${RUNTIME_COMPONENT_NAME})
            endif()
        endif()

        if(MSLITE_ENABLE_RUNTIME_GLOG)
            install(DIRECTORY ${glog_LIBPATH}/../include/glog/ DESTINATION ${RUNTIME_INC_DIR}/third_party/glog
                    COMPONENT ${RUNTIME_COMPONENT_NAME} FILES_MATCHING PATTERN "*.h")
            # The .so is required at runtime by lite's DT_NEEDED; always shipped, not gated by profile.
            install(FILES ${glog_LIBPATH}/${glog_name}
                    DESTINATION ${GLOG_DIR} RENAME libmindspore_glog.so.0 COMPONENT ${RUNTIME_COMPONENT_NAME})
            if(MSLITE_TARGET_SITEAI)
                # SAIE fallback .a: for direct glog use only; lite.a pulls in the .so through transitive deps.
                install(FILES ${glog_static_LIBPATH}/libmindspore_glog.a DESTINATION ${GLOG_DIR}
                        COMPONENT ${RUNTIME_COMPONENT_NAME})
            endif()
        endif()
        if(MSLITE_ENABLE_RUNTIME_CONVERT)
            install(FILES ${BUILD_DIR}/tools/converter/registry/libmslite_converter_plugin.so
                    DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})

            if(MSLITE_ENABLE_OPENCV)
                install(FILES ${opencv_LIBPATH}/libopencv_core.so.4.11.0
                        DESTINATION ${RUNTIME_LIB_DIR} RENAME libopencv_core.so.411
                        COMPONENT ${RUNTIME_COMPONENT_NAME})
                install(FILES ${opencv_LIBPATH}/libopencv_imgcodecs.so.4.11.0
                        DESTINATION ${RUNTIME_LIB_DIR} RENAME libopencv_imgcodecs.so.411
                        COMPONENT ${RUNTIME_COMPONENT_NAME})
                install(FILES ${opencv_LIBPATH}/libopencv_imgproc.so.4.11.0
                        DESTINATION ${RUNTIME_LIB_DIR} RENAME libopencv_imgproc.so.411
                        COMPONENT ${RUNTIME_COMPONENT_NAME})
            endif()
        endif()
        if(NOT (MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE))
            __install_micro_wrapper()
        endif()
    endif()
    if(MSLITE_ENABLE_TOOLS)
        if(MSLITE_ENABLE_GRAPH_KERNEL AND CMAKE_SYSTEM_NAME MATCHES "Linux")
            if(EXISTS ${BUILD_DIR}/akg)
                set(AKG_PATH ${BUILD_DIR}/akg)
                file(REMOVE_RECURSE ${AKG_PATH}/build/akg/lib)
                install(DIRECTORY  ${AKG_PATH}/build/akg
                        DESTINATION ${BUILD_DIR}/package/mindspore_lite
                        COMPONENT ${RUNTIME_COMPONENT_NAME})
                install(FILES ${AKG_PATH}/${AKG_PKG_PATH}
                        DESTINATION ${RUNTIME_PKG_NAME}/tools/akg
                        COMPONENT ${RUNTIME_COMPONENT_NAME})
                install(FILES ${AKG_PATH}/${AKG_PKG_PATH}.sha256
                        DESTINATION ${RUNTIME_PKG_NAME}/tools/akg
                        COMPONENT ${RUNTIME_COMPONENT_NAME})
                install(FILES ${AKG_PATH}/build/libakg.so
                        DESTINATION ${BUILD_DIR}/package/mindspore_lite/lib
                        COMPONENT ${RUNTIME_COMPONENT_NAME})
            endif()
        endif()
        if(NOT MSLITE_COMPILE_TWICE)
            install(TARGETS ${BENCHMARK_NAME} RUNTIME DESTINATION ${BENCHMARK_ROOT_DIR}
                    COMPONENT ${RUNTIME_COMPONENT_NAME})
        endif()
        if(SUPPORT_TRAIN AND (NOT MSLITE_TARGET_SITEAI))
            install(TARGETS ${BENCHMARK_TRAIN_NAME} RUNTIME DESTINATION ${BENCHMARK_TRAIN_ROOT_DIR} COMPONENT
                    ${RUNTIME_COMPONENT_NAME})
        endif()
        if(MSLITE_ENABLE_CROPPER AND NOT (MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE))
            install(TARGETS cropper RUNTIME DESTINATION ${CROPPER_ROOT_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
            install(FILES ${BUILD_DIR}/tools/cropper/cropper_mapping_cpu.cfg
                    DESTINATION ${CROPPER_ROOT_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
            install(FILES ${BUILD_DIR}/tools/cropper/cropper_mapping_gpu.cfg
                    DESTINATION ${CROPPER_ROOT_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
            install(FILES ${BUILD_DIR}/tools/cropper/cropper_mapping_npu.cfg
                    DESTINATION ${CROPPER_ROOT_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
            if(SUPPORT_TRAIN)
                install(FILES ${BUILD_DIR}/tools/cropper/cropper_mapping_cpu_train.cfg
                        DESTINATION ${CROPPER_ROOT_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
            endif()
        endif()
    endif()
endif()

if(MSLITE_ENABLE_KERNEL_EXECUTOR)
    file(GLOB GEN_OPS_NAME_H ${TOP_DIR}/mindspore/mindspore/ops/op_def/auto_generate/gen_ops_name_*.h)
    install(FILES
            ${TOP_DIR}/mindspore/mindspore/ops/include/primitive/auto_generate/gen_lite_ops.h
            ${GEN_OPS_NAME_H}
            ${TOP_DIR}/mindspore/mindspore/core/include/ops/base_operator.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/custom.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/conv2d.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/conv2d_transpose.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/max_pool.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/pad.h
            ${TOP_DIR}/mindspore/mindspore/ops/infer/topk.h
            DESTINATION ${RUNTIME_INC_DIR}/ops
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(FILES
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/format.h
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/type_id.h
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/types.h
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/macros.h
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/shared_ptr.h
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/type_traits.h
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/base/base.h
            DESTINATION ${RUNTIME_INC_DIR}/mindapi/base
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(FILES
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/ir/common.h
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/ir/primitive.h
            ${TOP_DIR}/mindspore/mindspore/core/include/mindapi/ir/value.h
            DESTINATION ${RUNTIME_INC_DIR}/mindapi/ir
            COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(FILES ${TOP_DIR}/mindspore-lite/src/litert/cxx_api/kernel_executor/kernel_executor.h DESTINATION
            ${RUNTIME_INC_DIR}/api COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(TARGETS kernel_executor DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(TARGETS mindspore_core mindspore_ops DESTINATION ${RUNTIME_LIB_DIR} COMPONENT ${RUNTIME_COMPONENT_NAME})
    install(FILES ${glog_LIBPATH}/${glog_name} DESTINATION ${RUNTIME_LIB_DIR}
            RENAME libmindspore_glog.so.0 COMPONENT ${RUNTIME_COMPONENT_NAME})
endif()

if(CMAKE_SYSTEM_NAME MATCHES "Windows")
    set(CPACK_GENERATOR ZIP)
else()
    set(CPACK_GENERATOR TGZ)
endif()

set(CPACK_ARCHIVE_COMPONENT_INSTALL ON)
set(CPACK_COMPONENTS_ALL ${RUNTIME_COMPONENT_NAME})
set(CPACK_PACKAGE_FILE_NAME ${PKG_NAME_PREFIX})

if(WIN32)
    set(CPACK_PACKAGE_DIRECTORY ${TOP_DIR}/output)
else()
    set(CPACK_PACKAGE_DIRECTORY ${TOP_DIR}/output/tmp)
endif()
set(CPACK_PACKAGE_CHECKSUM SHA256)
include(CPack)
