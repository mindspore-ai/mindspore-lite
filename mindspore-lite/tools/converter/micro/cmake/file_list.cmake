#### classify all .h .c .cc files to FILE_SET
set(CODER_SRC
        ${MICRO_DIR}/coder/coder.cc
        ${MICRO_DIR}/coder/context.cc
        ${MICRO_DIR}/coder/graph.cc
        ${MICRO_DIR}/coder/session.cc
        ${MICRO_DIR}/coder/shape_info_container.cc
        ${MICRO_DIR}/coder/dynamic_mem_manager.cc
        ${MICRO_DIR}/coder/utils/coder_utils.cc
        ${MICRO_DIR}/coder/utils/dir_utils.cc
        ${MICRO_DIR}/coder/utils/train_utils.cc
        ${MICRO_DIR}/coder/utils/type_cast.cc
        )

set(CODER_SRC ${CODER_SRC}
        ${MICRO_DIR}/coder/train/train_session.cc
        ${MICRO_DIR}/coder/train/train_generator.cc
        ${MICRO_DIR}/coder/train/fp32_train_node_coder_registry.cc
        ${MICRO_DIR}/coder/train/qas_train_node_coder_registry.cc
        ${MICRO_DIR}/coder/train/training_backend_registry.cc
        ${MICRO_DIR}/coder/train/opcoders/train_node_coder_utils.cc
        ${MICRO_DIR}/coder/train/opcoders/loss_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/matmul_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/conv2d_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/pooling_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/gather_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/conv3d_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/lstm_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/add_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/abs_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/sub_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/div_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/mul_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/broadcast_to_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/cast_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/instance_norm_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/activation_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/reshape_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/slice_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/strided_slice_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/pad_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/pow_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/concat_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/transpose_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/reduce_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/resize_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/topk_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/grad_accum_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/adam_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/optimizer_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/weight_repack_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/register_default_fp32_train_node_coders.cc
        ${MICRO_DIR}/coder/train/opcoders/register_default_qas_train_node_coders.cc
        ${MICRO_DIR}/coder/train/opcoders/qas_concat_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/qas_matmul_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/qas_quant_dtype_cast_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/qas_optimizer_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/qas_activation_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/qas_pooling_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/qas_pow_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/qas_shape_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/qas_slice_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/qas_reduce_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/qas_resize_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/qas_conv2d_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/qas_conv3d_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/qas_add_train_node_coder.cc
        ${MICRO_DIR}/coder/train/opcoders/qas_div_train_node_coder.cc
        ${MICRO_DIR}/coder/train/training_address_resolver.cc
        ${MICRO_DIR}/coder/train/grad_rule.cc
        ${MICRO_DIR}/coder/train/fp32_grad_rule_registry.cc
        ${MICRO_DIR}/coder/train/qas_grad_rule_registry.cc
        ${MICRO_DIR}/coder/train/grad_tensor_resolver.cc
        ${MICRO_DIR}/coder/train/trainable_weight_resolver.cc
        ${MICRO_DIR}/coder/train/node_weight_selection.cc
        ${MICRO_DIR}/coder/train/backward_reachability_analyzer.cc
        ${MICRO_DIR}/coder/train/grad_accum_builder.cc
        ${MICRO_DIR}/coder/train/training_graph_scheduler.cc
        ${MICRO_DIR}/coder/train/training_graph_memory_plan.cc
        ${MICRO_DIR}/coder/train/training_memory_analyzer.cc
        ${MICRO_DIR}/coder/train/training_memory_dumper.cc
        ${MICRO_DIR}/coder/train/training_graph.cc
        ${MICRO_DIR}/coder/train/training_graph_builder.cc
        ${MICRO_DIR}/coder/train/training_graph_dumper.cc
        )

set(CODER_ALLOCATOR_SRC
        ${MICRO_DIR}/coder/allocator/allocator.cc
        ${MICRO_DIR}/coder/allocator/memory_manager.cc
        )

file(GLOB CODER_GENERATOR_SRC
        ${MICRO_DIR}/coder/generator/*.cc
        ${MICRO_DIR}/coder/generator/inference/*.cc
        ${MICRO_DIR}/coder/generator/component/*.cc
        ${MICRO_DIR}/coder/generator/component/const_blocks/*.cc
        )

file(GLOB CODER_OPCODERS_SRC
        ${MICRO_DIR}/coder/opcoders/riscv/blocks/*.cc
        ${MICRO_DIR}/coder/wrapper/int8/*.c
        ${MICRO_DIR}/coder/opcoders/*.cc
        #### synthetic coder
        ${MICRO_DIR}/coder/opcoders/synthetic/*.cc
        #### serializer
        ${MICRO_DIR}/coder/opcoders/serializers/nnacl_serializer/*.cc
        #### base coder
        ${MICRO_DIR}/coder/opcoders/base/*.cc
        #### nnacl fp16 coder
        ${MICRO_DIR}/coder/opcoders/nnacl/fp16/*.cc
        #### nnacl fp32 coder
        ${MICRO_DIR}/coder/opcoders/nnacl/fp32/*.cc
        #### nnacl fp32_grad coder
        ${MICRO_DIR}/coder/opcoders/nnacl/fp32_grad/*.cc
        #### nnacl int8 coder
        ${MICRO_DIR}/coder/opcoders/nnacl/int8/*.cc
        #### nnacl dequant coder
        ${MICRO_DIR}/coder/opcoders/nnacl/dequant/*.cc
        #### custom
        ${MICRO_DIR}/coder/opcoders/custom/*.cc
        #### synthetic coder
        ${MICRO_DIR}/coder/opcoders/synthetic/*.cc
        )

set(REGISTRY_SRC
        ${MICRO_DIR}/coder/opcoders/kernel_registry.cc
        )

list(APPEND FILE_SET ${CODER_SRC} ${CODER_OPCODERS_SRC} ${CODER_GENERATOR_SRC}
        ${CODER_ALLOCATOR_SRC} ${LITE_SRC} ${REGISTRY_SRC})