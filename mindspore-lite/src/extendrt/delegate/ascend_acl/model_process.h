/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef delegate_MINDSPORE_LITE_SRC_EXTENDRT_KERNEL_ASCEND_MODEL_MODEL_PROCESS_H_
#define delegate_MINDSPORE_LITE_SRC_EXTENDRT_KERNEL_ASCEND_MODEL_MODEL_PROCESS_H_

#include <vector>
#include <string>
#include <map>
#include <set>
#include <utility>
#include <functional>
#include <memory>
#include "acl/acl.h"
#include "acl/acl_mdl.h"
#include "acl/acl_rt.h"
#include "include/api/types.h"
#include "include/errorcode.h"
#include "include/api/status.h"
#include "extendrt/delegate/ascend_acl/acl_model_options.h"
#include "extendrt/delegate/ascend_acl/dyn_shape_process.h"
#include "extendrt/delegate/ascend_acl/acl_shared_memory_manager.h"
#include "mindspore/core/include/mindapi/base/type_id.h"
#include "src/extendrt/delegate/ascend_acl/acl_allocator.h"

namespace mindspore {
struct AclTensorInfo {
  void *cur_device_data;
  void *device_data;
  size_t buffer_size;
  size_t malloc_buffer_size;
  aclDataType data_type;
  std::vector<int64_t> dims;
  std::string name;
  aclTensorDesc *dynamic_acl_tensor_desc = nullptr;
  aclDataBuffer *dynamic_acl_data_buffer = nullptr;
};

class ModelProcess {
 public:
  explicit ModelProcess(const std::shared_ptr<AclModelOptions> &options)
      : options_(options), device_id_(options->device_id) {
    allocator_ = CreateAclAllocator();
  }
  ~ModelProcess();

  Status Load(const void *om_data, size_t om_data_size);
  Status UnLoad();
  Status PredictFromHost(const std::vector<MSTensor> &inputs, const std::vector<MSTensor> *outputs);
  bool UpdateWeights(const std::vector<MSTensor> &inputs);

  // override this method to avoid request/reply data copy
  void SetIsDevice(bool is_device) { is_run_on_device_ = is_device; }

  std::set<uint64_t> GetDynamicBatch();
  std::set<std::pair<uint64_t, uint64_t>> GetDynamicImage();
  std::pair<aclmdlIODims *, size_t> GetDynamicDims();
  std::vector<Format> GetInputFormat();
  const std::vector<ShapeVector> GetOutputShape();
  const std::vector<ShapeVector> GetInputShape();
  const std::vector<TypeId> GetInputDataType();
  const std::vector<TypeId> GetOutputDataType();

  Status Resize(const std::vector<ShapeVector> &new_shapes);
  uint64_t GetSharableHandle() { return sharable_handle_; }

 private:
  Status LoadModelForUpdateWeight(const void *om_data, size_t om_data_size);
  Status PreInitModelResource();

  Status InitInputsBuffer();
  Status InitOutputsBuffer();
  void DestroyInputsBuffer();
  void DestroyOutputsBuffer();
  Status CreateDataBuffer(void **data_mem_buffer, size_t buffer_size, aclmdlDataset *dataset,
                          bool use_existing_mem = false);

  Status CheckAndInitInput(const std::vector<MSTensor> &inputs);
  Status CheckAndInitOutput(const std::vector<MSTensor> *outputs);
  Status CheckInputTensors(const std::vector<MSTensor> &inputs);
  Status CheckAndSetDynFlag();
  Status GetOutputs(const std::vector<MSTensor> *outputs);

  Status ResetInputSize(const std::vector<ShapeVector> &new_shapes);
  Status ResetOutputSize();
  bool IsDynamicShape();
  bool IsDynamicBatchSize();
  bool IsDynamicImageSize();
  bool IsDynamicDims();
  Status ResetDynamicOutputTensor(const std::vector<MSTensor> *outputs);
  Status ResizeDynamicInputShape(const std::vector<ShapeVector> &new_shapes);
  Status ResizeDynamicInputShapeRange(const std::vector<ShapeVector> &new_shapes);
  Status ResizeDynamicBatchAndImageSize(const std::vector<ShapeVector> &new_shapes);
  void FreeResourceInput(std::vector<AclTensorInfo> acl_tensor_info);
  void FreeResourceOutput(std::vector<AclTensorInfo> *acl_tensor_info, const std::vector<MSTensor> *outputs);
  aclError AclrtMemcpy(void *dst, size_t destMax, const void *src, size_t count, aclrtMemcpyKind kind);
  Status PrepareMutiModelShare(const void *om_data, size_t om_data_size);
  bool InitUpdateWeightBuffer(const std::vector<MSTensor> &kernel_inputs);
  bool CreateWeightsInput(const std::vector<MSTensor> &inputs);
  void DestoryUpdateWeightBuffer();
  Status ShareWeightspaceProcess(const size_t &work_size);
  Status ShareWorkspaceProcess(const size_t &work_size, const size_t &weight_size);
  Status ShareWorkspaceAndWeightspaceProcess(const size_t &work_size);
  Status CreateModelOutputs();
  bool MainProcess(const void *om_data, size_t om_data_size);
  bool SubProcess(const void *om_data, size_t om_data_size);
  bool QueryModelSizeFromMem(const void *om_data, size_t om_data_size, size_t *work_size, size_t *weight_size);
  bool AllocWorkMemory(size_t work_size);
  bool LoadModelFromMemWithMem(const void *om_data, size_t om_data_size, size_t work_size, size_t weight_size);
  Status ShareMemProcess(const void *om_data, size_t om_data_size);
  MSTensor GetOutputWithZeroCopy(const std::vector<MSTensor> *outputs, size_t index);
  MSTensor CreateOutputTensor(size_t index);
  Status ExecuteModel(uint32_t model_id, aclmdlDataset *inputs, aclmdlDataset *outputs);

  // Helper methods for refactoring
  Status InitDynamicShapeConfig();
  Status InitModelStream();
  Status InitSingleInput(size_t index);
  Status AllocDataBufferMem(void **data_mem_buffer, size_t buffer_size);
  bool AllocAndMapPhysicalMemory(size_t alloc_size);
  Status LoadModelByMode(const void *om_data, size_t om_data_size);
  Status LoadModelWithPriority(const void *om_data, size_t om_data_size);
  void ReleaseModelResources();
  void CleanupFailedLoad();
  Status DestroyModelRuntimeResources();
  Status SetDynamicBatchConfig(size_t index);
  Status SetDynamicImageConfig(size_t index);
  Status SetDynamicDimsConfig(size_t index);
  void *GetInputBuffer(size_t i, const MSTensor &input);
  Status ExecuteWithTiming();
  Status ProcessPredictOutputs(const std::vector<MSTensor> *outputs);
  void *GetWeightInputBuffer(size_t i, MSTensor &kernel_input);

  std::shared_ptr<AclModelOptions> options_;
  uint32_t model_id_ = UINT32_MAX;
  // if run one device(AICPU), there is no need to alloc device memory and copy inputs to(/outputs from) device
  bool is_run_on_device_ = false;
  aclmdlDesc *model_desc_ = nullptr;
  aclmdlDataset *inputs_ = nullptr;
  aclmdlDataset *outputs_ = nullptr;
  aclmdlDataset *weight_inputs_ = nullptr;
  aclmdlDataset *weight_outputs_ = nullptr;
  aclmdlDesc *model_weight_desc_ = nullptr;
  aclrtStream stream_ = nullptr;
  aclmdlExecConfigHandle *exec_config_handle_ = nullptr;

  bool loaded_ = false;
  bool inited_weights_ = false;

  size_t data_input_num_ = 0;
  std::vector<AclTensorInfo> input_infos_;
  std::vector<AclTensorInfo> output_infos_;
  std::vector<AclTensorInfo> weight_input_infos_;

  AclDynamicShapeOptions dynamic_shape_options_;
  DynShapeProcess dyn_shape_proc_;
  std::vector<ShapeVector> cur_input_shapes_;
  bool is_dynamic_output_ = false;
  bool is_dynamic_input_ = false;
  bool is_dynamic_resize_input_ = false;
  bool is_dynamic_shape_range_ = false;
  aclmdlIODims *dynamic_dims_ = nullptr;
  void *weight_ptr_ = nullptr;
  void *work_ptr_ = nullptr;
  std::vector<bool> user_defined_output_buf_;
  std::set<void *> dyn_out_sys_buf_addr_;
  bool is_sharing_workspace_ = false;
  int32_t device_id_ = 0;
  uint32_t infer_id_ = 0;
  uint32_t update_id_ = 0;
  std::vector<MSTensor> model_outputs_;
  aclrtDrvMemHandle shareable_phy_addr_ = nullptr;
  void *multiprocess_weight_ptr_ = nullptr;
  uint64_t sharable_handle_ = 0;
  AclAllocator *allocator_ = nullptr;
  bool is_weight_input_from_external_device_mem_ = false;
};
}  // namespace mindspore
#endif  // MINDSPORE_LITE_SRC_EXTENDRT_KERNEL_ASCEND_MODEL_MODEL_PROCESS_H_
