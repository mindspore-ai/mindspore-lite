/**
 * Copyright 2026 Huawei Technologies Co., Ltd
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

// Regression tests for manifest binding / sharing direction validation
// (refactor audit F1 / F3): a binding or sharing whose declared direction
// contradicts the declared stage order must be rejected at Load, not only at
// Compile.

#include <gtest/gtest.h>

#include <string>

#include "manifest/graph_manifest.h"

namespace {

constexpr const char *kManifestTemplate = R"({
  "format_version": "1.0",
  "model": { "name": "t", "task": "embedding" },
  "graphs": [
    {
      "id": "a", "kind": "vision", "backend": "nnrt", "file": "a.omc",
      "inputs": [
        { "name": "pixel_values", "role": "pixels", "dtype": "fp16",
          "image": { "height": 32, "width": 32, "patch_size": 16,
                     "temporal_patch_size": 2, "spatial_merge_size": 2, "in_channels": 3 } }
      ],
      "outputs": [
        { "name": "out", "role": "feature" }
      ]
    },
    {
      "id": "b", "kind": "vision", "backend": "nnrt", "file": "b.omc",
      "inputs": [
        { "name": "in", "role": "passthrough", "dtype": "fp16", "shape": [1] }
      ],
      "outputs": [
        { "name": "emb", "role": "embedding" }
      ]
    }
  ],
  "pipelines": [
    {
      "id": "embedding",
      "request": {},
      "stages": [
        { "id": "a_stage", "graph": "a", "iterate": "once" },
        { "id": "b_stage", "graph": "b", "iterate": "once" }
      ],
      "bindings": [
        {
          "id": "edge",
          "mode": "whole",
          "from": { "stage": "@FROM_STAGE@", "output": "@FROM_OUTPUT@" },
          "to": { "stage": "@TO_STAGE@", "input": "@TO_INPUT@" }
        }
      ]
    }
  ]
})";

std::string ReplaceAll(std::string text, const std::string &token, const std::string &value) {
  size_t pos = 0;
  while ((pos = text.find(token, pos)) != std::string::npos) {
    text.replace(pos, token.size(), value);
    pos += value.size();
  }
  return text;
}

// Stages run "a_stage" then "b_stage"; the binding direction is chosen by
// the caller. Forward direction names graph a's output and graph b's input.
std::string BuildBindingManifest(const std::string &from_stage, const std::string &from_output,
                                 const std::string &to_stage, const std::string &to_input) {
  return ReplaceAll(
    ReplaceAll(ReplaceAll(ReplaceAll(kManifestTemplate, "@FROM_STAGE@", from_stage), "@FROM_OUTPUT@", from_output),
               "@TO_STAGE@", to_stage),
    "@TO_INPUT@", to_input);
}

// Same two-graph manifest, but the data flow is declared as a sharing.
std::string BuildSharingManifest() {
  std::string content = ReplaceAll(kManifestTemplate, R"("bindings": [
        {
          "id": "edge",
          "mode": "whole",
          "from": { "stage": "@FROM_STAGE@", "output": "@FROM_OUTPUT@" },
          "to": { "stage": "@TO_STAGE@", "input": "@TO_INPUT@" }
        }
      ])",
                                   R"("bindings": [],
      "sharing": [
        {
          "id": "alias",
          "from": { "stage": "b_stage", "inputs": ["in"] },
          "to": { "stage": "a_stage", "inputs": ["pixel_values"] }
        }
      ])");
  return content;
}

TEST(ManifestValidateTest, ForwardBindingLoads) {
  mslite_llm::GraphManifest manifest;
  std::string error;
  const std::string content = BuildBindingManifest("a_stage", "out", "b_stage", "in");
  ASSERT_EQ(mslite_llm::ParseGraphManifest(content, &manifest, &error), kMSLLM_SUCCESS) << error;
}

TEST(ManifestValidateTest, ReversedBindingRejected) {
  // Audit F1 regression: names are valid for the physical stage order, so the
  // old "match any endpoint by physical order" locator passed this manifest.
  mslite_llm::GraphManifest manifest;
  std::string error;
  const std::string content = BuildBindingManifest("b_stage", "out", "a_stage", "in");
  EXPECT_EQ(mslite_llm::ParseGraphManifest(content, &manifest, &error), kMSLLM_ERROR_INVALID_ARGS) << error;
}

TEST(ManifestValidateTest, ReversedBindingWithForeignNamesRejected) {
  // Control: the reversed declaration also names endpoints from the wrong
  // graphs; it must be rejected regardless of the locator strategy.
  mslite_llm::GraphManifest manifest;
  std::string error;
  const std::string content = BuildBindingManifest("b_stage", "out", "a_stage", "pixel_values");
  EXPECT_EQ(mslite_llm::ParseGraphManifest(content, &manifest, &error), kMSLLM_ERROR_INVALID_ARGS) << error;
}

TEST(ManifestValidateTest, ReversedSharingRejected) {
  mslite_llm::GraphManifest manifest;
  std::string error;
  EXPECT_EQ(mslite_llm::ParseGraphManifest(BuildSharingManifest(), &manifest, &error), kMSLLM_ERROR_INVALID_ARGS)
    << error;
}

// --- Per-tensor validation (TensorRole registry refactor) -------------------
// A single vision graph whose inputs/outputs sections the caller substitutes,
// so each case exercises one ParseTensor rule in isolation.

constexpr const char *kSingleGraphTemplate = R"({
  "format_version": "1.0",
  "model": { "name": "t", "task": "embedding" },
  "graphs": [
    {
      "id": "g", "kind": "vision", "backend": "nnrt", "file": "g.omc",
      "inputs": [ @INPUTS@ ],
      "outputs": [ @OUTPUTS@ ]
    }
  ],
  "pipelines": [
    {
      "id": "embedding",
      "request": {},
      "stages": [ { "id": "s", "graph": "g", "iterate": "once" } ]
    }
  ]
})";

constexpr const char *kPixelsImage = R"({ "height": 32, "width": 32, "patch_size": 16,
                                         "temporal_patch_size": 2, "spatial_merge_size": 2, "in_channels": 3 })";

std::string BuildTensorManifest(const std::string &inputs, const std::string &outputs) {
  return ReplaceAll(ReplaceAll(kSingleGraphTemplate, "@INPUTS@", inputs), "@OUTPUTS@", outputs);
}

TEST(ManifestValidateTest, SingleGraphPixelsLoads) {
  // Baseline: a pixels input and a feature output parse cleanly.
  mslite_llm::GraphManifest manifest;
  std::string error;
  const std::string content = BuildTensorManifest(
    R"({ "name": "pixel_values", "role": "pixels", "dtype": "fp16", "image": )" + std::string(kPixelsImage) + " }",
    R"({ "name": "out", "role": "feature" })");
  ASSERT_EQ(mslite_llm::ParseGraphManifest(content, &manifest, &error), kMSLLM_SUCCESS) << error;
}

TEST(ManifestValidateTest, UnknownInputRoleRejected) {
  mslite_llm::GraphManifest manifest;
  std::string error;
  const std::string content = BuildTensorManifest(R"({ "name": "x", "role": "bogus", "dtype": "fp16", "shape": [1] })",
                                                  R"({ "name": "out", "role": "feature" })");
  EXPECT_EQ(mslite_llm::ParseGraphManifest(content, &manifest, &error), kMSLLM_ERROR_NOT_SUPPORTED) << error;
}

TEST(ManifestValidateTest, UnknownOutputRoleRejected) {
  mslite_llm::GraphManifest manifest;
  std::string error;
  const std::string content = BuildTensorManifest(
    R"({ "name": "pixel_values", "role": "pixels", "dtype": "fp16", "image": )" + std::string(kPixelsImage) + " }",
    R"({ "name": "out", "role": "bogus" })");
  EXPECT_EQ(mslite_llm::ParseGraphManifest(content, &manifest, &error), kMSLLM_ERROR_NOT_SUPPORTED) << error;
}

TEST(ManifestValidateTest, DeprecatedKvCacheOutRejected) {
  mslite_llm::GraphManifest manifest;
  std::string error;
  const std::string content = BuildTensorManifest(
    R"({ "name": "pixel_values", "role": "pixels", "dtype": "fp16", "image": )" + std::string(kPixelsImage) + " }",
    R"({ "name": "out", "role": "kv_cache_out" })");
  EXPECT_EQ(mslite_llm::ParseGraphManifest(content, &manifest, &error), kMSLLM_ERROR_INVALID_ARGS) << error;
}

TEST(ManifestValidateTest, ImageOnNonPixelsInputRejected) {
  mslite_llm::GraphManifest manifest;
  std::string error;
  const std::string content = BuildTensorManifest(
    R"({ "name": "x", "role": "seq_len", "dtype": "int32", "image": )" + std::string(kPixelsImage) + " }",
    R"({ "name": "out", "role": "feature" })");
  EXPECT_EQ(mslite_llm::ParseGraphManifest(content, &manifest, &error), kMSLLM_ERROR_INVALID_ARGS) << error;
}

TEST(ManifestValidateTest, PixelsWithBothShapeAndImageRejected) {
  mslite_llm::GraphManifest manifest;
  std::string error;
  const std::string content = BuildTensorManifest(
    R"({ "name": "pixel_values", "role": "pixels", "dtype": "fp16", "shape": [1],
         "image":)" +
      std::string(kPixelsImage) + " }",
    R"({ "name": "out", "role": "feature" })");
  EXPECT_EQ(mslite_llm::ParseGraphManifest(content, &manifest, &error), kMSLLM_ERROR_INVALID_ARGS) << error;
}

TEST(ManifestValidateTest, TableRoleMissingTableRejected) {
  mslite_llm::GraphManifest manifest;
  std::string error;
  const std::string content =
    BuildTensorManifest(R"({ "name": "mask", "role": "attention_mask", "dtype": "fp16", "shape": [1] })",
                        R"({ "name": "out", "role": "feature" })");
  EXPECT_EQ(mslite_llm::ParseGraphManifest(content, &manifest, &error), kMSLLM_ERROR_INVALID_ARGS) << error;
}

TEST(ManifestValidateTest, NonTableRoleWithTableRejected) {
  mslite_llm::GraphManifest manifest;
  std::string error;
  const std::string content = BuildTensorManifest(
    R"({ "name": "len", "role": "seq_len", "dtype": "int32", "shape": [1], "table": "assets/t.bin" })",
    R"({ "name": "out", "role": "feature" })");
  EXPECT_EQ(mslite_llm::ParseGraphManifest(content, &manifest, &error), kMSLLM_ERROR_INVALID_ARGS) << error;
}

TEST(ManifestValidateTest, KvCacheMissingInplaceRejected) {
  mslite_llm::GraphManifest manifest;
  std::string error;
  const std::string content = BuildTensorManifest(
    R"({ "name": "k", "role": "kv_cache", "dtype": "fp16", "shape": [1] })", R"({ "name": "out", "role": "feature" })");
  EXPECT_EQ(mslite_llm::ParseGraphManifest(content, &manifest, &error), kMSLLM_ERROR_INVALID_ARGS) << error;
}

TEST(ManifestValidateTest, LoraWithInplaceRejected) {
  mslite_llm::GraphManifest manifest;
  std::string error;
  const std::string content =
    BuildTensorManifest(R"({ "name": "l", "role": "lora", "dtype": "fp16", "shape": [1], "inplace": true })",
                        R"({ "name": "out", "role": "feature" })");
  EXPECT_EQ(mslite_llm::ParseGraphManifest(content, &manifest, &error), kMSLLM_ERROR_INVALID_ARGS) << error;
}

TEST(ManifestValidateTest, OutputWithTableRejected) {
  mslite_llm::GraphManifest manifest;
  std::string error;
  const std::string content = BuildTensorManifest(
    R"({ "name": "pixel_values", "role": "pixels", "dtype": "fp16", "image": )" + std::string(kPixelsImage) + " }",
    R"({ "name": "out", "role": "feature", "table": "assets/t.bin" })");
  EXPECT_EQ(mslite_llm::ParseGraphManifest(content, &manifest, &error), kMSLLM_ERROR_INVALID_ARGS) << error;
}

TEST(ManifestValidateTest, SkipLmheadRoleLoads) {
  // The quantized LM-head skip switch is a request-fed INT32[1] scalar; the
  // pipeline writes 0 on the tail chunk and 1 on earlier prefill chunks.
  mslite_llm::GraphManifest manifest;
  std::string error;
  const std::string content =
    BuildTensorManifest(R"({ "name": "skip_lmhead", "role": "skip_lmhead", "dtype": "int32", "shape": [1] })",
                        R"({ "name": "out", "role": "feature" })");
  ASSERT_EQ(mslite_llm::ParseGraphManifest(content, &manifest, &error), kMSLLM_SUCCESS) << error;
}

}  // namespace
