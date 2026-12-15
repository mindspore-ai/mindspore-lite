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
"""Regression coverage for statically traced DFlash sequence ports."""

from copy import deepcopy
import json
import tempfile
import unittest
from pathlib import Path

import onnx
from onnx import TensorProto, helper

from models.qwen3_4b_dflash.merge_dflash_target_inject import compiler_shapes, merge, set_sequence_axes
from models.qwen3_4b_dflash.package_dflash_v2 import package, validate_capacity, validate_wiring
from models.qwen3_4b_dflash.dflash_manifest import make_manifest


class SequenceGearsTest(unittest.TestCase):
    """All target/inject sequence axes must follow the selected runtime gear."""

    def test_static_trace_becomes_correlated_gears(self):
        """A fixed-64 trace must also support padded block execution."""
        shapes = {
            "valid_seq_len": [1], "lmhead_idx": [64], "rope_cos": [1, 64, 128],
            "rope_sin": [1, 64, 128], "inputs_embeds": [1, 64, 2560],
            "attention_mask": [1, 1, 64, 1024], "past_key_0": [1, 8, 1024, 128],
            "draft_past_key_0": [1, 8, 1024, 128],
        }
        inputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT16, shape)
                  for name, shape in shapes.items()]
        outputs = [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 64, 151936]),
                   helper.make_tensor_value_info("inject_q_0", TensorProto.FLOAT16, [1, 8, 64, 128])]
        graph = helper.make_graph([], "ports", inputs, outputs)
        graph.value_info.append(helper.make_tensor_value_info("target_features", TensorProto.FLOAT16,
                                                             [1, 64, 12800]))
        set_sequence_axes(graph)
        contract = compiler_shapes(graph, [16, 64])
        self.assertEqual(contract["dynamic_dims"], "16,16,16,16,16;64,64,64,64,64")
        self.assertIn("inputs_embeds:1,-1,2560", contract["input_shape"])
        self.assertIn("attention_mask:1,1,-1,1024", contract["input_shape"])
        self.assertIn("draft_past_key_0:1,8,1024,128", contract["input_shape"])
        self.assertEqual(graph.output[0].type.tensor_type.shape.dim[1].dim_param, "seq")
        self.assertEqual(graph.output[1].type.tensor_type.shape.dim[2].dim_param, "seq")
        self.assertEqual(graph.value_info[0].type.tensor_type.shape.dim[1].dim_param, "seq")

    def test_merge_discards_traced_intermediate_shapes(self):
        """Intermediate S64 annotations must allow the S16 verification gear."""
        def port(name, shape, dtype=TensorProto.FLOAT16):
            return helper.make_tensor_value_info(name, dtype, shape)

        rope = [port("rope_cos", [1, 64, 128]), port("rope_sin", [1, 64, 128])]
        cache = [port("past_key_0", [1, 1, 128, 128]), port("past_val_0", [1, 1, 128, 128])]
        inputs = [port("valid_seq_len", [1], TensorProto.INT32),
                  port("lmhead_idx", [64], TensorProto.INT32), *rope,
                  port("inputs_embeds", [1, 64, 128]), port("attention_mask", [1, 1, 64, 128]),
                  port("embedding_weight", [128, 64], TensorProto.INT8),
                  port("embedding_scale", [1, 1, 128, 2], TensorProto.INT8), *cache]
        outputs = [port("logits", [1, 64, 128], TensorProto.FLOAT), port("target_features", [1, 64, 128])]
        nodes = [helper.make_node("Identity", ["inputs_embeds"], ["traced_hidden"]),
                 helper.make_node("Target", ["traced_hidden"], [p.name for p in outputs], domain="custom")]
        target = helper.make_graph(nodes, "target", inputs, outputs)
        target.value_info.append(port("traced_hidden", [1, 64, 128]))
        inject_inputs = [port("features", [1, 64, 128]), *rope,
                         port("cache_position", [1], TensorProto.INT32), *cache]
        inject = helper.make_graph([helper.make_node("Inject", ["features"], ["inject_q_0"], domain="custom")],
                                   "inject", inject_inputs, [port("inject_q_0", [1, 1, 64, 128])])
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            for name, graph in (("target", target), ("inject", inject)):
                model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18),
                                                               helper.make_opsetid("custom", 1)], ir_version=8)
                onnx.save(model, root / f"{name}.onnx")
            (root / "config.json").write_text(json.dumps({"version": 6, "quantization": "s16s4",
                "cache_layout": "NZ", "max_length": 128, "block_size": 16,
                "num_target_layers": 1, "num_layers": 1}), encoding="utf-8")
            result = merge(root / "target.onnx", root / "inject.onnx", root / "config.json", root / "merged", 64)
            metadata = json.loads((result.parent / "merge.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["sequence_gears"], [16, 64])
            merged = onnx.load(result)
            self.assertEqual([p.name for p in merged.graph.value_info], ["target_features"])
            self.assertEqual(merged.graph.value_info[0].type.tensor_type.shape.dim[1].dim_param, "seq")


class PaddedManifestTest(unittest.TestCase):
    """Check physical storage and logical generation limits independently."""

    def setUp(self):
        self.geometry = {"hidden": 2, "vocab": 8, "head": 2, "heads": 1, "target_layers": 1,
                         "draft_layers": 1, "features": 2, "context": 31, "capacity": 40,
                         "chunk": 8, "block": 4, "mask": 7, "quantized": False}
        self.manifest = make_manifest(**self.geometry)
        self.config = {"max_length": 40, "block_size": 4}
        self.contract = {"sequence_gears": [4, 8]}

    def test_unaligned_logical_limit_with_padded_capacity(self):
        validate_capacity(self.manifest, self.config, self.contract)
        self.assertEqual(self.manifest["graphs"][0]["options"]["logical_context_length"], 31)
        self.assertEqual(self.manifest["graphs"][0]["dims"]["cache_capacity"], 40)
        self.assertEqual(set(self.manifest["graphs"][0]["gears"]), {"prefill", "verify"})

    def test_generator_requires_padding_room(self):
        with self.assertRaisesRegex(ValueError, "padding"):
            make_manifest(**{**self.geometry, "capacity": 32})

    def test_package_rejects_old_physical_capacity(self):
        with self.assertRaises(ValueError):
            validate_capacity(self.manifest, {**self.config, "max_length": 32}, self.contract)

    def test_package_checks_each_cache_shape(self):
        changed = deepcopy(self.manifest)
        changed["graphs"][0]["inputs"][-1]["tensors"][0]["shape"][2] = 32
        with self.assertRaisesRegex(ValueError, "capacity mismatch"):
            validate_capacity(changed, self.config, self.contract)

    def test_package_requires_matching_logical_limits_and_gears(self):
        changed = deepcopy(self.manifest)
        changed["graphs"][1]["options"]["logical_context_length"] = 30
        with self.assertRaisesRegex(ValueError, "same logical"):
            validate_capacity(changed, self.config, self.contract)
        with self.assertRaisesRegex(ValueError, "sequence gears"):
            validate_capacity(self.manifest, self.config, {"sequence_gears": [1, 4, 8]})

    def test_package_wiring_uses_graph_and_stage_references(self):
        """Wiring must follow graph ids and stage ids instead of names or positions."""
        validate_wiring(self.manifest, self.config)
        renamed = deepcopy(self.manifest)
        stages = renamed["pipelines"][0]["stages"]
        for graph in renamed["graphs"]:
            old = graph["id"]
            graph["id"] = "model_" + old
            for stage in stages:
                if stage["graph"] == old:
                    stage["graph"] = graph["id"]
        for stage in stages:
            old = stage["id"]
            stage["id"] = "stage_" + old
            for link in renamed["pipelines"][0]["sharing"]:
                for side in ("from", "to"):
                    if link[side]["stage"] == old:
                        link[side]["stage"] = stage["id"]
        validate_wiring(renamed, self.config)

    def test_package_rejects_missing_or_conditional_stages(self):
        """Only the exact three unconditional stages in order are accepted."""
        for change in ("missing", "conditional", "order", "extra"):
            changed = deepcopy(self.manifest)
            stages = changed["pipelines"][0]["stages"]
            if change == "missing":
                stages.pop()
            elif change == "conditional":
                stages[1]["when"] = "has_images"
            elif change == "order":
                stages[1], stages[2] = stages[2], stages[1]
            else:
                stages.insert(2, {**stages[2], "id": "intervening"})
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "stages"):
                validate_wiring(changed, self.config)

    def test_package_rejects_missing_or_duplicate_kv_sharing(self):
        """Every predict cache input must import exactly one target cache."""
        for change in ("missing", "duplicate", "unknown_source"):
            changed = deepcopy(self.manifest)
            links = changed["pipelines"][0]["sharing"]
            if change == "missing":
                links[0]["from"]["inputs"].pop(0)
                links[0]["to"]["inputs"].pop(0)
            elif change == "duplicate":
                links.append(deepcopy(links[0]))
            else:
                links[0]["from"]["inputs"][0] = "missing_cache"
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "KV"):
                validate_wiring(changed, self.config)

    def test_package_checks_all_repeated_cache_inputs(self):
        changed = make_manifest(**{**self.geometry, "draft_layers": 3})
        validate_wiring(changed, self.config)
        link = changed["pipelines"][0]["sharing"][0]
        index = link["to"]["inputs"].index("past_val_2")
        link["to"]["inputs"].pop(index)
        link["from"]["inputs"].pop(index)
        with self.assertRaisesRegex(ValueError, "KV"):
            validate_wiring(changed, self.config)

    def test_package_rejects_wrong_selected_gear(self):
        changed = deepcopy(self.manifest)
        changed["pipelines"][0]["stages"][2]["gear"] = "prefill"
        with self.assertRaisesRegex(ValueError, "block size"):
            validate_wiring(changed, self.config)

    def test_graph_kinds_select_processing_without_algorithm_fields(self):
        """Graph kinds select DFlash processing without legacy KV metadata."""
        self.assertNotIn("decoding", self.manifest["generation"])
        self.assertNotIn("speculative_algorithm", self.manifest["generation"])
        self.assertEqual([graph["kind"] for graph in self.manifest["graphs"]],
                         ["dflash_target", "dflash_predict"])
        for graph in self.manifest["graphs"]:
            self.assertNotIn("bidirectional", graph["options"])
            for entry in graph["inputs"]:
                for port in entry.get("tensors", [entry]):
                    self.assertNotIn("kind", port)
        validate_wiring(self.manifest, self.config)

    def test_package_requires_generation_object(self):
        for value in (None, [], "speculative"):
            changed = deepcopy(self.manifest)
            changed["generation"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "generation must be an object"):
                validate_wiring(changed, self.config)

    def test_packaging_checks_wiring_before_reading_or_writing_resources(self):
        """Invalid wiring fails before any resource or output access."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            config = {**self.config, "version": 6, "quantization": "s16s4", "cache_layout": "NZ"}
            (root / "dflash.json").write_text(json.dumps(config), encoding="utf-8")
            (root / "target_inject").mkdir()
            contract = {**self.contract, "kind": "dflash_target_inject", "config": config}
            (root / "target_inject/merge.json").write_text(json.dumps(contract), encoding="utf-8")
            changed = make_manifest(**{**self.geometry, "hidden": 128, "vocab": 128,
                                       "quantized": True, "activation_scale": 128.0})
            changed["pipelines"][0]["stages"].pop()
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(changed), encoding="utf-8")
            output = root / "model.msl"
            with self.assertRaisesRegex(ValueError, "stages"):
                package(root, root, root, output, manifest)
            self.assertFalse(output.exists())
            self.assertFalse((root / "model.msl.staging").exists())


if __name__ == "__main__":
    unittest.main()
