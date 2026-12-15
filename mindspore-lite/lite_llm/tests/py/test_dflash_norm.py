# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Licensed under the MIT License.
"""Encoder lowering must preserve ports and reject unsafe pattern rewrites."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from models.qwen3_4b_dflash.dflash_norm import lower_encoder_norm


def model():
    """Small instance of the actual v6 encoder normalization topology."""
    nodes = [
        helper.make_node("MsMatmulS16S4", ["x"], ["projected"], domain="custom", w_shape=[64, 32]),
        helper.make_node("Cast", ["projected"], ["wide"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["wide", "gamma"], ["scaled"]),
        helper.make_node("Mul", ["wide", "wide"], ["square"]),
        helper.make_node("ReduceMean", ["square", "axes"], ["mean"], keepdims=1),
        helper.make_node("Add", ["mean", "epsilon"], ["variance"]),
        helper.make_node("Sqrt", ["variance"], ["root"]),
        helper.make_node("Div", ["scaled", "root"], ["normalized"]),
        helper.make_node("Cast", ["normalized"], ["y"], to=TensorProto.FLOAT16),
    ]
    constants = [numpy_helper.from_array(np.linspace(0.5, 1.0, 32).astype(np.float16).astype(np.float32), "gamma"),
                 numpy_helper.from_array(np.array([-1], np.int64), "axes"),
                 numpy_helper.from_array(np.array(1e-6, np.float32), "epsilon")]
    graph = helper.make_graph(nodes, "encoder", [helper.make_tensor_value_info("x", TensorProto.FLOAT16,
                                                                               [1, "seq", 64])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, "seq", 32])],
                              initializer=constants)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("custom", 1)],
                             ir_version=8)


class EncoderNormTest(unittest.TestCase):
    """Guard mathematical, ownership and external-data preconditions."""

    def test_lower_and_repeat(self):
        """Keep the final name, exact gamma and epsilon; already lowered is a no-op."""
        graph_model = model()
        graph = graph_model.graph
        gamma = numpy_helper.to_array(graph.initializer[0]).copy()
        self.assertEqual(lower_encoder_norm(graph, Path.cwd()), 1)
        self.assertEqual([node.op_type for node in graph.node], ["MsMatmulS16S4", "MsRmsNorm"])
        self.assertEqual(list(graph.node[-1].input), ["projected", "y_gamma_fp16"])
        self.assertEqual(list(graph.node[-1].output), ["y"])
        np.testing.assert_array_equal(numpy_helper.to_array(graph.initializer[0]).astype(np.float32), gamma)
        self.assertAlmostEqual(helper.get_attribute_value(graph.node[-1].attribute[0]), 1e-6)
        self.assertEqual(lower_encoder_norm(graph, Path.cwd()), 0)
        onnx.checker.check_model(graph_model)

    def test_invalid_constants(self):
        """Never silently change precision, reduction axes, shape or epsilon."""
        cases = [("gamma", np.full(32, 0.1234567, np.float32)),
                 ("gamma", np.full(32, np.nan, np.float32)),
                 ("gamma", np.ones((1, 32), np.float32)),
                 ("gamma", np.ones(16, np.float32)),
                 ("axes", np.array([1], np.int64)),
                 ("epsilon", np.array(-1e-6, np.float32)),
                 ("epsilon", np.array(np.inf, np.float32))]
        for name, value in cases:
            with self.subTest(name=name, shape=value.shape):
                graph = model().graph
                tensor = next(item for item in graph.initializer if item.name == name)
                tensor.CopyFrom(numpy_helper.from_array(value, name))
                before = graph.SerializeToString()
                with self.assertRaises(ValueError):
                    lower_encoder_norm(graph, Path.cwd())
                self.assertEqual(graph.SerializeToString(), before)

    def test_observable_intermediate(self):
        """A side consumer or public intermediate prevents removing the chain."""
        for public in (False, True):
            graph = model().graph
            if public:
                graph.output.append(helper.make_tensor_value_info("wide", TensorProto.FLOAT, [1, "seq", 32]))
            else:
                graph.node.append(helper.make_node("Identity", ["wide"], ["side"]))
            with self.assertRaises(ValueError):
                lower_encoder_norm(graph, Path.cwd())

    def test_different_expression_is_not_rewritten(self):
        """Multiplication of two different values is not a square."""
        graph = model().graph
        graph.node[3].input[1] = "scaled"
        before = graph.SerializeToString()
        self.assertEqual(lower_encoder_norm(graph, Path.cwd()), 0)
        self.assertEqual(graph.SerializeToString(), before)

    def test_external_constants(self):
        """The production merge reads relocated constants without loading big weights."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            path = Path(directory) / "encoder.onnx"
            onnx.save_model(model(), path, save_as_external_data=True, all_tensors_to_one_file=True,
                            location="constants.bin", size_threshold=0)
            loaded = onnx.load(path, load_external_data=False)
            self.assertEqual(lower_encoder_norm(loaded.graph, path.parent), 1)
            onnx.checker.check_model(loaded)


if __name__ == "__main__":
    unittest.main()
