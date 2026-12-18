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
"""Full Qwen2.5-0.5B Q3/Q4 LoRA export and switching on Kirin 9030."""

import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tempfile
import uuid

import pytest

PROMPT = "请只回答一个颜色名称。"
MAX_TOKENS = 16
RESULT_PREFIX = "LORA_ST_RESULT "
STAGES = (
    "baseline", "a", "b", "a_again", "reset", "reset_again",
    "reference_a", "reference_b", "reference_zero",
)
CHECKS = (
    "a_matches_reference", "b_matches_reference", "a_again_matches_reference",
    "reset_matches_baseline", "reset_again_matches_baseline", "zero_matches_baseline",
    "adapters_change_output", "multiple_tokens",
)


def _is_integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _stage_failed(stage):
    """Whether a stage payload is missing or reports a non-zero status."""
    return not isinstance(stage, dict) or not _is_integer(stage.get("status")) or stage["status"] != 0


def _stage_text_invalid(text):
    """Whether generated text contains invalid UTF-8 or is punctuation-only."""
    if "�" in text:
        return True
    return not any(character.isalnum() for character in text)


def _stage_count_invalid(count):
    """Whether token_count is outside the requested multi-token window."""
    return not _is_integer(count) or not 2 <= count <= MAX_TOKENS


def _stage_reason_invalid(reason, count):
    """Whether finish_reason is outside the accepted terminal set."""
    if not _is_integer(reason) or reason not in (1, 3):
        return True
    return reason == 3 and count != MAX_TOKENS


def _assert_stage(name, stage):
    """Validate generated text without exposing device output in pytest failures."""
    if _stage_failed(stage):
        pytest.fail(f"{name} failed", pytrace=False)
    text = stage.get("generated")
    if not isinstance(text, str) or not text.strip():
        pytest.fail(f"{name} generated no text", pytrace=False)
    if _stage_text_invalid(text):
        pytest.fail(f"{name} generated invalid or punctuation-only text", pytrace=False)
    count = stage.get("token_count")
    if _stage_count_invalid(count):
        pytest.fail(f"{name} violated the requested multi-token limit", pytrace=False)
    reason = stage.get("finish_reason")
    if _stage_reason_invalid(reason, count):
        pytest.fail(f"{name} reported an invalid terminal reason or length", pytrace=False)


def assert_lora_result(stdout):
    """Reject success-only logs and independently verify every generated result."""
    if "\ufffd" in stdout:
        pytest.fail("device stdout contains invalid UTF-8", pytrace=False)
    lines = [line[len(RESULT_PREFIX):] for line in stdout.splitlines()
             if line.startswith(RESULT_PREFIX)]
    if len(lines) != 1:
        pytest.fail("expected exactly one LoRA result record", pytrace=False)
    try:
        report = json.loads(lines[0])
    except json.JSONDecodeError:
        pytest.fail("invalid LoRA result JSON; see archived device logs", pytrace=False)
    if not isinstance(report, dict) or not _is_integer(report.get("status")) or report["status"] != 0:
        pytest.fail("runner failed", pytrace=False)
    stages, checks = report.get("stages"), report.get("checks")
    if not isinstance(stages, dict) or not isinstance(checks, dict):
        pytest.fail("missing LoRA stages or checks", pytrace=False)
    for name in STAGES:
        _assert_stage(name, stages.get(name))
    for name in CHECKS:
        if checks.get(name) is not True:
            pytest.fail(f"runner invariant failed: {name}", pytrace=False)
    pairs = (
        ("a", "reference_a"), ("b", "reference_b"), ("a_again", "reference_a"),
        ("reset", "baseline"), ("reset_again", "baseline"), ("reference_zero", "baseline"),
    )
    for left, right in pairs:
        if stages[left]["generated"] != stages[right]["generated"]:
            pytest.fail(f"generation mismatch: {left} versus {right}", pytrace=False)
    for name, color in (("a", "红色"), ("b", "蓝色")):
        if color not in stages[name]["generated"]:
            pytest.fail(f"{name} generated the wrong color task", pytrace=False)
    outputs = {stages[name]["generated"] for name in ("baseline", "a", "b")}
    if len(outputs) != 3:
        pytest.fail("both adapters must change generation and differ from each other", pytrace=False)
    return report


def _assert_base_manifest(manifest, root):
    """Verify the full-model base package resources and LoRA manifest fields."""
    graph, = (graph for graph in manifest["graphs"] if graph["id"] == "text")
    expected = {"num_layers": 24, "hidden_size": 896, "vocab_size": 151936, "max_length": 1024}
    for key, value in expected.items():
        assert graph["dims"][key] == value, f"full Qwen2.5 base has wrong {key}"
    assert manifest["lora.present"] is True
    assert manifest["lora.input_name"] == "lora_weights"
    resources = (
        graph["file"], "vocab/vocab.bin",
        "assets/embedding_quant.bin", "assets/rope_cos.bin",
        "assets/rope_sin.bin", "assets/attention_mask.bin",
    )
    for resource in resources:
        assert (root / resource).stat().st_size > 0, f"missing {resource}"


def _assert_packages(packages, msl_pack):
    """Check full-model geometry and the byte-identical adapter layout contract."""
    meta = packages["base"].with_name("lora_meta.json").read_bytes()
    layout = json.loads(meta)
    assert layout["rank"] == 16 and layout["num_tensors"] == 504 and layout["total_bytes"] == 13910016
    lora_id = hashlib.sha256(meta).hexdigest()
    for name, package in packages.items():
        with tempfile.TemporaryDirectory(prefix="st_lora_unpack_") as directory:
            root = Path(directory)
            manifest = msl_pack.unpack(str(package), directory)
            assert (root / "lora_meta.json").read_bytes() == meta, f"{name} layout mismatch"
            assert manifest["lora_id"] == lora_id, f"{name} LoRA identity mismatch"
            if name == "base":
                _assert_base_manifest(manifest, root)
            else:
                assert manifest["package.kind"] == "lora"
                assert "lora.weight_sha256" not in manifest
                weights = root / "lora_weights.bin"
                assert weights.stat().st_size == manifest["lora.total_bytes"] > 0


def _assert_lora_operators(graph, prefixes):
    """Require exactly one A and B branch per metadata projection prefix."""
    for operator in ("MsLoraA", "MsLoraB"):
        branches = [node for node in graph.node if node.op_type == operator]
        expected_names = {f"{prefix}/{operator}" for prefix in prefixes}
        assert len(branches) == len(prefixes) and {node.name for node in branches} == expected_names, (
            f"{operator} projections differ from LoRA metadata")


def _assert_live_residual(graph, base, lora_b, live):
    """Require the LoRA B output to feed a live residual Add node."""
    has_live_residual = any(
        node.op_type == "Add"
        and set(node.input) == {base.output[0], lora_b.output[0]}
        and node.output[0] in live
        for node in graph.node
    )
    assert has_live_residual, "missing live LoRA residual addition"


def _assert_lora_branch_attributes(prefix, lora_a, lora_b, tensors):
    """Check custom-domain attributes against the packed metadata offsets."""
    from onnx import helper

    a_weight = tensors[f"{prefix}/lora_a/weight"]
    a_scale = tensors[f"{prefix}/lora_a/scale"]
    b_weight = tensors[f"{prefix}/lora_b/weight"]
    expected = (
        (lora_a, {"qw_offset": [a_weight["offset"]], "scale_offset": [a_scale["offset"]],
                  "weight_shape": a_weight["shape"], "group_size": [32]}),
        (lora_b, {"w_offset": [b_weight["offset"]], "weight_shape": b_weight["shape"]}),
    )
    for node, attributes in expected:
        actual = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
        assert node.domain == "custom" and actual == attributes, "LoRA attributes differ from metadata"


def _assert_lora_branch(prefix, graph, nodes, tensors, live):
    """Check one projection's connected A/B residual path and attributes."""
    base = nodes[f"{prefix}/MatMul_quant"]
    lora_a, lora_b = (nodes[f"{prefix}/{operator}"] for operator in ("MsLoraA", "MsLoraB"))
    assert list(lora_a.input) == [base.input[0], "lora_weights"], "disconnected LoRA A"
    assert list(lora_b.input) == [lora_a.output[0], "lora_weights"], "disconnected LoRA B"
    _assert_live_residual(graph, base, lora_b, live)
    _assert_lora_branch_attributes(prefix, lora_a, lora_b, tensors)


def _assert_lora_branches(graph, nodes, meta, live):
    """Check packed input, metadata offsets and the connected A/B residual path."""
    from onnx import TensorProto

    packed = next(value for value in graph.input if value.name == "lora_weights")
    assert packed.type.tensor_type.elem_type == TensorProto.INT8
    assert [dim.dim_value for dim in packed.type.tensor_type.shape.dim] == [meta["total_bytes"]]
    tensors = {tensor["name"]: tensor for tensor in meta["tensors"]}
    prefixes = {name.rsplit("/", 2)[0] for name in tensors}
    projections = (
        "self_attn/q_proj", "self_attn/k_proj", "self_attn/v_proj",
        "self_attn/o_proj", "mlp/gate_proj", "mlp/up_proj", "mlp/down_proj",
    )
    expected = set()
    for layer in range(24):
        for projection in projections:
            expected.add(f"/model/layers.{layer}/{projection}")
    assert prefixes == expected and len(meta["tensors"]) == 504 and meta["num_tensors"] == 504, (
        "LoRA metadata must cover all 24 x 7 projections")
    _assert_lora_operators(graph, prefixes)
    for prefix in prefixes:
        _assert_lora_branch(prefix, graph, nodes, tensors, live)


def assert_q3_graph(graph, meta, quant_type="q3_0"):
    """Require every decoder projection and LoRA branch to contribute to logits."""
    projections = ("self_attn/q_proj", "self_attn/k_proj", "self_attn/v_proj",
                   "self_attn/o_proj", "mlp/gate_proj", "mlp/up_proj", "mlp/down_proj")
    expected = {f"/model/layers.{layer}/{projection}/MatMul_quant"
                for layer in range(24) for projection in projections}
    nodes = {node.name: node for node in graph.node}
    op_type = {"q3_0": "MsQuant3N0Group32", "q4_0": "MsQuant4N0Group32"}[quant_type]
    decoder = [node for node in graph.node if node.op_type == op_type]
    assert len(decoder) == len(expected) and {node.name for node in decoder} == expected, (
        f"full Qwen2.5 decoder must contain all 24 x 7 {quant_type} projections"
    )
    weights = {tensor.name for tensor in graph.initializer if tensor.HasField("raw_data") or tensor.external_data}
    assert all(node.input[1] in weights for node in decoder), "decoder weights are missing"
    q4 = [node for node in graph.node if node.op_type == "MsLMHeadQ4N0"]
    assert len(q4) == 1 and "lm_head" in q4[0].name, "expected one Q4 lm_head"
    assert list(q4[0].input[1:]) == ["embedding_weight", "skip_lmhead"], "invalid Q4 head inputs"
    producers = {output: node for node in graph.node for output in node.output}
    pending = [value.name for value in graph.output if value.name == "logits"]
    live = set()
    while pending:
        value = pending.pop()
        if value in live:
            continue
        live.add(value)
        if value in producers:
            pending.extend(producers[value].input)
    required = decoder + q4 + [node for node in graph.node if node.op_type in ("MsLoraA", "MsLoraB")]
    assert all(node.output[0] in live for node in required), "disconnected decoder/head/LoRA graph"
    _assert_lora_branches(graph, nodes, meta, live)


def assert_export_graph(base, quant_type="q3_0"):
    """Inspect the retained GGUF-loaded graph used by the exporter's OMG stage."""
    import onnx

    configs = list(base.parent.glob(".msl_export_*/qwen2_5_config.json"))
    assert len(configs) == 1, "expected one retained full-model export"
    config = json.loads(configs[0].read_text(encoding="utf-8"))
    quant_name = config["onnx"]
    assert quant_name.endswith("_quant.onnx"), "unexpected Qwen quantized graph name"
    # run_pipeline replaces this skeleton with the same stem's GGUF-loaded graph.
    final_graph = configs[0].with_name(quant_name.removesuffix("_quant.onnx") + "_gguf.onnx")
    assert final_graph.is_file(), "GGUF-populated OMG input was not retained"
    meta = json.loads(base.with_name("lora_meta.json").read_text(encoding="utf-8"))
    assert_q3_graph(onnx.load(final_graph, load_external_data=False).graph, meta, quant_type)


def run_device_command(command, directory, label, timeout, allow_nonzero=False):
    """Archive raw bytes even on timeout; keep device IDs out of failure reports."""
    timed_out = False
    try:
        result = subprocess.run(command, capture_output=True, timeout=timeout, check=False)
        stdout, stderr = result.stdout, result.stderr
    except subprocess.TimeoutExpired as error:
        stdout, stderr = error.stdout or b"", error.stderr or b""
        timed_out = True
    except OSError:
        pytest.fail(f"BinRunner {label} could not start", pytrace=False)
    (directory / f"{label}_stdout.log").write_bytes(stdout)
    (directory / f"{label}_stderr.log").write_bytes(stderr)
    if timed_out:
        pytest.fail(f"BinRunner {label} timed out; see archived device logs", pytrace=False)
    decoded = stdout.decode("utf-8", errors="replace")
    if "\ufffd" in decoded or "\ufffd" in stderr.decode("utf-8", errors="replace"):
        pytest.fail(f"BinRunner {label} emitted invalid UTF-8; see archived device logs", pytrace=False)
    if result.returncode != 0:
        if allow_nonzero:
            return None
        pytest.fail(f"BinRunner {label} failed; see archived device logs", pytrace=False)
    return decoded


def run_on_device(device, runner, packages):
    """Upload to an isolated BinRunner directory without restarting workloads."""
    br, udid, port = device
    command = [br, "-t", udid, "-p", str(port)]
    remote = f"lora_st_{uuid.uuid4().hex}"
    artifacts = [runner, *(packages[name] for name in ("base", "task_a", "task_b"))]
    completed = False
    try:
        _ = run_device_command(command + ["push", str(runner), f"{remote}/{runner.name}"],
                               runner.parent, f"push_{runner.name}", 600)
        listing = run_device_command(command + ["ls", remote], runner.parent, "ls", 60, allow_nonzero=True)
        execution_remote = remote if listing is not None else f"bin/{remote}"
        for artifact in artifacts[1:]:
            _ = run_device_command(command + ["push", str(artifact), f"{remote}/{artifact.name}"],
                                   runner.parent, f"push_{artifact.name}", 600)
        arguments = [*(f"@/{execution_remote}/{path.name}" for path in artifacts), PROMPT, str(MAX_TOKENS)]
        stdout = run_device_command(command + ["run", "--timeout", "1800", shlex.join(arguments)],
                                    runner.parent, "device", 1860)
    except BaseException:
        completed = False
        raise
    else:
        (runner.parent / "result.json").write_text(
            json.dumps(assert_lora_result(stdout), ensure_ascii=False) + "\n", encoding="utf-8")
        completed = True
    finally:
        try:
            run_device_command(command + ["rm", remote], runner.parent, "cleanup", 60)
        except pytest.fail.Exception:
            if completed:
                raise


@pytest.mark.kirin9030
@pytest.mark.parametrize(
    "model_id",
    ["qwen2.5-0.5b-q3-lora", "qwen2.5-0.5b-q4-lora", "qwen2.5-0.5b-q3-lora-m128"],
    indirect=True,
)
def test_qwen2_5_0b5_lora_full_chain(lora_runner, lora_packages, model_cfg, request):
    """Fresh full GGUF export, baseline/A/B/A/reset/reset and independent references."""
    _assert_packages(lora_packages, request.getfixturevalue("msl_pack"))
    assert_export_graph(lora_packages["base"], model_cfg["quant_type"])
    run_on_device(request.getfixturevalue("device_ready"), lora_runner, lora_packages)
