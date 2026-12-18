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
"""Host-only regressions for the full-model LoRA ST result contract."""

import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
from types import ModuleType, SimpleNamespace

import pytest


def _load_st_module(name, filename):
    path = Path(__file__).resolve().parents[1] / "st" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ST = _load_st_module("lora_full_chain_st", "test_lora_full_chain.py")
FIXTURES = _load_st_module("lora_st_fixtures", "conftest.py")


def test_wheel_checks_the_same_operator_path_as_export(tmp_path, tmp_path_factory, monkeypatch, capsys):
    """Check the operator package from the environment used by the exporter."""
    operators = tmp_path / "operators"
    operators.mkdir()
    adapter = operators / "mslite_llm_ops.py"
    adapter.write_text(
        "MsRmsNorm = MsAddRmsNorm = MsAddSoftmax = MsGroupMatmul = "
        "MsQuant4N0Group32 = MsRotaryPosEmb = MsScatterND = object\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(operators))
    run = subprocess.run

    def run_check(command, **kwargs):
        if command[1:3] == ["-m", "pip"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return run(command, check=kwargs.pop("check", False), **kwargs)

    monkeypatch.setattr(FIXTURES.subprocess, "run", run_check)
    FIXTURES.installed_wheel.__wrapped__({"wheel": "unused.whl"}, tmp_path_factory)
    assert str(adapter) in capsys.readouterr().out


@pytest.fixture(name="report")
def fixture_report():
    """Successful generation with distinct tasks and independent fresh references."""
    outputs = {
        "baseline": "你好，我是助手。", "a": "红色是我的选择。", "b": "蓝色是我的选择。",
        "a_again": "红色是我的选择。", "reset": "你好，我是助手。", "reset_again": "你好，我是助手。",
        "reference_a": "红色是我的选择。", "reference_b": "蓝色是我的选择。", "reference_zero": "你好，我是助手。",
    }
    return {
        "status": 0,
        "stages": {name: {"status": 0, "generated": text, "token_count": 4,
                          "finish_reason": 1} for name, text in outputs.items()},
        "checks": {name: True for name in ST.CHECKS},
    }


def _record(report):
    return ST.RESULT_PREFIX + json.dumps(report, ensure_ascii=False) + "\n"


def test_lora_result_accepts_generation_among_runtime_logs(report):
    """Cover: lora result accepts generation among runtime logs."""
    output = "NNRT model loaded\n" + _record(report) + "<<< exit=0\n"
    assert ST.assert_lora_result(output)["stages"]["a"]["generated"] == "红色是我的选择。"


@pytest.mark.parametrize("output", ["[finish reason] stop\n[stats] tokens=16\n", ""])
def test_lora_result_requires_structured_generation(output):
    """Cover: lora result requires structured generation."""
    with pytest.raises(pytest.fail.Exception):
        ST.assert_lora_result(output)


def test_lora_result_rejects_duplicate_records(report):
    """Cover: lora result rejects duplicate records."""
    with pytest.raises(pytest.fail.Exception):
        ST.assert_lora_result(_record(report) * 2)


@pytest.mark.parametrize("name", ST.STAGES)
@pytest.mark.parametrize("field,value", [("status", 1), ("generated", " \n"), ("token_count", 1)])
def test_lora_result_rejects_failed_or_empty_stage(report, name, field, value):
    """Cover: lora result rejects failed or empty stage."""
    report["stages"][name][field] = value
    with pytest.raises(pytest.fail.Exception):
        ST.assert_lora_result(_record(report))


@pytest.mark.parametrize("name", ["a", "b", "a_again", "reset", "reset_again", "reference_zero"])
def test_lora_result_rechecks_equality_instead_of_trusting_flags(report, name):
    """Cover: lora result rechecks equality instead of trusting flags."""
    report["stages"][name]["generated"] = "错误的独立结果"
    with pytest.raises(pytest.fail.Exception):
        ST.assert_lora_result(_record(report))


@pytest.mark.parametrize("text", ["...", "\ufffd"])
def test_lora_result_rejects_invalid_generation(report, text):
    """Cover: lora result rejects invalid generation."""
    report["stages"]["baseline"]["generated"] = text
    with pytest.raises(pytest.fail.Exception):
        ST.assert_lora_result(_record(report))


@pytest.mark.parametrize("name", ST.CHECKS)
def test_lora_result_rejects_failed_runner_invariant(report, name):
    """Cover: lora result rejects failed runner invariant."""
    report["checks"][name] = False
    with pytest.raises(pytest.fail.Exception):
        ST.assert_lora_result(_record(report))


@pytest.mark.parametrize("replacement", ["baseline", "b"])
def test_lora_result_rejects_ineffective_or_indistinguishable_adapters(report, replacement):
    """Cover: lora result rejects ineffective or indistinguishable adapters."""
    for name in ("a", "a_again", "reference_a"):
        report["stages"][name]["generated"] = report["stages"][replacement]["generated"]
    with pytest.raises(pytest.fail.Exception):
        ST.assert_lora_result(_record(report))


def test_lora_result_rejects_overall_failure(report):
    """Cover: lora result rejects overall failure."""
    report["status"] = 1
    with pytest.raises(pytest.fail.Exception):
        ST.assert_lora_result(_record(report))


@pytest.fixture(name="resources")
def fixture_resources(tmp_path, monkeypatch, request):
    """Provide a local Q4 GGUF, adapters and a simulated quantizer."""
    config = FIXTURES.MODELS["qwen2.5-0.5b-q3-lora"]
    model = tmp_path / config["source"]
    model.write_bytes(b"GGUFsource")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    inputs = {"path": scratch / config["path"],
              "task_a": tmp_path / "qwen2.5-0.5b-lora-a.gguf",
              "task_b": tmp_path / "qwen2.5-0.5b-lora-b.gguf"}
    inputs["task_a"].write_bytes(b"GGUFa")
    inputs["task_b"].write_bytes(b"GGUFb")
    options = {"--package": str(tmp_path), "--model-dir": str(tmp_path), "--msl": None}
    monkeypatch.setenv("MSLITE_LLM_ST_DEVICE", "1")
    quant = tmp_path / "wheel" / "mslite_llm_quant"
    quant.mkdir(parents=True)
    (quant / "__init__.py").write_text("", encoding="utf-8")
    (quant / "gguf_quant.py").write_text("print('wheel quantizer')\n", encoding="utf-8")

    def prepare(*_args, **_kwargs):
        inputs["path"].write_bytes(b"GGUFbase")
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(FIXTURES.subprocess, "run", prepare)

    request = SimpleNamespace(config=SimpleNamespace(getoption=options.get),
                              getfixturevalue=lambda name: str(tmp_path / "wheel"),
                              addfinalizer=request.addfinalizer)
    factory = SimpleNamespace(mktemp=lambda name: scratch)
    request.factory = factory
    assert FIXTURES.lora_inputs.__wrapped__(request, config, factory) == inputs
    return request, config, inputs, options


@pytest.mark.parametrize("missing", [
    "--package", "--model-dir", "device", "source",
])
def test_lora_missing_resources_fail_instead_of_skipping(resources, monkeypatch, missing):
    """Every omitted prerequisite must fail at its own guard."""
    request, config, _, options = resources
    if missing in options:
        options[missing] = None
        message = f"LoRA ST requires {missing}"
    elif missing == "device":
        monkeypatch.delenv("MSLITE_LLM_ST_DEVICE")
        message = "LoRA ST requires MSLITE_LLM_ST_DEVICE=1"
    else:
        path = Path(options["--model-dir"]) / config["source"]
        path.unlink()
        message = "LoRA ST source GGUF missing from model directory"
    with pytest.raises(pytest.fail.Exception, match=f"^{re.escape(message)}$"):
        FIXTURES.lora_inputs.__wrapped__(request, config, request.factory)


def test_lora_prebuilt_msl_cannot_bypass_export(resources, tmp_path):
    """Cover: lora prebuilt msl cannot bypass export."""
    request, config, _, options = resources
    cached = tmp_path / "cached.msl"
    cached.write_bytes(b"cache")
    options["--msl"] = str(cached)
    with pytest.raises(pytest.fail.Exception, match="^LoRA ST always exports from GGUF; --msl is not supported$"):
        FIXTURES.lora_inputs.__wrapped__(request, config, request.factory)


def test_lora_preparation_uses_q4_model_and_wheel_in_scratch(resources, monkeypatch):
    """Quantize the Q4 base and use adapters from the same model directory."""
    request, config, inputs, options = resources
    model = Path(options["--model-dir"]) / config["source"]
    calls = []

    def prepare(command, **kwargs):
        calls.append((command, kwargs["env"], kwargs["timeout"]))
        inputs["path"].write_bytes(b"GGUFbase")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(FIXTURES.subprocess, "run", prepare)
    result = FIXTURES.lora_inputs.__wrapped__(request, config, request.factory)
    assert result == inputs
    assert len(calls) == 1
    assert calls[0][0][calls[0][0].index("--model") + 1] == str(model)
    assert calls[0][0][calls[0][0].index("--quant-type") + 1] == "q3_0"
    assert calls[0][1]["PYTHONPATH"].split(os.pathsep)[0] == request.getfixturevalue("installed_wheel")
    assert calls[0][2] < 90 * 60
    assert inputs["task_a"].read_bytes() == b"GGUFa"
    assert inputs["task_b"].read_bytes() == b"GGUFb"
    assert model.read_bytes() == b"GGUFsource"


def test_lora_q4_uses_original_model_without_quantization(resources, monkeypatch):
    """Use the Q4 base directly without generating a Q3 copy."""
    request, _, inputs, options = resources
    config = FIXTURES.MODELS["qwen2.5-0.5b-q4-lora"]
    source = Path(options["--model-dir"]) / config["source"]

    def unexpected_quantization(*_args, **_kwargs):
        pytest.fail("Q4 input must not be quantized")

    monkeypatch.setattr(FIXTURES.subprocess, "run", unexpected_quantization)
    result = FIXTURES.lora_inputs.__wrapped__(request, config, request.factory)
    assert result == {**inputs, "path": source}
    assert source.read_bytes() == b"GGUFsource"


def test_q4_graph_requires_q4_decoder(export_graph):
    """Cover: q4 graph requires q4 decoder."""
    model, meta, _, _ = export_graph
    for node in model.graph.node:
        if node.op_type == "MsQuant3N0Group32":
            node.op_type = "MsQuant4N0Group32"
    ST.assert_q3_graph(model.graph, meta, "q4_0")
    with pytest.raises(AssertionError):
        ST.assert_q3_graph(model.graph, meta, "q3_0")



def test_quantizer_uses_wheel_over_working_directory(resources, monkeypatch, tmp_path):
    """A same-named package in cwd cannot replace the installed quantizer."""
    request, config, _, _ = resources
    shadow = tmp_path / "mslite_llm_quant"
    shadow.mkdir()
    (shadow / "__init__.py").write_text("", encoding="utf-8")
    (shadow / "gguf_quant.py").write_text("print('shadow quantizer')\n", encoding="utf-8")
    commands = []

    def capture(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(FIXTURES.subprocess, "run", capture)
    with pytest.raises(pytest.fail.Exception):
        FIXTURES.lora_inputs.__wrapped__(request, config, request.factory)
    monkeypatch.undo()
    result = subprocess.run(commands[0], cwd=tmp_path, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "wheel quantizer"


@pytest.mark.parametrize("failure", ["exit", "timeout"])
def test_preparation_archives_output_on_failure(resources, monkeypatch, failure, capsys):
    """Child diagnostics are archived even on timeout, never printed to the console."""
    request, config, inputs, _ = resources

    def fail(command, **kwargs):
        kwargs["stdout"].write(b"private stdout /secret/path")
        kwargs["stderr"].write(b"private stderr /secret/path")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(FIXTURES.subprocess, "run", fail)
    with pytest.raises(pytest.fail.Exception) as error:
        FIXTURES.lora_inputs.__wrapped__(request, config, request.factory)
    output = inputs["path"].parent
    assert (output / "quantization.stdout.log").read_bytes() == b"private stdout /secret/path"
    assert (output / "quantization.stderr.log").read_bytes() == b"private stderr /secret/path"
    assert "quantization.*.log" in str(error.value)
    captured = capsys.readouterr()
    assert "/secret/path" not in captured.out + captured.err + str(error.value)


@pytest.mark.parametrize("failure", ["exit", "timeout", "missing", "invalid"])
def test_lora_preparation_failure_is_reported(resources, monkeypatch, failure):
    """Report failed, timed-out, missing, or invalid preparation output."""
    request, config, inputs, _ = resources
    inputs["path"].unlink()

    def prepare(command, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        if failure == "exit":
            return SimpleNamespace(returncode=1)
        if failure == "invalid":
            inputs["path"].write_bytes(b"invalid")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(FIXTURES.subprocess, "run", prepare)
    with pytest.raises(pytest.fail.Exception, match={
        "exit": "Q3 quantization failed",
        "timeout": "Q3 quantization timed out",
        "missing": "generated GGUF missing or empty",
        "invalid": "generated invalid GGUF",
    }[failure]):
        FIXTURES.lora_inputs.__wrapped__(request, config, request.factory)


@pytest.mark.parametrize("task", ["task_a", "task_b"])
@pytest.mark.parametrize("failure", ["missing", "empty", "invalid"])
def test_lora_adapter_resource_failure_is_reported(resources, task, failure):
    """Reject missing or invalid prebuilt adapter inputs."""
    request, config, inputs, _ = resources
    path = inputs[task]
    if failure == "missing":
        path.unlink()
    elif failure == "empty":
        path.write_bytes(b"")
    else:
        path.write_bytes(b"invalid")
    with pytest.raises(pytest.fail.Exception, match=re.escape(path.name)):
        FIXTURES.lora_inputs.__wrapped__(request, config, request.factory)


def test_lora_runner_comes_from_release_without_ndk(resources, tmp_path, monkeypatch):
    """The release supplies the device runner without an NDK on the ST node."""
    monkeypatch.delenv("OHOS_NDK", raising=False)
    runner = tmp_path / "tests/st/lora-st-runner"
    runner.parent.mkdir(parents=True)
    runner.write_bytes(b"\x7fELF" + bytes(14) + b"\xb7\x00" + bytes(4))
    request = SimpleNamespace(getfixturevalue=lambda name: {"root": str(tmp_path)})
    scratch = tmp_path / "runner_scratch"
    scratch.mkdir()
    factory = SimpleNamespace(mktemp=lambda name: scratch)
    copied = FIXTURES.lora_runner.__wrapped__(resources[2], request, factory)
    assert copied.read_bytes() == runner.read_bytes()
    runner.unlink()
    with pytest.raises(pytest.fail.Exception, match="runner missing"):
        FIXTURES.lora_runner.__wrapped__(resources[2], request, factory)


def test_lora_runner_rejects_wrong_architecture(resources, tmp_path):
    """Cover: lora runner rejects wrong architecture."""
    runner = tmp_path / "tests/st/lora-st-runner"
    runner.parent.mkdir(parents=True)
    runner.write_bytes(b"\x7fELF" + bytes(20))
    request = SimpleNamespace(getfixturevalue=lambda name: {"root": str(tmp_path)})
    with pytest.raises(pytest.fail.Exception, match="not an AArch64 ELF"):
        FIXTURES.lora_runner.__wrapped__(resources[2], request, None)


@pytest.mark.parametrize("task,text", [("a", "绿色是我的选择。"), ("b", "黄色是我的选择。")])
def test_lora_result_rejects_consistently_wrong_task(report, task, text):
    """Cover: lora result rejects consistently wrong task."""
    for name in (task, f"reference_{task}", *(("a_again",) if task == "a" else ())):
        report["stages"][name]["generated"] = text
    with pytest.raises(pytest.fail.Exception, match=f"^{task} generated the wrong color task$"):
        ST.assert_lora_result(_record(report))


def test_lora_result_accepts_task_without_full_string_golden(report):
    """Cover: lora result accepts task without full string golden."""
    for name in ("a", "a_again", "reference_a"):
        report["stages"][name]["generated"] = "我选择红色。"
    for name in ("b", "reference_b"):
        report["stages"][name]["generated"] = "我选择蓝色。"
    assert ST.assert_lora_result(_record(report)) == report


def test_export_cli_uses_installed_script_not_cwd(tmp_path, monkeypatch):
    """The release script wins over a same-named checkout module."""
    wheel = tmp_path / "wheel"
    wheel.mkdir()
    script = wheel / "mslite_llm_export.py"
    script.write_text("print('installed wheel')\n", encoding="utf-8")
    (tmp_path / script.name).write_text("raise RuntimeError('cwd shadow')\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    command = FIXTURES.export_cli.__wrapped__(wheel)
    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=10)
    assert result.stdout == "installed wheel\n"
    script.unlink()
    with pytest.raises(pytest.fail.Exception, match="^installed wheel is missing mslite_llm_export.py$"):
        FIXTURES.export_cli.__wrapped__(wheel)


@pytest.mark.parametrize("status", [0, 1])
def test_device_discovery_failure_does_not_print_device_ids(monkeypatch, status):
    """Discovery failures must not leak requested or connected device IDs."""
    monkeypatch.setenv("BR_UDID", "private-requested-id")
    monkeypatch.setattr(FIXTURES.shutil, "which", lambda _name: "br")

    def run(*args, **_kwargs):
        return subprocess.CompletedProcess(
            args[0], status, "private-connected-id\n", "private-error-id\n")

    monkeypatch.setattr(FIXTURES.subprocess, "run", run)
    request = SimpleNamespace(config=SimpleNamespace(getoption=lambda _name: 8888))
    with pytest.raises(pytest.fail.Exception) as caught:
        FIXTURES.binrunner_env.__wrapped__(request)
    assert "private-" not in str(caught.value)
    assert caught.value.pytrace is False


def _assert_transfer_commands(calls, start, prefix):
    """Validate the command sequence for one device transfer iteration."""
    commands = calls[start:start + 7]
    pushes = [commands[index] for index in (0, 2, 3, 4)]
    destinations = [command[-1] for command, _ in pushes]
    directory = Path(destinations[0]).parent.as_posix()
    assert re.fullmatch(r"lora_st_[0-9a-f]+", directory)
    assert all(Path(destination).parent.as_posix() == directory for destination in destinations)
    assert [Path(destination).name for destination in destinations] == [
        "lora-runner", "base.msl", "task_a.msl", "task_b.msl",
    ]
    assert commands[1][0][-2:] == ["ls", directory]
    command, kwargs = commands[5]
    assert command[5:8] == ["run", "--timeout", "1800"]
    assert shlex.split(command[-1]) == [*(f"{prefix}{path}" for path in destinations), ST.PROMPT, "16"]
    assert kwargs["timeout"] == 1860 and "text" not in kwargs
    assert commands[6][0][-2:] == ["rm", directory]
    return directory


@pytest.mark.parametrize("probe_status,prefix", [(0, "@/"), (1, "@/bin/")])
def test_device_transfer_uses_unique_matching_paths(tmp_path, monkeypatch, report, probe_status, prefix):
    """Both BinRunner layouts use unique upload directories and matching execution paths."""
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        status = probe_status if command[5] == "ls" else 0
        return subprocess.CompletedProcess(command, status, _record(report).encode("utf-8"), b"")

    monkeypatch.setattr(ST.subprocess, "run", run)
    runner = tmp_path / "lora-runner"
    packages = {name: tmp_path / f"{name}.msl" for name in ("base", "task_a", "task_b")}
    for _ in range(2):
        ST.run_on_device(("br", "private-device-id", 8888), runner, packages)
    run_dirs = [_assert_transfer_commands(calls, start, prefix) for start in (0, 7)]
    assert run_dirs[0] != run_dirs[1]
    assert json.loads((tmp_path / "result.json").read_text(encoding="utf-8")) == report


@pytest.mark.parametrize("failure", ["exit", "timeout", "stdout", "stderr"])
def test_device_failure_archives_raw_bytes_without_leaking_identity(tmp_path, monkeypatch, failure):
    """Raw diagnostics survive each failure without appearing in the failure text."""
    command = ["br", "-t", "private-device-id", "run"]
    stdout = b"private-device-id stdout" + (b"\xff" if failure == "stdout" else b"")
    stderr = b"private-device-id stderr" + (b"\xff" if failure == "stderr" else b"")

    def run(*_args, **_kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, 1860, output=stdout, stderr=stderr)
        return subprocess.CompletedProcess(command, 1 if failure == "exit" else 0, stdout, stderr)

    monkeypatch.setattr(ST.subprocess, "run", run)
    with pytest.raises(pytest.fail.Exception) as caught:
        ST.run_device_command(command, tmp_path, "device", 1860)
    assert "private-device-id" not in str(caught.value)
    assert caught.value.pytrace is False
    assert (tmp_path / "device_stdout.log").read_bytes() == stdout
    assert (tmp_path / "device_stderr.log").read_bytes() == stderr


def test_device_command_allows_nonzero_and_archives_output(tmp_path, monkeypatch):
    """Cover: device command allows nonzero and archives output."""
    command = ["br", "ls", "case"]
    monkeypatch.setattr(
        ST.subprocess, "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(command, 1, b"stdout", b"stderr"),
    )
    assert ST.run_device_command(command, tmp_path, "probe", 60, allow_nonzero=True) is None
    assert (tmp_path / "probe_stdout.log").read_bytes() == b"stdout"
    assert (tmp_path / "probe_stderr.log").read_bytes() == b"stderr"


@pytest.mark.parametrize("failure", ["timeout", "oserror", "stdout", "stderr", "nonzero_invalid"])
def test_device_command_allow_nonzero_still_rejects_execution_errors(tmp_path, monkeypatch, failure):
    """A probe may fail normally but cannot hide command or decoding errors."""
    command = ["br", "ls", "private-device-id"]
    stdout = b"private-device-id" + (b"\xff" if failure in ("stdout", "nonzero_invalid") else b"")
    stderr = b"private-device-id" + (b"\xff" if failure == "stderr" else b"")

    def run(*_args, **_kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, 60, output=stdout, stderr=stderr)
        if failure == "oserror":
            raise OSError("private-device-id")
        return subprocess.CompletedProcess(command, 1 if failure == "nonzero_invalid" else 0, stdout, stderr)

    monkeypatch.setattr(ST.subprocess, "run", run)
    with pytest.raises(pytest.fail.Exception) as caught:
        ST.run_device_command(command, tmp_path, "probe", 60, allow_nonzero=True)
    assert "private-device-id" not in str(caught.value)
    assert caught.value.pytrace is False
    if failure != "oserror":
        assert (tmp_path / "probe_stdout.log").read_bytes() == stdout
        assert (tmp_path / "probe_stderr.log").read_bytes() == stderr


def _append_fixture_projection(helper, tensor, layer, projection, previous, nodes, tensors, weights):
    """Append one fixture projection's nodes and metadata, returning its adapted output name."""
    prefix = f"/model/layers.{layer}/{projection}"
    output, weight = '/'.join((prefix, "output")), '/'.join((prefix, "weight"))
    a_out, b_out, adapted = '/'.join((prefix, "a")), '/'.join((prefix, "b")), '/'.join((prefix, "adapted"))
    offset = len(tensors) // 3 * 1568
    nodes.extend([
        helper.make_node("MsQuant3N0Group32", [previous, weight], [output],
                         name='/'.join((prefix, "MatMul_quant")), domain="custom"),
        helper.make_node("MsLoraA", [previous, "lora_weights"], [a_out],
                         name='/'.join((prefix, "MsLoraA")), domain="custom", qw_offset=[offset],
                         scale_offset=[offset + 512], weight_shape=[32, 16], group_size=[32]),
        helper.make_node("MsLoraB", [a_out, "lora_weights"], [b_out],
                         name='/'.join((prefix, "MsLoraB")), domain="custom",
                         w_offset=[offset + 544], weight_shape=[16, 32]),
        helper.make_node("Add", [output, b_out], [adapted], name='/'.join((prefix, "residual"))),
    ])
    tensors.extend([
        {"name": '/'.join((prefix, "lora_a/weight")), "shape": [32, 16], "offset": offset},
        {"name": '/'.join((prefix, "lora_a/scale")), "shape": [1, 16], "offset": offset + 512},
        {"name": '/'.join((prefix, "lora_b/weight")), "shape": [16, 32], "offset": offset + 544},
    ])
    weights.append(helper.make_tensor(weight, tensor.UINT8, [1], b"\x01", raw=True))
    return adapted


def _write_fixture_export(tmp_path, onnx, model, meta):
    """Write the fixture model, retained GGUF copy, config and layout metadata."""
    directory = tmp_path / ".msl_export_fresh"
    directory.mkdir()
    (directory / "qwen2_5_config.json").write_text(
        json.dumps({"onnx": "qwen2.5_0.5b_quant.onnx"}), encoding="utf-8")
    (tmp_path / "lora_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    onnx.save(model, directory / "qwen2.5_0.5b_quant.onnx")
    final = directory / "qwen2.5_0.5b_gguf.onnx"
    onnx.save(model, final)
    return final


@pytest.fixture(name="export_graph")
def fixture_export_graph(tmp_path):
    """Small payloads with full projection topology for graph-validation regressions."""
    onnx = pytest.importorskip("onnx")
    helper, tensor = onnx.helper, onnx.TensorProto
    nodes, weights, tensors = [], [], []
    previous = "inputs_embeds"
    for layer in range(24):
        for projection in ("self_attn/q_proj", "self_attn/k_proj", "self_attn/v_proj",
                           "self_attn/o_proj", "mlp/gate_proj", "mlp/up_proj", "mlp/down_proj"):
            previous = _append_fixture_projection(
                helper, tensor, layer, projection, previous, nodes, tensors, weights)
    nodes.append(helper.make_node("MsLMHeadQ4N0", [previous, "embedding_weight", "skip_lmhead"],
                                  ["logits"], name="/lm_head/MatMul_quant", domain="custom"))
    inputs = [helper.make_tensor_value_info("lora_weights", tensor.INT8, [168 * 1568])]
    outputs = [helper.make_tensor_value_info("logits", tensor.FLOAT16, [1])]
    model = helper.make_model(helper.make_graph(nodes, "fixture", inputs, outputs, weights))
    meta = {"total_bytes": 168 * 1568, "num_tensors": 504, "tensors": tensors}
    final = _write_fixture_export(tmp_path, onnx, model, meta)
    return model, meta, final, tmp_path / "base.msl"


def test_export_graph_inspects_retained_gguf_graph(export_graph):
    """Cover: export graph inspects retained gguf graph."""
    _, _, final, base = export_graph
    ST.assert_export_graph(base)
    final.unlink()
    with pytest.raises(AssertionError, match="GGUF-populated OMG input was not retained"):
        ST.assert_export_graph(base)


@pytest.mark.parametrize("broken", [
    "q4_fallback", "missing", "duplicate", "head", "head_skip", "weights", "dead_branch",
])
def test_export_graph_rejects_invalid_final_graph_even_with_valid_skeleton(export_graph, broken):
    """A valid skeleton must not mask a corrupt final OMG input."""
    onnx = pytest.importorskip("onnx")
    model, _, final, base = export_graph
    graph = model.graph
    if broken == "q4_fallback":
        graph.node[0].op_type = "MsQuant4N0Group32"
    elif broken == "missing":
        del graph.node[0]
    elif broken == "duplicate":
        graph.node[4].name = graph.node[0].name
    elif broken == "head":
        graph.node[-1].op_type = "MatMul"
    elif broken == "head_skip":
        del graph.node[-1].input[-1]
    elif broken == "weights":
        del graph.initializer[0]
    else:
        graph.node[-1].input[0] = graph.node[-3].input[0]
    onnx.save(model, final)
    with pytest.raises(AssertionError):
        ST.assert_export_graph(base)


@pytest.mark.parametrize("broken", [
    "a_input", "b_input", "offset", "shape", "packed_size", "projection", "duplicate",
])
def test_export_graph_rejects_lora_metadata_or_connection_mismatch(export_graph, broken):
    """Every adapter branch must match the metadata and contribute to logits."""
    model, meta, _, _ = export_graph
    graph = model.graph
    if broken == "a_input":
        graph.node[-4].input[0] = graph.node[0].input[0]
    elif broken == "b_input":
        graph.node[-3].input[1] = "embedding_weight"
    elif broken == "offset":
        meta["tensors"][-3]["offset"] += 1
    elif broken == "shape":
        meta["tensors"][-3]["shape"] = [64, 16]
    elif broken == "packed_size":
        meta["total_bytes"] += 1
    elif broken == "duplicate":
        graph.node.append(graph.node[-4])
    else:
        graph.node[-4].name = "/model/layers.0/self_attn/q_proj/MsLoraA"
    with pytest.raises(AssertionError):
        ST.assert_q3_graph(graph, meta)


@pytest.mark.parametrize("count,reason", [(17, 3), (2, 3), (4, 0), (4, 2), (4, 4), (True, 1)])
def test_lora_result_rejects_wrong_limit_or_terminal_reason(report, count, reason):
    """Cover: lora result rejects wrong limit or terminal reason."""
    report["stages"]["a"].update(token_count=count, finish_reason=reason)
    with pytest.raises(pytest.fail.Exception):
        ST.assert_lora_result(_record(report))


def test_export_graph_rejects_dead_add_with_live_subtraction(export_graph):
    """A disconnected correct Add cannot conceal the wrong live residual operator."""
    onnx = pytest.importorskip("onnx")
    model, meta, _, _ = export_graph
    addition = model.graph.node[-2]
    unused_add = onnx.NodeProto()
    unused_add.CopyFrom(addition)
    unused_add.name += "_unused"
    unused_add.output[0] += "_unused"
    addition.op_type = "Sub"
    model.graph.node.append(unused_add)
    with pytest.raises(AssertionError, match="missing live LoRA residual addition"):
        ST.assert_q3_graph(model.graph, meta)


@pytest.mark.parametrize("failure", ["runner", "probe_timeout", "base", "task_a", "task_b", "run"])
def test_device_partial_failure_preserves_error_and_cleans(tmp_path, monkeypatch, failure):
    """Every failed transfer or execution removes only its own directory."""
    calls = []

    def run(command, **_kwargs):
        calls.append(command)
        action = command[5]
        if failure == "probe_timeout" and action == "ls":
            raise subprocess.TimeoutExpired(command, 60, output=b"private-id", stderr=b"probe error")
        failed_push = action == "push" and Path(command[-2]).name == {
            "runner": "lora-runner", "base": "base.msl", "task_a": "task_a.msl", "task_b": "task_b.msl",
        }.get(failure)
        should_fail = failed_push or action == "rm"
        if failure == "run" and action == "run":
            should_fail = True
        if should_fail:
            return subprocess.CompletedProcess(command, 1, b"private-id", b"failure")
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(ST.subprocess, "run", run)
    packages = {name: tmp_path / f"{name}.msl" for name in ("base", "task_a", "task_b")}
    with pytest.raises(pytest.fail.Exception) as caught:
        ST.run_on_device(("br", "private-id", 8888), tmp_path / "lora-runner", packages)
    assert "private-id" not in str(caught.value)
    assert caught.value.pytrace is False
    directory = Path(calls[0][-1]).parent.as_posix()
    assert re.fullmatch(r"lora_st_[0-9a-f]+", directory)
    assert calls[-1][-2:] == ["rm", directory]
    if failure in ("runner", "base", "task_a", "task_b"):
        name = "lora-runner" if failure == "runner" else f"{failure}.msl"
        assert f"BinRunner push_{name} failed" in str(caught.value)
    if failure == "run":
        assert "BinRunner device failed" in str(caught.value)
    if failure == "runner":
        assert len(calls) == 2
    if failure == "probe_timeout":
        assert [command[5] for command in calls] == ["push", "ls", "rm"]
        assert "timed out" in str(caught.value)


def _write_lifecycle_case(tmp_path, fixture_name, outcome):
    """Create a case that checks artifacts before and after fixture teardown."""
    test_file = tmp_path / f"test_lifecycle_{fixture_name}_{outcome}.py"
    q3_name = FIXTURES.MODELS["qwen2.5-0.5b-q3-lora"]["path"]
    test_file.write_text(
        "from pathlib import Path\n"
        f"def test_case({fixture_name}):\n"
        f"    value = {fixture_name}\n"
        "    paths = value.values() if isinstance(value, dict) else [value]\n"
        "    assert all(Path(path).is_file() for path in paths)\n"
        + ("    assert (Path(value['base']).parent / 'intermediate.onnx').is_file()\n"
           if fixture_name == "lora_packages" else
           "    assert (Path(value).parent / 'intermediate.onnx').is_file()\n"
           if outcome not in ("external", "export_fail") else "")
        + ("    assert False, 'intentional failure'\n" if outcome == "fail" else "")
        + "\ndef test_after_case():\n"
        + f"    root = Path({str(tmp_path / 'pytest-tmp')!r})\n"
        + "    assert not list(root.rglob('*.msl'))\n"
        + "    assert not list(root.rglob('*.onnx'))\n"
        + f"    assert not list(root.rglob({q3_name!r}))\n",
        encoding="utf-8",
    )
    return test_file


def _assert_lifecycle_artifacts(tmp_path, fixture_name):
    """Verify external inputs and logs survive while generated files are removed."""
    config = FIXTURES.MODELS["qwen2.5-0.5b-q3-lora"]
    model_dir = tmp_path / "models"
    assert (model_dir / config["source"]).read_bytes() == b"GGUFsource"
    for name in ("task_a", "task_b"):
        assert (model_dir / config[name]).read_bytes() == b"GGUFadapter"
    assert (tmp_path / "user.msl").read_bytes() == b"user model"
    output = tmp_path / "pytest-tmp"
    assert not list(output.rglob(config["path"]))
    assert not list(output.rglob("task_*.gguf"))
    assert not list(output.rglob("st_export*"))
    assert not list(output.rglob("st_lora_export*"))
    if fixture_name == "lora_packages":
        logs = list(output.rglob("quantization.*.log"))
        assert {path.name for path in logs} == {"quantization.stdout.log", "quantization.stderr.log"}
        assert {path.read_bytes() for path in logs} == {b"quantizer stdout", b"quantizer stderr"}


def _prepare_lifecycle_paths(tmp_path):
    """Create model, adapter, external package and wheel fixture inputs."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    config = dict(FIXTURES.MODELS["qwen2.5-0.5b-q3-lora"], target="kirin9020")
    source = model_dir / config["source"]
    source.write_bytes(b"GGUFsource")
    for name in ("task_a", "task_b"):
        (model_dir / config[name]).write_bytes(b"GGUFadapter")
    external = tmp_path / "user.msl"
    external.write_bytes(b"user model")
    wheel = tmp_path / "wheel"
    quantizer = wheel / "mslite_llm_quant" / "gguf_quant.py"
    quantizer.parent.mkdir(parents=True)
    quantizer.write_text("", encoding="utf-8")
    return config, source, external, wheel


def _install_lifecycle_doubles(monkeypatch, outcome):
    """Replace quantizer, exporter and adapter expansion with lifecycle doubles."""
    def quantize(command, **kwargs):
        Path(command[command.index("--output") + 1]).write_bytes(b"GGUFgenerated")
        kwargs["stdout"].write(b"quantizer stdout")
        kwargs["stderr"].write(b"quantizer stderr")
        return SimpleNamespace(returncode=1 if outcome == "quant_fail" else 0)

    def export(command, *_args):
        output = Path(command[command.index("--output") + 1])
        output.write_bytes(b"generated package")
        (output.parent / "intermediate.onnx").write_bytes(b"intermediate")
        return 1 if outcome == "export_fail" else 0

    def expand(source, destination):
        Path(destination).write_bytes(Path(source).read_bytes())
        if outcome == "expand_fail":
            raise ValueError("adapter expansion failed")

    monkeypatch.setattr(FIXTURES.subprocess, "run", quantize)
    monkeypatch.setattr(FIXTURES, "_run_export", export)
    monkeypatch.setattr(FIXTURES, "_expand_lora_adapter", expand)


def _build_lifecycle_plugin(tmp_path, config, source, external, wheel, outcome):
    """Build an isolated pytest plugin exposing the fixture module under test."""
    plugin = ModuleType("lora_lifecycle_fixtures")
    plugin.msl_package = FIXTURES.msl_package
    plugin.lora_inputs = FIXTURES.lora_inputs
    plugin.lora_packages = FIXTURES.lora_packages

    def add_options(parser):
        parser.addoption("--package", default=str(tmp_path))
        parser.addoption("--model-dir", default=str(source.parent))
        parser.addoption("--msl", default=str(external) if outcome == "external" else None)

    plugin.pytest_addoption = add_options
    plugin.model_cfg = pytest.fixture(scope="session", name="model_cfg")(lambda: config)
    plugin.installed_wheel = pytest.fixture(scope="session", name="installed_wheel")(lambda: str(wheel))
    plugin.ddk_env = pytest.fixture(scope="session", name="ddk_env")(lambda: {})
    plugin.export_cli = pytest.fixture(scope="session", name="export_cli")(lambda: ["export"])
    plugin.model_input = pytest.fixture(scope="session", name="model_input")(lambda: str(source))
    reports = []

    def record_report(report):
        reports.append((report.nodeid.rsplit("::", 1)[-1], report.when, report.outcome))

    plugin.pytest_runtest_logreport = record_report
    return plugin, reports


@pytest.mark.parametrize("fixture_name,outcome", [
    ("lora_packages", "pass"),
    ("lora_packages", "fail"),
    ("lora_packages", "quant_fail"),
    ("lora_packages", "export_fail"),
    ("lora_packages", "expand_fail"),
    ("msl_package", "pass"),
    ("msl_package", "fail"),
    ("msl_package", "export_fail"),
    ("msl_package", "external"),
])
def test_fixture_artifacts_follow_pytest_lifecycle(tmp_path, monkeypatch, fixture_name, outcome):
    """Generated artifacts disappear after teardown, including failed fixture setup."""
    config, source, external, wheel = _prepare_lifecycle_paths(tmp_path)
    monkeypatch.setenv("MSLITE_LLM_ST_DEVICE", "1")
    _install_lifecycle_doubles(monkeypatch, outcome)
    plugin, reports = _build_lifecycle_plugin(tmp_path, config, source, external, wheel, outcome)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")

    test_file = _write_lifecycle_case(tmp_path, fixture_name, outcome)
    result = pytest.main(
        ["-q", "-p", "no:cacheprovider", "--confcutdir", str(tmp_path),
         "--basetemp", str(tmp_path / "pytest-tmp"), str(test_file)],
        plugins=[plugin],
    )
    assert result == (0 if outcome in ("pass", "external") else 1)
    if outcome in ("quant_fail", "export_fail", "expand_fail"):
        assert ("test_case", "setup", "failed") in reports
    else:
        assert ("test_case", "call", "failed" if outcome == "fail" else "passed") in reports
    assert ("test_case", "teardown", "passed") in reports
    assert ("test_after_case", "call", "passed") in reports
    _assert_lifecycle_artifacts(tmp_path, fixture_name)


def _write_task_adapter_source(tmp_path):
    """Write one synthetic task adapter GGUF and return its tensors and modules."""
    gguf = pytest.importorskip("gguf")
    np = pytest.importorskip("numpy")
    source = tmp_path / "task.gguf"
    writer = gguf.GGUFWriter(str(source), "qwen2")
    writer.add_float32("adapter.lora.alpha", 16.0)
    a = np.full((16, 4864 // 32, 34), 7, dtype=np.uint8)
    a[:, :, :2] = np.array([0.5], dtype="<f2").view(np.uint8)
    b = np.full((896, 16), 0.25, dtype=np.float16)
    writer.add_tensor("blk.23.ffn_down.weight.lora_a", a.reshape(16, -1),
                      raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    writer.add_tensor("blk.23.ffn_down.weight.lora_b", b)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return gguf, np, source, a, b


def _assert_expanded_projection(tensors, prefix, k_dim, n_dim, gguf):
    """Check one expanded projection's shapes and quant types, returning its tensors."""
    ta, tb = tensors[prefix + "a"], tensors[prefix + "b"]
    assert tuple(ta.shape) == (k_dim, 16)
    assert tuple(tb.shape) == (16, n_dim)
    assert ta.tensor_type == gguf.GGMLQuantizationType.Q8_0
    assert tb.tensor_type == gguf.GGMLQuantizationType.F16
    return ta, tb


def _assert_task_tensors(ta, tb, a, b, np):
    """Check the preserved task projections match the source bytes."""
    assert ta.data.tobytes() == a.tobytes()
    assert np.array_equal(tb.data, b)


def _assert_generated_projection(ta, tb, k_dim, np):
    """Check each generated projection carries the canonical synthetic constants."""
    blocks = ta.data.reshape(16, k_dim // 32, 34)
    assert np.all(blocks[:, :, 2:] == 1)
    assert np.all(blocks[:, :, :2] == np.array([2 ** -12], dtype="<f2").view(np.uint8))
    assert np.all(tb.data == np.float16(2 ** -12))


def _assert_expanded_projections(tensors, expansion, gguf, np, a, b):
    """Verify every expanded projection shape, type and payload."""
    for layer in range(24):
        for projection, (k, n) in expansion.PROJECTIONS.items():
            prefix = f"blk.{layer}.{projection}.weight.lora_"
            ta, tb = _assert_expanded_projection(tensors, prefix, k, n, gguf)
            if layer == 23 and projection == "ffn_down":
                _assert_task_tensors(ta, tb, a, b, np)
            else:
                _assert_generated_projection(ta, tb, k, np)


def _assert_expanded_file(destination, expansion, gguf, np, a, b):
    """Check header fields, tensor count and every projection in an expanded GGUF."""
    reader = gguf.GGUFReader(destination)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    assert len(tensors) == 336
    assert reader.fields["adapter.lora.alpha"].contents() == 16.0
    _assert_expanded_projections(tensors, expansion, gguf, np, a, b)


def test_full_adapter_expansion_preserves_task_and_populates_every_projection(tmp_path):
    """Expand both task matrices without dropping any target projection."""
    gguf, np, source, a, b = _write_task_adapter_source(tmp_path)
    expansion = _load_st_module("lora_st_expansion", "prepare_lora_adapters.py")
    before = source.read_bytes()
    destination = tmp_path / "expanded.gguf"
    expansion.expand_adapter(source, destination)
    _assert_expanded_file(destination, expansion, gguf, np, a, b)
    second = tmp_path / "second.gguf"
    expansion.expand_adapter(source, second)
    assert destination.read_bytes() == second.read_bytes()
    assert source.read_bytes() == before
    with pytest.raises(ValueError):
        expansion.expand_adapter(source, source)
