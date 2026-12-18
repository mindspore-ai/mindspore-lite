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
"""ST shared fixtures: release package / model inputs / device declaration.

ST guards the shipped artifact: it always runs against the release package
(``--package``, the build.sh tarball), never the source tree. The exporter wheel
inside the package is installed to a scratch dir and both the export CLI
(``mslite-llm-export``) and ``utils.msl_pack`` are exercised from there. The
operator adapter package ``mslite_llm_ops`` must be installed by CI beforehand.

    # Full chain: package -> install wheel -> export (GGUF -> .msl) -> mslite-chat
    MSLITE_LLM_ST_DEVICE=1 pytest tests/st \
        --package=output/mindspore-lite-llm-linux-x64-0.1.0.tar.gz \
        --model-dir=/path/to/models

    # kirin9030 runner: collect only the cases marked for that platform
    MSLITE_LLM_ST_DEVICE=1 pytest tests/st \
        --package=output/mindspore-lite-llm-linux-x64-0.1.0.tar.gz \
        --model-dir=/path/to/models --platform=kirin9030

    # Reuse an already-built .msl (skips the export stage)
    MSLITE_LLM_ST_DEVICE=1 pytest tests/st \
        --package=output/mindspore-lite-llm-linux-x64-0.1.0.tar.gz --msl=/path/model.msl

Fixtures skip (pytest.skip) when their prerequisite is absent; failures abort
the case. The LoRA full-chain case instead fails on missing prerequisites and
always exports fresh packages. Device execution requires ``MSLITE_LLM_ST_DEVICE=1``.
"""
# pylint: disable=redefined-outer-name,unused-argument  # fixture deps/names


import importlib.util
import logging
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import time
from collections import deque
from pathlib import Path

import pytest

# Model parameter table: one entry per guarded model.  The export options are
# consumed by mslite-llm-export (see export/README.md).
MODELS = {
    "qwen2.5-0.5b": {
        "path": "qwen2.5-0.5b-instruct-q4_0.gguf",
        "max_length": 1024,
        "chunk_size": 64,
    },
    "qwen3-0.6b": {
        "path": "qwen3-0.6b-q4_0.gguf",
        "max_length": 1024,
        "chunk_size": 64,
    },
    "qwen2.5-0.5b-q4-lora": {
        "source": "qwen2.5-0.5b-instruct-q4_0.gguf",
        "path": "qwen2.5-0.5b-instruct-q4_0.gguf",
        "quant_type": "q4_0",
        "task_a": "qwen2.5-0.5b-lora-a.gguf",
        "task_b": "qwen2.5-0.5b-lora-b.gguf",
        "max_length": 1024,
        "chunk_size": 64,
    },
    "qwen2.5-0.5b-q3-lora": {
        "source": "qwen2.5-0.5b-instruct-q4_0.gguf",
        "path": "qwen2.5-0.5b-instruct-q3_0.gguf",
        "quant_type": "q3_0",
        "task_a": "qwen2.5-0.5b-lora-a.gguf",
        "task_b": "qwen2.5-0.5b-lora-b.gguf",
        "max_length": 1024,
        "chunk_size": 64,
    },
}
MODELS["qwen2.5-0.5b-q3-lora-m128"] = dict(MODELS["qwen2.5-0.5b-q3-lora"], chunk_size=128)
SUPPORTED_PLATFORMS = ("kirin9020", "kirin9030")

EXPORT_TIMEOUT_SECONDS = 7200
LORA_PREPARATION_TIMEOUT_SECONDS = 1800
EXPORT_HEARTBEAT_SECONDS = 60
EXPORT_POLL_SECONDS = 1
EXPORT_HEARTBEAT_TAIL_LINES = 5
EXPORT_FAILURE_TAIL_LINES = 200


class _PytestStreamHandler(logging.StreamHandler):
    """Emit through the stdout stream active during the current pytest phase."""

    def emit(self, record):
        self.stream = sys.stdout
        super().emit(record)


_PROGRESS_LOGGER = logging.getLogger("mslite_llm.st.progress")
_PROGRESS_LOGGER.setLevel(logging.INFO)
_PROGRESS_LOGGER.propagate = False
_PROGRESS_LOGGER.addHandler(_PytestStreamHandler())


def _require_key(mapping, key):
    """Return mapping[key], raising KeyError if absent (H3107-safe)."""
    value = mapping.get(key)
    if value is None and key not in mapping:
        raise KeyError(key)
    return value


def _is_export_milestone(line):
    """Keep Python exporter stage logs while suppressing verbose OMG details."""
    return any(f" {level} " in line for level in ("INFO", "WARNING", "ERROR", "CRITICAL"))


def _drain_export_output(reader, pending, tail):
    """Read newly appended exporter output and log only high-level stages."""
    data = reader.read()
    if not data:
        return pending, 0

    text = pending + data.decode("utf-8", errors="replace")
    lines = text.splitlines(keepends=True)
    pending = ""
    if lines and not lines[-1].endswith(("\n", "\r")):
        pending = lines.pop()

    suppressed = 0
    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        tail.append(line)
        if _is_export_milestone(line):
            _PROGRESS_LOGGER.info("%s", line)
        else:
            suppressed += 1
    return pending, suppressed


def _log_export_tail(title, tail, limit):
    """Log a bounded recent-output section for heartbeat or failure diagnosis."""
    recent = list(tail)[-limit:]
    if recent:
        _PROGRESS_LOGGER.info("[ST] %s:\n%s", title, "\n".join(recent))


class _ExportOutput:
    """Track partial lines and bounded diagnostic output for one process."""

    def __init__(self):
        self.tail = deque(maxlen=EXPORT_FAILURE_TAIL_LINES)
        self.pending = ""
        self.suppressed = 0

    def drain(self, reader):
        """Ingest complete lines written since the previous poll."""
        self.pending, count = _drain_export_output(reader, self.pending, self.tail)
        self.suppressed += count

    def finish(self, reader):
        """Flush the remaining output, including an unterminated final line."""
        self.drain(reader)
        if self.pending:
            self.tail.append(self.pending)
            if _is_export_milestone(self.pending):
                _PROGRESS_LOGGER.info("%s", self.pending)
            else:
                self.suppressed += 1


def _wait_for_export(process, cmd, reader, state, started):
    """Poll the exporter and emit milestones or a periodic heartbeat."""
    next_heartbeat = EXPORT_HEARTBEAT_SECONDS
    while True:
        remaining = EXPORT_TIMEOUT_SECONDS - (time.monotonic() - started)
        if remaining <= 0:
            process.kill()
            process.wait()
            state.drain(reader)
            if state.pending:
                state.tail.append(state.pending)
            _log_export_tail("Exporter output before timeout", state.tail, EXPORT_FAILURE_TAIL_LINES)
            raise subprocess.TimeoutExpired(cmd, EXPORT_TIMEOUT_SECONDS)

        try:
            returncode = process.wait(timeout=min(EXPORT_POLL_SECONDS, remaining))
        except subprocess.TimeoutExpired:
            state.drain(reader)
        else:
            state.drain(reader)
            return returncode

        elapsed = time.monotonic() - started
        if elapsed >= next_heartbeat:
            _PROGRESS_LOGGER.info(
                "[ST] Model export still running: %ds; suppressed %d verbose line(s) since last heartbeat",
                int(elapsed),
                state.suppressed,
            )
            _log_export_tail("Recent exporter output", state.tail, EXPORT_HEARTBEAT_TAIL_LINES)
            state.suppressed = 0
            next_heartbeat += EXPORT_HEARTBEAT_SECONDS


def _run_export(cmd, env):
    """Run exporter with live milestones, rate-limited OMG output and heartbeat."""
    started = time.monotonic()
    _PROGRESS_LOGGER.info("[ST] Model export process started; verbose OMG output is rate-limited")
    state = _ExportOutput()
    with tempfile.TemporaryDirectory(prefix="llm_st_export_log_") as log_dir:
        log_path = os.path.join(log_dir, "export.log")
        with open(log_path, "wb") as output, open(log_path, "rb") as reader:
            with subprocess.Popen(cmd, stdout=output, stderr=subprocess.STDOUT, env=env) as process:
                returncode = _wait_for_export(process, cmd, reader, state, started)
            state.finish(reader)

    if returncode != 0:
        _log_export_tail("Export failure output tail", state.tail, EXPORT_FAILURE_TAIL_LINES)
    _PROGRESS_LOGGER.info(
        "[ST] Model export process exited: code=%d, elapsed=%ds; suppressed %d remaining verbose line(s)",
        returncode,
        int(time.monotonic() - started),
        state.suppressed,
    )
    return returncode


def pytest_addoption(parser):
    """Register the ST command-line options (package/model directory/msl)."""
    parser.addoption("--package", default=None,
                     help="release package path (.tar.gz or extracted dir); ST runs against it")
    parser.addoption("--model-dir", default=None,
                     help="root directory containing raw inputs registered in conftest.MODELS")
    parser.addoption("--platform", default="kirin9020", choices=SUPPORTED_PLATFORMS,
                     help="target SoC used for export and DDK checks (default: kirin9020)")
    parser.addoption("--br-port", default="8888",
                     help="local hdc forwarding port used by BinRunner (default: 8888)")
    parser.addoption("--msl", default=None,
                     help="pre-built .msl package; when given the export stage is skipped")


def pytest_configure(config):
    """Register the real-device platforms used to select ST cases."""
    for platform in SUPPORTED_PLATFORMS:
        config.addinivalue_line("markers", f"{platform}: runs on a {platform} device")


def pytest_collection_modifyitems(config, items):
    """Collect only cases marked for the platform selected by the gate job."""
    platform = config.getoption("--platform")
    selected = []
    deselected = []
    unmarked = []
    for item in items:
        supported = {
            name for name in SUPPORTED_PLATFORMS
            if item.get_closest_marker(name) is not None
        }
        if not supported:
            unmarked.append(item.nodeid)
        elif platform in supported:
            selected.append(item)
        else:
            deselected.append(item)
    if unmarked:
        raise pytest.UsageError(
            "ST cases must declare at least one platform marker: " + ", ".join(unmarked)
        )
    if deselected:
        config.hook.pytest_deselected(items=deselected)
    items[:] = selected


def pytest_generate_tests(metafunc):
    """Expose the selected SoC in the test id and JUnit report."""
    if "platform" in metafunc.fixturenames:
        platform = metafunc.config.getoption("--platform")
        metafunc.parametrize("platform", [platform], ids=[platform], scope="session")


@pytest.fixture(scope="session")
def model_id(request):
    """Model id declared by a test through indirect parametrization."""
    name = getattr(request, "param", None)
    if not name:
        pytest.fail("test must declare a model id through the model_id fixture")
    if name not in MODELS:
        pytest.fail(f"model {name!r} not registered (available: {list(MODELS)})")
    return name


@pytest.fixture(scope="session")
def model_cfg(model_id, platform):
    """Export option table for the selected model id."""
    config = dict(MODELS[model_id])
    config["target"] = platform
    return config


@pytest.fixture(scope="session")
def release(request, tmp_path_factory):
    """The release package under test: extract (or accept) it, locate bin/."""
    path = request.config.getoption("--package")
    if not path:
        pytest.skip("no release package given: pass --package=output/<name>.tar.gz")
    if not os.path.exists(path):
        pytest.fail(f"--package path does not exist: {path}")

    root = path
    if os.path.isfile(path):
        if not tarfile.is_tarfile(path):
            pytest.fail(f"--package is not a tar archive: {path}")
        extract_root = os.path.join(tmp_path_factory.mktemp("st_release"), "pkg")
        with tarfile.open(path) as tf:
            tf.extractall(extract_root, filter="data")
        # The release archive wraps its contents in a single top-level package
        # directory; descend into it so bin/ and tool/ resolve as before.
        entries = os.listdir(extract_root)
        root = extract_root
        if len(entries) == 1 and os.path.isdir(os.path.join(extract_root, entries[0])):
            root = os.path.join(extract_root, entries[0])
    elif not os.path.isdir(path):
        pytest.fail(f"--package is neither a tar archive nor a directory: {path}")
    info = {"root": root}
    info["mslite_chat"] = os.path.join(root, "bin", "mslite-chat")
    tool_dir = os.path.join(root, "tool")
    names = os.listdir(tool_dir) if os.path.isdir(tool_dir) else []
    exporter_wheels = [
        os.path.join(tool_dir, name) for name in names
        if name.startswith("mslite_llm-") and name.endswith(".whl")
    ]
    if len(exporter_wheels) != 1:
        pytest.fail(
            "release package must contain exactly one mslite_llm wheel; "
            f"found {len(exporter_wheels)}"
        )
    info["wheel"] = exporter_wheels[0]
    missing = [
        key for key in ("root", "mslite_chat", "wheel")
        if info.get(key) is None or not os.path.exists(info.get(key))
    ]
    if missing:
        pytest.fail(f"release package incomplete (missing: {missing})")
    return info


@pytest.fixture(scope="session")
def installed_wheel(release, tmp_path_factory):
    """Install the packaged exporter and check CI's operator adapters."""
    install_dir = os.path.join(tmp_path_factory.mktemp("st_wheel"), "site")
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", "-q",
         "--target", install_dir, release["wheel"]],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        pytest.fail(f"wheel install failed:\n{result.stdout}\n{result.stderr}")

    check = subprocess.run(
        [sys.executable, "-c", textwrap.dedent("""
            import mslite_llm_ops

            required = (
                "MsRmsNorm", "MsAddRmsNorm", "MsAddSoftmax", "MsGroupMatmul",
                "MsQuant4N0Group32", "MsRotaryPosEmb", "MsScatterND",
            )
            missing = [name for name in required if not hasattr(mslite_llm_ops, name)]
            if missing:
                raise SystemExit("operator adapter package is missing: " + ", ".join(missing))
            import os as _os
            _os.write(1, (mslite_llm_ops.__file__ + "\\n").encode())
        """)],
        capture_output=True, text=True, check=False,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(
            filter(None, (install_dir, os.environ.get("PYTHONPATH", ""))))),
    )
    if check.returncode != 0:
        pytest.fail(f"operator adapter check failed:\n{check.stdout}\n{check.stderr}")
    adapter_file = check.stdout.strip()
    if adapter_file:
        _PROGRESS_LOGGER.info("[ST] Export adapters: %s", adapter_file)
    else:
        _PROGRESS_LOGGER.info("[ST] Export adapters verified under %s", install_dir)
    return install_dir


@pytest.fixture(scope="session")
def export_cli(installed_wheel):
    """Run the installed wheel's script, never a module shadowed by the cwd."""
    script = Path(installed_wheel).resolve() / "mslite_llm_export.py"
    if not script.is_file():
        pytest.fail("installed wheel is missing mslite_llm_export.py")
    return [sys.executable, str(script)]


@pytest.fixture(scope="session")
def msl_pack(installed_wheel):  # pylint: disable=unused-argument
    """msl_pack loaded from the installed wheel by file path (guards the artifact)."""
    msl_pack_py = os.path.join(installed_wheel, "utils", "msl_pack.py")
    spec = importlib.util.spec_from_file_location("msl_pack", msl_pack_py)
    msl_pack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(msl_pack)
    return msl_pack


@pytest.fixture(scope="session")
def model_input(request, model_cfg):
    """Raw model path resolved from --model-dir and the model registry."""
    model_dir = request.config.getoption("--model-dir")
    if not model_dir:
        pytest.skip("no model directory given: pass --model-dir=/path/to/models")
    if not os.path.isdir(model_dir):
        pytest.fail(f"--model-dir is not a directory: {model_dir}")
    path = os.path.join(model_dir, model_cfg["path"])
    if not os.path.exists(path):
        pytest.fail(f"registered model input does not exist: {path}")
    return path


@pytest.fixture(scope="session")
def ddk_env():
    """The DDK environment must be sourced before ST runs.

    omg (compiled during the export stage) and te_fusion (its Python plugin)
    are resolved from ``DDK_PATH``; a missing/incomplete environment fails the
    run up front instead of surfacing as a confusing omg error deep inside the
    pipeline.
    """
    ddk = os.environ.get("DDK_PATH", "").strip()
    if not ddk:
        pytest.fail(
            "DDK not configured: source the DDK env first, e.g. "
            "`source $DDK/tools/tools_ascendc/set_ascendc_env.sh`"
        )
    omg = os.path.join(ddk, "tools", "tools_omg", "omg")
    if not os.path.isfile(omg):
        pytest.fail(f"DDK omg not found under DDK_PATH: {omg}")
    return ddk


@pytest.fixture(scope="session")
def binrunner_env(request):
    """BinRunner (``br``) must be installed and reach the device.

    The inference stage executes the packaged ``mslite-chat`` on the phone via
    BinRunner's memory loader (the only non-root exec path on HarmonyOS).  An
    absent CLI or unreachable device aborts the run up front.  Returns
    ``(br_path, udid, local_port)``; with multiple devices the first one is used
    (override via ``BR_UDID``).  The local port selects the existing hdc
    forwarding rule used for file transfer.
    """
    br = shutil.which("br")
    if not br:
        pytest.fail(
            "BinRunner (br) not found on PATH; install it and set up the device "
            "(`br setup`). See the BinRunner project docs."
        )
    port_text = str(request.config.getoption("--br-port")).strip()
    try:
        port = int(port_text)
    except ValueError:
        pytest.fail(f"--br-port must be an integer: {port_text!r}")
    if not 1 <= port <= 65535:
        pytest.fail(f"--br-port must be in 1-65535: {port}")
    requested = os.environ.get("BR_UDID", "").strip()
    selection = ["-t", requested, "-p", str(port)] if requested else []
    proc = subprocess.run(
        [br, *selection, "devices"], capture_output=True, text=True, timeout=60, check=False
    )
    devices = [line for line in proc.stdout.splitlines() if line.strip()]
    if proc.returncode != 0 or not devices:
        pytest.fail("BinRunner cannot see a device (`br devices` failed)", pytrace=False)
    udid = requested or devices[0]
    if udid not in devices:
        pytest.fail("BR_UDID is not among the connected devices", pytrace=False)
    return br, udid, port


@pytest.fixture(scope="session")
def device_ready(binrunner_env, ddk_env, mslite_chat):
    """Real-device gate: MSLITE_LLM_ST_DEVICE=1 plus a working BinRunner/DDK.

    Unlike the other fixtures, an undeclared device is a skip (host-only run);
    once declared, a missing BinRunner or DDK setup fails loudly, and the
    packaged mslite-chat must be an AArch64 ELF (device inference needs the
    OHOS build, `build.sh -b nnrt`).
    """
    if os.environ.get("MSLITE_LLM_ST_DEVICE") != "1":
        pytest.skip("device not declared: set MSLITE_LLM_ST_DEVICE=1 to run NPU inference")
    with open(mslite_chat, "rb") as f:
        head = f.read(24)
    if len(head) != 24 or head[:4] != b"\x7fELF":
        pytest.fail(f"{mslite_chat} is not an ELF binary")
    e_machine = struct.unpack("<H", head[18:20])[0]
    if e_machine != 0xB7:  # EM_AARCH64
        pytest.fail(
            f"{mslite_chat} is not AArch64 (e_machine={e_machine:#x}); "
            "device inference needs the OHOS build (`build.sh -b nnrt`)"
        )
    return binrunner_env


@pytest.fixture
def msl_package(request, model_cfg, installed_wheel, tmp_path_factory, ddk_env):
    """The .msl package: reuse --msl when given, otherwise run the packaged export.

    The export stage runs the wheel's ``mslite-llm-export`` (GGUF/HF -> ONNX ->
    omg(.omc) -> .msl).  omg needs the DDK env sourced (checked up front by
    ``ddk_env``) and the Ms* custom ops installed; the first compile is slow
    (kernel cache makes reruns fast).
    """
    given = request.config.getoption("--msl")
    if given:
        if not os.path.isfile(given):
            pytest.fail(f"--msl file does not exist: {given}")
        return given

    # Export stage prerequisites are fetched lazily so --msl runs do not
    # require a raw model from --model-dir or the wheel.
    model_input = request.getfixturevalue("model_input")
    export_cli = request.getfixturevalue("export_cli")
    output_dir = tmp_path_factory.mktemp("st_export")
    request.addfinalizer(lambda: shutil.rmtree(output_dir))
    out = os.path.join(output_dir, "model.msl")
    cmd = export_cli + [
        "--model", model_input,
        "--output", out,
        "--target", model_cfg["target"],
        "--max-length", str(model_cfg["max_length"]),
        "--chunk-size", str(model_cfg["chunk_size"]),
    ]
    # Keep the DDK on PYTHONPATH: omg's te_fusion is resolved from the DDK
    # package/python dir, which must survive the wheel-first override.
    ddk_pythonpath = os.environ.get("PYTHONPATH", "").strip()
    pythonpath = installed_wheel
    if ddk_pythonpath:
        pythonpath = installed_wheel + os.pathsep + ddk_pythonpath
    env = dict(os.environ, PYTHONPATH=pythonpath)
    _PROGRESS_LOGGER.info("[ST] Exporting model (GGUF/HF -> ONNX -> OMC -> MSL)")
    try:
        returncode = _run_export(cmd, env)
    except subprocess.TimeoutExpired:
        pytest.fail(f"export pipeline timed out after {EXPORT_TIMEOUT_SECONDS}s")
    if returncode != 0:
        pytest.fail(f"export pipeline failed ({returncode}); see output tail above")
    if not os.path.isfile(out):
        pytest.fail(f"export pipeline did not produce {out}")
    _PROGRESS_LOGGER.info("[ST] Model export complete: %s", out)
    return out


@pytest.fixture(scope="session")
def mslite_chat(release):
    """mslite-chat from the release package bin/."""
    return release["mslite_chat"]


def _check_gguf(path, label):
    """Fail the LoRA fixture unless the file is a non-empty GGUF container."""
    if not path.is_file() or path.stat().st_size <= 4:
        pytest.fail(f"{label} missing or empty", pytrace=False)
    with path.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            pytest.fail(f"{label} has invalid GGUF header", pytrace=False)


def _quantize_q3(wheel, model, destination):
    """Quantize the shared Q4 source to Q3 with the installed wheel."""
    if not (wheel / "mslite_llm_quant" / "gguf_quant.py").is_file():
        pytest.fail("installed wheel is missing mslite_llm_quant.gguf_quant", pytrace=False)
    pythonpath = os.pathsep.join(filter(None, (str(wheel), os.environ.get("PYTHONPATH", ""))))
    env = dict(os.environ, PYTHONPATH=pythonpath)
    command = [
        sys.executable, "-c",
        "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); "
        "runpy.run_module('mslite_llm_quant.gguf_quant', run_name='__main__', alter_sys=True)",
        str(wheel), "--model", str(model), "--quant-type", "q3_0", "--output", str(destination),
    ]
    _PROGRESS_LOGGER.info("[ST] Preparing LoRA resources: Q3 quantization")
    with (destination.parent / "quantization.stdout.log").open("wb") as stdout, \
            (destination.parent / "quantization.stderr.log").open("wb") as stderr:
        try:
            result = subprocess.run(command, env=env, check=False, timeout=LORA_PREPARATION_TIMEOUT_SECONDS,
                                    stdout=stdout, stderr=stderr)
        except subprocess.TimeoutExpired:
            pytest.fail(f"LoRA ST Q3 quantization timed out after {LORA_PREPARATION_TIMEOUT_SECONDS}s; "
                        "see st_lora_inputs/quantization.*.log", pytrace=False)
    if result.returncode:
        pytest.fail(f"LoRA ST Q3 quantization failed (exit={result.returncode}); "
                    "see st_lora_inputs/quantization.*.log", pytrace=False)
    if not destination.is_file() or destination.stat().st_size <= 4:
        pytest.fail("LoRA ST generated GGUF missing or empty; see st_lora_inputs logs", pytrace=False)
    with destination.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            pytest.fail("LoRA ST generated invalid GGUF; see st_lora_inputs logs", pytrace=False)


@pytest.fixture
def lora_inputs(request, model_cfg, tmp_path_factory):
    """Use the Q4 source directly or prepare a temporary Q3 base."""
    if request.config.getoption("--msl"):
        pytest.fail("LoRA ST always exports from GGUF; --msl is not supported")
    for option in ("--package", "--model-dir"):
        if not request.config.getoption(option):
            pytest.fail(f"LoRA ST requires {option}")
    if os.environ.get("MSLITE_LLM_ST_DEVICE") != "1":
        pytest.fail("LoRA ST requires MSLITE_LLM_ST_DEVICE=1")
    model_dir = Path(request.config.getoption("--model-dir")).resolve()
    model = model_dir / model_cfg["source"]
    if not model.is_file():
        pytest.fail("LoRA ST source GGUF missing from model directory", pytrace=False)
    output = tmp_path_factory.mktemp("st_lora_inputs")
    inputs = {"path": model if model_cfg["quant_type"] == "q4_0" else output / model_cfg["path"]}
    if model_cfg["quant_type"] == "q3_0":
        request.addfinalizer(lambda: inputs["path"].unlink(missing_ok=True))
    inputs.update({key: model_dir / model_cfg[key] for key in ("task_a", "task_b")})
    for key in ("task_a", "task_b"):
        path = _require_key(inputs, key)
        _check_gguf(path, f"LoRA ST adapter {path.name}")
    if model_cfg["quant_type"] == "q4_0":
        _check_gguf(model, "LoRA ST source")
        return inputs
    _quantize_q3(Path(request.getfixturevalue("installed_wheel")).resolve(), model, inputs["path"])
    return inputs


@pytest.fixture
def lora_runner(lora_inputs, request, tmp_path_factory):
    """Use the test executable built with the release's OHOS engine."""
    package = request.getfixturevalue("release")
    runner = Path(package["root"]) / "tests/st/lora-st-runner"
    if not runner.is_file():
        pytest.fail(f"LoRA ST runner missing from release package: {runner}")
    with runner.open("rb") as stream:
        head = stream.read(24)
    if len(head) != 24 or head[:4] != b"\x7fELF" or struct.unpack("<H", head[18:20])[0] != 0xB7:
        pytest.fail(f"LoRA ST runner is not an AArch64 ELF binary: {runner}")
    output = tmp_path_factory.mktemp("st_lora_runner") / runner.name
    shutil.copy2(runner, output)
    return output


def _export_lora_package(command, env, output):
    """Export one fresh package through the wheel, preserving the shared log policy."""
    try:
        status = _run_export(command, env)
    except subprocess.TimeoutExpired:
        pytest.fail(f"LoRA export timed out after {EXPORT_TIMEOUT_SECONDS}s", pytrace=False)
    if status != 0 or not output.is_file():
        pytest.fail(f"LoRA export failed for {output.name} (exit={status})", pytrace=False)


def _expand_lora_adapter(source, destination):
    spec = importlib.util.spec_from_file_location("st_lora_adapter_expansion",
                                                  Path(__file__).with_name("prepare_lora_adapters.py"))
    expansion = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(expansion)
    expansion.expand_adapter(source, destination)


def _lora_export_env(wheel):
    """Prepend the installed wheel to PYTHONPATH for the export CLI."""
    pythonpath = os.pathsep.join(filter(None, (str(wheel), os.environ.get("PYTHONPATH", ""))))
    return dict(os.environ, PYTHONPATH=pythonpath)


def _lora_export_commands(model_cfg, base_model, expanded, meta):
    """Describe the task A, task B and base exports in dependency order."""
    return (
        ("task_a", ["--lora", str(_require_key(expanded, "task_a")), "--output-lora-meta", str(meta)]),
        ("task_b", ["--lora", str(_require_key(expanded, "task_b")), "--input-lora-meta", str(meta)]),
        ("base", [
            "--model", str(base_model), "--quant-type", model_cfg["quant_type"],
            "--input-lora-meta", str(meta), "--max-length", str(model_cfg["max_length"]),
            "--chunk-size", str(model_cfg["chunk_size"]), "--keep-artifacts",
        ]),
    )


@pytest.fixture
def lora_packages(lora_inputs, model_cfg, request, tmp_path_factory):
    """Export task A, task B and the full base using their shared layout."""
    request.getfixturevalue("ddk_env")
    wheel = request.getfixturevalue("installed_wheel")
    cli = request.getfixturevalue("export_cli")
    output_dir = tmp_path_factory.mktemp("st_lora_export")
    request.addfinalizer(lambda: shutil.rmtree(output_dir))
    expanded = {}
    for name in ("task_a", "task_b"):
        expanded[name] = output_dir / f"{name}.gguf"
        _expand_lora_adapter(lora_inputs[name], expanded[name])
    packages = {name: output_dir / f"{name}.msl" for name in ("base", "task_a", "task_b")}
    meta = output_dir / "lora_meta.json"
    env = _lora_export_env(wheel)
    for name, options in _lora_export_commands(model_cfg, lora_inputs["path"], expanded, meta):
        command = cli + ["--target", model_cfg["target"]] + options + ["--output", str(packages[name])]
        _PROGRESS_LOGGER.info("[ST] Exporting LoRA %s", name)
        _export_lora_package(command, env, packages[name])
    return packages
