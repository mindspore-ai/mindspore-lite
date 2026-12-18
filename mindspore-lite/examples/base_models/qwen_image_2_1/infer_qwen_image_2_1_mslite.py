#!/usr/bin/env python3
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Qwen-Image-2.1 TP=2 inference on Atlas 300I Duo.

The text tower, DiT and VAE run in two worker processes (one rank per chip,
``provider=ge`` + HCCL AllReduce).  ``--stage text|dit|all`` picks the phase;
the VAE is replicated on both ranks and rank0 writes the PNG.

The NumPy helpers at the top mirror the exporter's, so this script needs neither
PyTorch nor Diffusers at run time.
"""

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import queue
import sys
import time
from pathlib import Path

import numpy as np

import mindspore_lite as mslite

EX = Path(__file__).resolve().parent

DIT_ORDER = ["latents", "text", "key_valid", "timestep", "rope_cos", "rope_sin"]

#: Ops kept in FP32 under ``allow_mix_precision`` (normalisation statistics).
DEFAULT_MIX_LIST = {
    "black-list": {
        "to-add": ["RealDiv", "SquareSumV1", "Square", "Sqrt", "Rsqrt", "ReduceMean", "Pow"]
    }
}


def write_mix_list(work_dir):
    """Write the FP32 op list used by ``allow_mix_precision`` sessions."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    mix = work_dir / "op_fp32.json"
    mix.write_text(json.dumps(DEFAULT_MIX_LIST, indent=4) + "\n", encoding="utf-8")
    return mix


# ---------------------------------------------------------------------------
# Model constants (mirrors transformer/config.json and vae/config.json)
# ---------------------------------------------------------------------------
VAE_SCALE_FACTOR = 16
LATENT_CHANNELS = 64
ROPE_AXES_DIM = (16, 56, 56)
ROPE_THETA = 10000.0
ROPE_POS_RANGE = 8192
ROPE_NEG_RANGE = 1024

#: Scheduler defaults from scheduler/scheduler_config.json
SCHEDULER_DEFAULTS = {
    "base_image_seq_len": 256,
    "max_image_seq_len": 8192,
    "base_shift": 0.5,
    "max_shift": 0.9,
    "shift_terminal": 0.02,
    "num_train_timesteps": 1000,
}

SYSTEM_PROMPT = "Comprehend and analyze the provided prompt."
PROMPT_TEMPLATE_T2I = (
    "<|im_start|>system\n{system}<|im_end|>\n"
    "<|im_start|>user\n{user}<|im_end|>\n"
    "<|im_start|>assistant\n"
)


class ImageShape:
    """Fixed latent grid of a text-to-image request."""

    def __init__(self, height, width, text_seq_len):
        """Record the pixel size and the padded text length of one graph."""
        if height % (VAE_SCALE_FACTOR * 2) or width % (VAE_SCALE_FACTOR * 2):
            raise ValueError(
                f"height/width must be multiples of {VAE_SCALE_FACTOR * 2}, "
                f"got {height}x{width}"
            )
        self.height = int(height)
        self.width = int(width)
        self.text_seq_len = int(text_seq_len)

    @property
    def latent_height(self):
        """Latent grid height (pixels / 16)."""
        return self.height // VAE_SCALE_FACTOR

    @property
    def latent_width(self):
        """Latent grid width (pixels / 16)."""
        return self.width // VAE_SCALE_FACTOR

    @property
    def num_image_tokens(self):
        """Number of joint-sequence image tokens (unpatched latents)."""
        return self.latent_height * self.latent_width

    @property
    def joint_seq_len(self):
        """Length of the joint text + image sequence seen by the transformer."""
        return self.text_seq_len + self.num_image_tokens

    def as_dict(self):
        """Serialise into the export metadata file."""
        return {
            "height": self.height,
            "width": self.width,
            "text_seq_len": self.text_seq_len,
            "latent_height": self.latent_height,
            "latent_width": self.latent_width,
            "num_image_tokens": self.num_image_tokens,
            "joint_seq_len": self.joint_seq_len,
        }


class PromptSpec:
    """Prompt construction constants derived from the tokenizer."""

    def __init__(self, drop_idx, template=None):
        """Record how many leading system tokens the transformer expects to be dropped."""
        self.drop_idx = int(drop_idx)
        self.template = template or PROMPT_TEMPLATE_T2I

    def build(self, prompt):
        """Fill the T2I chat template for a raw user prompt."""
        text = prompt if prompt.strip() else " "
        return self.template.format(system=SYSTEM_PROMPT, user=text)


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------
def _rope_params(index, dim, theta=ROPE_THETA):
    """Return (cos, sin) of ``polar(1, index * theta^(-2i/dim))`` like QwenImage21Rope."""
    inv_freq = 1.0 / np.power(theta, np.arange(0, dim, 2, dtype=np.float32) / float(dim))
    angles = np.outer(index.astype(np.float64), inv_freq.astype(np.float64))
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def _rope_tables(axes_dim=ROPE_AXES_DIM, theta=ROPE_THETA):
    """Precompute the positive and negative frequency tables per axis."""
    pos_index = np.arange(ROPE_POS_RANGE)
    neg_index = -np.arange(1, ROPE_NEG_RANGE + 1)[::-1]
    tables = []
    for dim in axes_dim:
        pos_cos, pos_sin = _rope_params(pos_index, dim, theta)
        neg_cos, neg_sin = _rope_params(neg_index, dim, theta)
        tables.append(
            (
                np.concatenate([pos_cos, neg_cos], axis=0),
                np.concatenate([pos_sin, neg_sin], axis=0),
            )
        )
    return tables


def build_rope_cos_sin(text_len, latent_height, latent_width, text_seq_len,
                       axes_dim=ROPE_AXES_DIM, theta=ROPE_THETA):
    """Build the joint-sequence rotary tables for [text..., image...] token order.

    Text tokens advance a shared position on all three axes; the image block
    freezes the frame axis at the position reached by the text and lays its
    tokens on a height/width grid centred on zero.  This mirrors
    ``QwenImage21Rope.forward`` for a T2I request with no condition images.

    Args:
        text_len: number of real (unpadded) text tokens.
        latent_height: latent grid height.
        latent_width: latent grid width.
        text_seq_len: padded text length used by the exported graph.
        axes_dim: rotary width per (frame, height, width) axis.
        theta: rotary base frequency.

    Returns:
        ``(cos, sin)`` float32 arrays of shape ``(text_seq_len + h * w, sum(axes_dim) // 2)``.
    """
    tables = _rope_tables(tuple(axes_dim), theta)
    height, width = latent_height, latent_width
    total = text_seq_len + height * width

    # Joint order is [real text..., padded text..., image...]; the image block
    # starts on the frame position reached by the real text.
    frame_index = list(range(text_len))
    frame_index.extend([text_len] * (text_seq_len - text_len))
    frame_index.extend([text_len] * (height * width))
    frame_index = np.asarray(frame_index, dtype=np.int64)

    height_index = frame_index.copy()
    width_index = frame_index.copy()
    image_height_index = [
        h for h in range(-(height - height // 2), height // 2) for _ in range(width)
    ]
    image_width_index = [
        w for _ in range(height) for w in range(-(width - width // 2), width // 2)
    ]
    # The image block starts at the padded text length; the frame index it uses
    # is the real text length (position reached by the text stream).
    image_slice = slice(text_seq_len, text_seq_len + height * width)
    height_index[image_slice] = image_height_index
    width_index[image_slice] = image_width_index

    cos = np.concatenate(
        [
            tables[0][0][frame_index],
            tables[1][0][height_index],
            tables[2][0][width_index],
        ],
        axis=-1,
    )
    sin = np.concatenate(
        [
            tables[0][1][frame_index],
            tables[1][1][height_index],
            tables[2][1][width_index],
        ],
        axis=-1,
    )
    assert cos.shape == (total, sum(axes_dim) // 2), cos.shape
    return cos.astype(np.float32), sin.astype(np.float32)


# ---------------------------------------------------------------------------
# Flow matching scheduler (FlowMatchEulerDiscreteScheduler, dynamic shifting)
# ---------------------------------------------------------------------------
def calculate_mu(seq_len, base_image_seq_len=SCHEDULER_DEFAULTS["base_image_seq_len"],
                 max_image_seq_len=SCHEDULER_DEFAULTS["max_image_seq_len"],
                 base_shift=SCHEDULER_DEFAULTS["base_shift"],
                 max_shift=SCHEDULER_DEFAULTS["max_shift"]):
    """Resolution dependent shift (``calculate_shift`` of the pipeline)."""
    m = (max_shift - base_shift) / (max_image_seq_len - base_image_seq_len)
    b = base_shift - m * base_image_seq_len
    return seq_len * m + b


def flow_match_sigmas(num_steps, seq_len, shift_terminal=SCHEDULER_DEFAULTS["shift_terminal"]):
    """Replicate ``FlowMatchEulerDiscreteScheduler.set_timesteps`` for this checkpoint.

    The pipeline passes ``sigmas = linspace(1, 1/steps, steps)``; the scheduler
    applies the exponential dynamic shift for ``seq_len`` and then stretches the
    grid so it terminates at ``shift_terminal``.

    Returns:
        ``(sigmas, timesteps)`` where ``sigmas`` has ``num_steps + 1`` entries
        (terminal 0 appended) and ``timesteps`` has ``num_steps`` entries in [0, 1000].
    """
    sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps).astype(np.float32)
    mu = calculate_mu(seq_len)
    exp_mu = math.exp(mu)
    sigmas = exp_mu / (exp_mu + (1.0 / sigmas - 1.0))
    one_minus = 1.0 - sigmas
    scale = one_minus[-1] / (1.0 - shift_terminal)
    sigmas = 1.0 - one_minus / scale
    timesteps = (sigmas * SCHEDULER_DEFAULTS["num_train_timesteps"]).astype(np.float32)
    sigmas = np.concatenate([sigmas, np.zeros(1, dtype=np.float32)])
    return sigmas, timesteps


def euler_step(latents, model_output, sigma, sigma_next):
    """One flow-matching Euler update, computed in float32 like the scheduler."""
    latents_f32 = latents.astype(np.float32)
    return latents_f32 + float(sigma_next - sigma) * model_output.astype(np.float32)


# ---------------------------------------------------------------------------
# Latents
# ---------------------------------------------------------------------------
def pack_latents(latents):
    """[1, C, 1, H, W] -> [1, H * W, C] (2.1 consumes latents unpatched)."""
    batch, channels, _, height, width = latents.shape
    return latents.reshape(batch, channels, height * width).transpose(0, 2, 1)


def unpack_latents(latents, latent_height, latent_width):
    """[1, H * W, C] -> [1, C, 1, H, W]."""
    batch, _, channels = latents.shape
    return latents.transpose(0, 2, 1).reshape(batch, channels, 1, latent_height, latent_width)


def make_initial_latents(shape, seed, channels=LATENT_CHANNELS):
    """Draw reproducible packed latents with NumPy's PCG64 generator.

    PyTorch and NumPy use different generators, so a shared ``--seed`` does not
    reproduce Diffusers' latents; pass ``--latents-npy`` for exact comparisons.
    """
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(
        (1, channels, 1, shape.latent_height, shape.latent_width),
        dtype=np.float32,
    )
    return pack_latents(noise)


def load_vae_stats(vae_config_path):
    """Read the per-channel latent mean/std that bridge VAE and transformer spaces."""
    with open(vae_config_path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    mean = np.asarray(config["latents_mean"], dtype=np.float32).reshape(1, -1, 1, 1, 1)
    std = np.asarray(config["latents_std"], dtype=np.float32).reshape(1, -1, 1, 1, 1)
    return mean, std


# ---------------------------------------------------------------------------
# Image post-processing
# ---------------------------------------------------------------------------
def image_to_uint8(image):
    """Convert a decoded VAE tensor ([1, C, 1, H, W] or [C, H, W]) to HxWxC uint8.

    The VAE emits 4 channels (RGBA); the pipeline treats them as an RGBA image.
    Values are in [-1, 1] and are denormalised to [0, 1] like VaeImageProcessor.
    """
    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 5:
        array = array[0, :, 0]
    elif array.ndim == 4:
        array = array[0]
    array = np.clip((array + 1.0) / 2.0, 0.0, 1.0)
    array = np.transpose(array, (1, 2, 0))
    return (array * 255.0).round().astype(np.uint8)


def _resolve_mindir(directory, stem):
    """Resolve external-weight and single-file converter output names."""
    candidates = [directory / f"{stem}_graph.mindir", directory / f"{stem}.mindir"]
    chosen = next((path for path in candidates if path.exists()), None)
    if chosen is None:
        names = ", ".join(str(path) for path in candidates)
        raise FileNotFoundError(f"MindIR not found; checked: {names}")
    return chosen


def _np_to_input(tensor_info, array):
    """Cast an array to the exact dtype expected by a MindIR input."""
    dtype_map = {
        mslite.DataType.FLOAT16: np.float16,
        mslite.DataType.FLOAT32: np.float32,
        mslite.DataType.INT32: np.int32,
        mslite.DataType.INT64: np.int64,
        mslite.DataType.BOOL: np.bool_,
    }
    dtype = dtype_map.get(tensor_info.dtype)
    array = np.asarray(array)
    if dtype is not None:
        array = array.astype(dtype)
    # pack/unpack use transposes; MindSpore Lite rejects non C-contiguous buffers.
    return np.ascontiguousarray(array)


def _run_model(model, feed_dict, preferred_order):
    """Match model inputs by name, with export order as a compatibility fallback."""
    inputs = model.get_inputs()
    if all(getattr(item, "name", None) in feed_dict for item in inputs):
        arrays = [feed_dict[item.name] for item in inputs]
    else:
        arrays = [feed_dict[name] for name in preferred_order]
    tensors = [mslite.Tensor(_np_to_input(info, array)) for info, array in zip(inputs, arrays)]
    return [output.get_data_to_numpy() for output in model.predict(tensors)]


def _load_export_meta(mindir_dir):
    """Read the shapes recorded by the export script."""
    path = Path(mindir_dir) / "export_meta.json"
    if not path.is_file():
        parent = Path(mindir_dir).parent / "export_meta.json"
        if not parent.is_file():
            raise FileNotFoundError(f"export_meta.json not found next to {mindir_dir}")
        path = parent
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_rank_table(device_ids, run_dir):
    """Write the single-server HCCL rank table for the TP pair."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    devs = ",".join(f'{{"device_id":"{d}","rank_id":"{i}"}}'
                    for i, d in enumerate(device_ids))
    table = ('{"version":"1.0","server_count":"1","server_list":['
             '{"server_id":"127.0.0.1","device":[' + devs + '],'
             '"host_nic_ip":"reserve"}],"status":"completed"}')
    path = run_dir / "rank_table.json"
    path.write_text(table)
    return str(path)


def write_rank_config(run_dir, rank, table, mix_list=None,
                      precision="allow_mix_precision"):
    """Per-rank GE config (HCCL world + precision mode) for one stage."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    # No ``model_cache_mode=mem_opt`` here: with a graph compiler cache dir set
    # it makes the runtime build a dummy GE graph first, which the HCCL world
    # does not survive (the first collective then waits forever).
    lines = [
        "[ascend_context]",
        f"rank_table_file={table}",
        "plugin_custom_ops=All",
    ]
    if mix_list is not None and precision == "allow_mix_precision":
        lines.append(f"mixprecision_list_path={Path(mix_list).resolve()}")
    lines += [
        "",
        "[ge_session_options]",
        "ge.constLifecycle=session",
        "ge.exec.atomicCleanPolicy=1",
        "ge.event=notify",
        "ge.exec.staticMemoryPolicy=2",
        # 2 = external weights shared through the GE graph cache; this is the
        # setting the other TP examples use (1 deadlocks on the first predict).
        "ge.externalWeight=2",
    ]
    lines.append(f"ge.exec.precision_mode={precision}")
    cache_dir = run_dir / f"ge_cache_{rank}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    lines.append(f"ge.graph_compiler_cache_dir={cache_dir}")
    path = run_dir / f"config_rank{rank}.ini"
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _cos(a, b):
    """Cosine similarity between two float arrays."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _make_context(device_id, rank, provider="ge"):
    """Ascend runtime context bound to one rank of the HCCL world.

    HCCL reads ``RANK_TABLE_FILE`` / ``RANK_ID`` / ``RANK_SIZE`` from the
    environment in addition to ``ctx.ascend.rank_id`` (the other TP examples on
    this box set both; without the env vars the collective never pairs up).
    """
    os.environ["RANK_ID"] = str(int(rank))
    os.environ["RANK_SIZE"] = "2"
    context = mslite.Context()
    context.target = ["ascend"]
    context.ascend.device_id = int(device_id)
    context.ascend.rank_id = int(rank)
    context.ascend.provider = provider
    return context


def _build_with_context(mindir, context, config):
    """Build one MindIR and report the wall time."""
    model = mslite.Model()
    start = time.perf_counter()
    if config is None:
        model.build_from_file(str(mindir), mslite.ModelType.MINDIR, context)
    else:
        model.build_from_file(str(mindir), mslite.ModelType.MINDIR, context,
                              config_path=str(config))
    return model, (time.perf_counter() - start) * 1000.0


# ---------------------------------------------------------------------------
# worker bodies
# ---------------------------------------------------------------------------
def text_worker(rank, device_id, args, table, payload_in, payload_out, barrier):
    """Run the sharded text tower once and return this rank's hidden states."""
    cfg = write_rank_config(args.work_dir / "text", rank, table,
                            mix_list=args.mix_list, precision=args.text_precision)
    ctx = _make_context(device_id, rank)
    mindir = _resolve_mindir(Path(args.mindir_dir), f"qwen_image_2_1_text_encoder_rank{rank}")
    model, build_ms = _build_with_context(mindir, ctx, cfg)
    ids, mask = payload_in.get()
    barrier.wait()
    start = time.perf_counter()
    hidden = _run_model(model, {"input_ids": ids, "attention_mask": mask},
                        ["input_ids", "attention_mask"])[0]
    elapsed = (time.perf_counter() - start) * 1000.0
    payload_out.put((rank, build_ms, elapsed, np.asarray(hidden, dtype=np.float32)))
    barrier.wait()
    del model
    gc.collect()


def dit_worker(rank, device_id, args, table, payload_in, payload_out, barrier, xfer):
    """Run the sharded denoiser loop; rank0 decodes the image at the end."""
    cfg = write_rank_config(args.work_dir / "dit", rank, table,
                            mix_list=args.mix_list, precision=args.dit_precision)
    ctx = _make_context(device_id, rank)
    mindir = _resolve_mindir(Path(args.mindir_dir), f"qwen_image_2_1_transformer_rank{rank}")
    print(f"[dit] rank{rank} building {mindir.name} on device {device_id} (config {cfg})",
          flush=True)
    model, build_ms = _build_with_context(mindir, ctx, cfg)
    print(f"[dit] rank{rank} build: {build_ms:.1f} ms", flush=True)
    payload = payload_in.get()

    latents = payload["latents"]
    text_buffer = payload["text"]
    key_valid = payload["key_valid"]
    cos_tab = payload["rope_cos"]
    sin_tab = payload["rope_sin"]
    timesteps = payload["timesteps"]
    sigmas = payload["sigmas"]
    num_image_tokens = int(payload["num_image_tokens"])

    def step(net, index, state):
        feed = {
            "latents": state,
            "text": text_buffer,
            "key_valid": key_valid,
            "timestep": np.array([timesteps[index] / 1000.0], dtype=np.float32),
            "rope_cos": cos_tab,
            "rope_sin": sin_tab,
        }
        start = time.perf_counter()
        prediction = _run_model(net, feed, DIT_ORDER)[0]
        return prediction, (time.perf_counter() - start) * 1000.0

    barrier.wait()
    print(f"[dit] rank{rank} barrier passed, warmup predict", flush=True)
    warm_pred, warm_ms = step(model, 0, latents)
    print(f"[dit] rank{rank} warmup done", flush=True)
    if rank == 0:
        print(f"[dit] warmup step: {warm_ms:.1f} ms")
    del warm_pred
    barrier.wait()

    times = []
    first = None
    for index in range(len(timesteps)):
        prediction, step_ms = step(model, index, latents)
        if rank == 0:
            times.append(step_ms)
            print(f"[dit] step {index + 1:02d}/{len(timesteps)}: {step_ms:.1f} ms", flush=True)
        pred = np.asarray(prediction[:, -num_image_tokens:], dtype=np.float32)
        if first is None:
            first = pred.copy()
        if rank == 0:
            # Dedicated queue: ``payload_out`` is also read by the parent.
            xfer.put(pred)
        else:
            pred = xfer.get()
        latents = euler_step(latents, pred, sigmas[index], sigmas[index + 1])
        del prediction, pred
        barrier.wait()

    payload_out.put(("first", first))

    if rank == 0:
        stable = sorted(times[1:]) or times
        print(f"[dit] per-step min {min(times):.1f} ms, median {stable[len(stable) // 2]:.1f} ms")

    # Every module runs on both ranks: the VAE is a convolutional decoder whose
    # channel split would need an AllGather per layer, so both ranks carry a
    # full copy and decode the same latent (rank0 writes the PNG).
    vae = _resolve_mindir(Path(args.mindir_dir), "qwen_image_2_1_vae_decoder")
    vae_ctx = _make_context(device_id, rank)
    vae_model, vae_build = _build_with_context(vae, vae_ctx, args.vae_config)
    meta = _load_export_meta(Path(args.mindir_dir))
    shape = meta["shape"]
    unpacked = unpack_latents(latents, shape["latent_height"], shape["latent_width"])
    mean, std = load_vae_stats(Path(args.model_dir) / "vae" / "config.json")
    unpacked = unpacked * std + mean
    start = time.perf_counter()
    image = _run_model(vae_model, {"latents": unpacked}, ["latents"])[0]
    vae_ms = (time.perf_counter() - start) * 1000.0
    print(f"[vae] rank{rank} build {vae_build:.1f} ms, decode {vae_ms:.1f} ms", flush=True)
    if rank == 0:
        pixels = image_to_uint8(image)
        from PIL import Image  # local import: worker keeps startup light
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels).save(out)
        print(f"[vae] saved {out}")
    del vae_model, image
    gc.collect()
    barrier.wait()
    del model
    gc.collect()


def _spawn(stage, worker, args, table, feeds, devices):
    """Spawn one worker per rank for ``stage`` and collect its return value.

    Waits with a short poll so a worker that dies early (bad mindir, device
    error, OOM) is reported immediately with its exit code instead of blocking
    until ``--timeout``.
    """
    nproc = len(devices)
    ctx_mp = mp.get_context("spawn")
    barrier = ctx_mp.Barrier(nproc)
    in_q = ctx_mp.Queue()
    out_q = ctx_mp.Queue()
    # One payload per rank: a Queue item is consumed by a single get().
    for payload in feeds:
        for _ in range(nproc):
            in_q.put(payload)
    # The DiT ranks exchange the per-step prediction through a dedicated queue.
    xfer = (ctx_mp.Queue(),) if stage == "dit" else ()
    procs = [ctx_mp.Process(target=worker, args=(rank, devices[rank], args, table,
                                                 in_q, out_q, barrier) + xfer)
             for rank in range(nproc)]
    for proc in procs:
        proc.start()
    results = []
    deadline = time.monotonic() + args.timeout
    while len(results) < nproc:
        try:
            results.append(out_q.get(timeout=1.0))
            continue
        except queue.Empty:
            pass
        # A worker that already finished cleanly may still have its payload in
        # flight, so only a non-zero exit code counts as a failure.
        dead = [f"rank{index} (exitcode {proc.exitcode})"
                for index, proc in enumerate(procs)
                if not proc.is_alive() and proc.exitcode not in (0, None)]
        if dead:
            for proc in procs:
                proc.join(timeout=5.0)
            raise SystemExit(f"[{stage}] worker died before reporting: {', '.join(dead)}")
        if time.monotonic() > deadline:
            raise SystemExit(f"[{stage}] timed out after {args.timeout:.0f}s waiting for "
                             f"{nproc - len(results)} of {nproc} ranks")
    for proc in procs:
        proc.join()
    return results


# ---------------------------------------------------------------------------
# host-side plumbing
# ---------------------------------------------------------------------------
def _text_seq_len(meta):
    """Padded text length the **DiT** graph was exported with (joint-sequence budget)."""
    return int(meta["shape"]["text_seq_len"])


def _text_graph_len(meta):
    """Sequence length the **text tower** graph was exported with.

    The two are allowed to differ: the delivered text tower keeps the proven
    512-token graph (a 128-token re-export measurably degrades the embeddings)
    while the DiT runs with a 128-token joint-sequence budget and simply
    receives the (≤128) real tokens.
    """
    return int(meta.get("text_encoder", {}).get("seq_len", _text_seq_len(meta)))


def _tokenize(args, meta):
    """Tokenize the chat-templated prompt with left padding."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(Path(args.model_dir) / "processor"))
    spec = PromptSpec(int(meta["drop_idx"]), meta["template"])
    encoded = tokenizer([spec.build(args.prompt)], padding="max_length",
                        max_length=_text_graph_len(meta), truncation=True,
                        padding_side="left", return_tensors="np")
    return (np.asarray(encoded["input_ids"], dtype=np.int64),
            np.asarray(encoded["attention_mask"], dtype=np.int64))


def _build_dit_payload(args, meta, embeds, latents):
    """Assemble the per-step feed tensors shared by both ranks."""
    shape = meta["shape"]
    text_len = int(embeds.shape[0])
    joint = int(shape["joint_seq_len"])
    num_image_tokens = int(shape["num_image_tokens"])
    text_seq = _text_seq_len(meta)
    if text_len > text_seq:
        raise SystemExit(
            f"prompt needs {text_len} text tokens but the DiT graph only accepts "
            f"{text_seq}: shorten the prompt or re-export the DiT with a larger "
            f"--text-seq-len")
    key_valid = np.zeros((1, joint), dtype=np.float32)
    key_valid[0, :text_len] = 1.0
    key_valid[0, text_seq:] = 1.0
    text_buffer = np.zeros((1, text_seq, embeds.shape[-1]), dtype=np.float32)
    text_buffer[0, :text_len] = embeds
    cos_tab, sin_tab = build_rope_cos_sin(
        text_len=text_len,
        latent_height=int(shape["latent_height"]),
        latent_width=int(shape["latent_width"]),
        text_seq_len=text_seq,
        axes_dim=tuple(meta["transformer"].get("axes_dim", (16, 56, 56))),
    )
    sigmas, timesteps = flow_match_sigmas(args.num_inference_steps, num_image_tokens)
    return {
        "latents": latents,
        "text": text_buffer,
        "key_valid": key_valid,
        "rope_cos": cos_tab,
        "rope_sin": sin_tab,
        "sigmas": sigmas,
        "timesteps": timesteps,
        "num_image_tokens": num_image_tokens,
        "text_len": text_len,
    }


def tp_main(args):
    """Run the requested stages."""
    args.mix_list = write_mix_list(Path(args.work_dir) / "cfg")
    # Must be in the environment before HCCL initialises in the workers.
    os.environ["HCCL_NPU_SOCKET_PORT_RANGE"] = args.hccl_port_range
    devices = [int(item) for item in args.device_ids.split(",")]
    if len(devices) != 2:
        raise SystemExit("--device-ids needs exactly two chips for TP=2")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.vae_config is None:
        # The convert stage drops the VAE's GE runtime config (force_fp16) into
        # <mindir-dir>/configs; without it the decoder builds with default
        # precision and the image washes out.
        default_cfg = Path(args.mindir_dir) / "configs" / "vae_runtime.config"
        if default_cfg.is_file():
            args.vae_config = default_cfg
    meta = _load_export_meta(Path(args.mindir_dir))
    table = write_rank_table(devices, args.work_dir)
    os.environ["RANK_TABLE_FILE"] = table

    embeds = None
    if args.text_embeds_npy is not None:
        embeds = np.load(args.text_embeds_npy).astype(np.float32)
        if embeds.ndim == 3:
            embeds = embeds[0]
        print(f"[text] reused embeddings from {args.text_embeds_npy} ({embeds.shape[0]} tokens)")

    if args.stage in ("all", "text") and embeds is None:
        ids, mask = _tokenize(args, meta)
        print(f"[text] prompt tokens used: {int(mask.sum())}")
        results = _spawn("text", text_worker, args, table, [(ids, mask)], devices)
        results.sort(key=lambda item: item[0])
        for rank, build_ms, elapsed, _ in results:
            print(f"[text] rank{rank}: build {build_ms:.1f} ms, run {elapsed:.1f} ms")
        hidden0 = results[0][3]
        hidden1 = results[1][3]
        print(f"[text] rank0 vs rank1 cosine: {_cos(hidden0, hidden1):.8f}")
        text_len = int(mask[0].sum())
        embeds = hidden0[0, _text_graph_len(meta) - text_len:]
        embeds = embeds[int(meta["drop_idx"]):]
        print(f"[text] kept {embeds.shape[0]} prompt tokens")
        if args.save_embeds is not None:
            args.save_embeds.parent.mkdir(parents=True, exist_ok=True)
            np.save(args.save_embeds, embeds[None].astype(np.float32))
        del results, hidden0, hidden1
        gc.collect()

    if args.stage == "text":
        return

    if embeds is None:
        raise SystemExit("no prompt embeddings: pass --text-embeds-npy or run the text stage")

    shape = meta["shape"]
    latents = make_initial_latents(
        ImageShape(int(shape["height"]), int(shape["width"]), _text_seq_len(meta)),
        args.seed, LATENT_CHANNELS)

    payload = _build_dit_payload(args, meta, embeds, latents)
    print(f"[dit] text tokens {payload['text_len']}, steps {args.num_inference_steps}, "
          f"pfa_precise={meta.get('pfa_precise')}")
    total_start = time.perf_counter()
    results = _spawn("dit", dit_worker, args, table, [payload], devices)
    total = (time.perf_counter() - total_start) * 1000.0
    firsts = [item[1] for item in results if item[0] == "first"]
    if len(firsts) == 2:
        print(f"[dit] rank0 vs rank1 first-step cosine: {_cos(firsts[0], firsts[1]):.8f}")
    print(f"[dit] total wall time: {total / 1000.0:.2f} s")


# ===========================================================================
# Command line
# ===========================================================================
def _parse_args():
    """Command line options for the TP=2 pipeline."""
    parser = argparse.ArgumentParser(
        description="Qwen-Image-2.1 MindSpore Lite inference (TP=2)")
    parser.add_argument("--mindir-dir", required=True,
                        help="MindIR directory (per-rank files)")
    parser.add_argument("--model-dir", required=True, help="local Qwen-Image-2.1 directory")
    parser.add_argument("--prompt", default="A neon shop sign that reads \"QWEN IMAGE 2.1\", "
                                             "rainy night, reflections on wet pavement")
    parser.add_argument("--output", default=str(EX / "qwen_image_2_1_output.png"))
    parser.add_argument("--device-ids", default="0,1", help="two chip ids, one rank per chip")
    parser.add_argument("--stage", default="all", choices=["all", "text", "dit"],
                        help="run the text tower, the DiT loop, or both")
    parser.add_argument("--text-precision", default="allow_mix_precision",
                        choices=["force_fp32", "allow_mix_precision", "force_fp16"],
                        help="GE precision for the text tower; keep "
                             "allow_mix_precision (the fp16 graph's native mode) -- "
                             "force_fp32 measurably degrades the embeddings")
    parser.add_argument("--dit-precision", default="allow_mix_precision",
                        choices=["force_fp32", "allow_mix_precision", "force_fp16"],
                        help="GE precision for the DiT")
    parser.add_argument("--hccl-port-range", default="21500-21600",
                        help="HCCL socket port range handed to the workers")
    parser.add_argument("--work-dir", type=Path, default=EX / "tp2_work",
                        help="GE cache and per-rank configs (reused between runs)")
    parser.add_argument("--vae-config", type=Path, default=None,
                        help="GE runtime config for the VAE; defaults to "
                             "<mindir-dir>/configs/vae_runtime.config when present")
    parser.add_argument("--timeout", type=float, default=7200.0,
                        help="seconds to wait for the worker processes")
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--text-embeds-npy", type=Path, default=None,
                        help="reuse prompt embeddings (skips the text stage)")
    parser.add_argument("--save-embeds", type=Path, default=None,
                        help="dump the text-stage embeddings for --stage dit")
    return parser.parse_args()


def main():
    """Run the requested stages on the TP=2 pipeline."""
    args = _parse_args()
    tp_main(args)


if __name__ == "__main__":
    sys.exit(main())
