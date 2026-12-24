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
"""Accuracy and performance tests for the Qwen3.5-9B LiteBoost adapter.

One module covers both halves of the suite; ``--mode`` picks which half runs so
the two never pay for the same checkpoint load back to back:

    pytest test_qwen3_5_9b.py --mode accuracy   # end-to-end logits
    pytest test_qwen3_5_9b.py --mode perf       # 128..2048 prefill/decode sweep
    pytest test_qwen3_5_9b.py --mode all        # default; runs both

Accuracy:
* ``test_text_logits_match_reference`` (L0, 1P, ``--opts 1p``) and
  ``test_text_logits_match_reference_parallel`` (TP-2 / CP-2; L1 marker
  deferred to the next PR) — the boosted
  pooled prefill plus a greedy decode of the length the fixture records,
  against the pre-LiteBoost baseline in ``accuracy_reference.npz``: logits of
  the untouched checkpoint in float32 on the host, at four positions of a fixed
  64-token prompt, a top-1 id for every position, and the greedy sequence the
  decode graph has to reproduce. The fixture is generated offline by
  ``accuracy_runner.py --mode reference`` (see its docstring), which runs the
  unmodified torch pipeline in float32 on the host. The strict top-1 check
  applies only where the reference's top1-top2 margin is at least
  ``DECISIVE_MARGIN``; near ties may flip under bf16 rounding, and demanding
  them would turn benign noise into a failure. The
  decode comparison is free-running, so it stops at the first divergent token
  and judges that step by the reference margin the same way. The test itself
  only runs the fused path, so a plain Python baseline never has to load the
  checkpoint. ``--reference`` can point at a fixture generated from another
  prompt; the pooled bucket then follows the prompt length stored there.

Image:
* ``test_image_logits_match_reference`` (1P / TP-2 / CP-2; L1 marker deferred
  to the next PR) — the same
  comparison for one image request, judged against the ``image_*`` keys of the
  same fixture: prefill logits of the unmodified checkpoint at four prompt
  positions, and its greedy decode sequence. That baseline is bf16 on the
  NPU, not float32 on the host, because the vision tower's bf16 rounding alone
  moves an image-token position to cosine 0.66 against float32 (see
  ``accuracy_runner.py``). The fixture stores the vision tower's output as
  float32 and both sides splice it in, so the tower runs exactly once, offline:
  neither the processor nor a vision-weights change can move the case, and
  the case holds when a newer transformers release processes pixels
  differently. LiteBoost does not optimize the tower, so there is nothing
  about it to judge.

Coverage:
* ``test_text_logits_match_reference`` selects the ``1p`` preset (``mid`` plus
  ``fuse_ffn``), so the L0 case covers the coarse-grained ``fuse_ffn`` path;
  the deployment presets (``mid``) cover the rest.

Parallel shapes are pinned per case (an indirect ``parallel_config``
parameter), not taken from ``--tp``: the L0 text case always runs 1P, and the
planned L1 cases enumerate the implemented matrix, so CI's two levels need no
per-shape invocation and a global ``--tp`` cannot leak into a pinned case.
Only the performance cases follow ``--tp`` / ``--parallel-mode``.

Performance:
* one torchrun run of the shipped benchmark sweeps every prefill bucket and
  every image resolution, and prints the numbers it measured; the per-shape
  case only checks that the benchmark reported a complete measurement. Latency
  thresholds are not applied here -- the job that owns the hardware decides
  what is fast enough and caps it itself.

The end-to-end and performance cases need a checkpoint plus NPUs, given through
``--model-dir`` / ``--tp`` (or ``LITEBOOST_MODEL_ROOT/<model>/weights`` for the
checkpoint); without them they fail, unless a hand-run passes
``--allow-input-skip`` (see ``liteboost_ci.py``).
"""
import functools
import json
import os
import tempfile
from typing import NamedTuple

import numpy as np
import pytest

from liteboost_ci import run_torchrun
from liteboost_ci_runtime import console_logger, log_latency

logger = console_logger(__name__)

_HERE = os.path.dirname(os.path.abspath(__file__))
ACCURACY_RUNNER = os.path.join(_HERE, "accuracy_runner.py")
PERF_RUNNER = os.path.join(_HERE, "perf_runner.py")

E2E_COSINE_MIN = 0.99
E2E_TOP1_AGREEMENT_MIN = 0.90
# A sampled position whose float32 top1-top2 margin is at least this large is a
# real decision: the bf16 rounding difference observed on this stack (<= 0.5 in
# logit space at the sampled positions) cannot flip it. Positions below the bar
# are near ties and are excluded from the strict comparison, otherwise a benign
# rounding change would be reported as a regression.
DECISIVE_MARGIN = 1.0

SHAPES = (128, 256, 512, 1024, 2048)
IMAGE_SIZES = (256, 512, 1024)
# The benchmark's default decode budget. The perf fixture pins it so a runner
# default change cannot silently shrink what was measured; the accuracy cases
# take their budget from the reference instead, so a fixture generated with
# another ``--max-new-tokens`` still lines up.
MAX_NEW_TOKENS = 32
DECODE_SPREAD_MAX = 1.5


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.reshape(-1).astype(np.float64)
    b64 = b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(a64) * np.linalg.norm(b64)
    if denom == 0:
        return 1.0 if np.linalg.norm(a64) == np.linalg.norm(b64) else 0.0
    return float(np.dot(a64, b64) / denom)


def _top_margins(logits):
    """Reference top1-top2 margin at every sampled position."""
    sorted_logits = np.sort(logits, axis=1)[:, ::-1]
    return sorted_logits[:, 0] - sorted_logits[:, 1]


def _judge_logits(label, reference, fused):
    """Compare one boosted run against the fixture and log the numbers."""
    positions = reference.positions
    assert fused.logits.shape == reference.logits.shape, (
        f"{label}: fused logits {fused.logits.shape} do not match the reference "
        f"layout {reference.logits.shape}")
    assert fused.top1.shape == reference.top1.shape, (
        f"{label}: fused top-1 {fused.top1.shape} does not match the reference "
        f"layout {reference.top1.shape}")
    cosines = [_cosine(fused.logits[index], reference.logits[index])
               for index in range(reference.logits.shape[0])]
    cos = float(np.mean(cosines))
    margins = _top_margins(reference.logits)
    decisive = margins >= DECISIVE_MARGIN
    sampled_top1 = fused.top1[positions]
    reference_sampled_top1 = reference.top1[positions]
    sampled_agreement = int((sampled_top1 == reference_sampled_top1).sum())
    decisive_agreement = int((sampled_top1[decisive]
                              == reference_sampled_top1[decisive]).sum())
    agreement = float((fused.top1 == reference.top1).mean())
    logger.info(
        "%s logits vs pre-LiteBoost reference at positions %s: cosine=%.6f "
        "(per position %s), sampled top-1=%d/%d, decisive top-1=%d/%d "
        "(margins %s), all-position top-1 agreement=%.4f",
        label, positions.tolist(), cos,
        [round(value, 6) for value in cosines],
        sampled_agreement, len(positions),
        decisive_agreement, int(decisive.sum()),
        [round(float(value), 3) for value in margins], agreement)
    assert cos >= E2E_COSINE_MIN
    # Sampled positions decide the next token, but only the decisive ones can
    # be required to agree: a near tie below DECISIVE_MARGIN may flip under
    # bf16 rounding without any regression. The rest of the prompt keeps a
    # loose bound for the same reason.
    assert decisive_agreement == int(decisive.sum())
    assert agreement >= E2E_TOP1_AGREEMENT_MIN


def _judge_decode(label, reference_tokens, reference_margins, fused_tokens):
    """Compare the whole free-running greedy sequence token by token.

    Free-running greedy has no way back: once a token differs, the two runs
    condition on different histories and every later step is incomparable, so
    the comparison stops at the first divergence.  The step that decided it is
    judged like a sampled position -- below ``DECISIVE_MARGIN`` the reference
    was a near tie and bf16 rounding may legitimately break it, so the case
    passes with a note; a decisive flip fails.

    The budget comes from the fixture, not from a constant here: the fused run
    is asked for exactly the steps the reference recorded, so a fixture made
    with another ``--max-new-tokens`` stays comparable.
    """
    reference_tokens = reference_tokens.astype(np.int64)
    fused_tokens = fused_tokens.astype(np.int64)
    assert fused_tokens.shape == reference_tokens.shape, (
        f"{label}: boosted decode produced {fused_tokens.shape} tokens, the "
        f"reference {reference_tokens.shape}")
    mismatch = np.flatnonzero(fused_tokens != reference_tokens)
    if mismatch.size == 0:
        logger.info("%s decode vs reference: %d/%d tokens identical",
                    label, reference_tokens.size, reference_tokens.size)
        return
    step = int(mismatch[0])
    margin = float(reference_margins[step])
    logger.info(
        "%s decode vs reference: %d/%d tokens identical, divergence at step "
        "%d (reference %d, boosted %d, reference margin %.3f); later steps "
        "are incomparable and not judged",
        label, step, reference_tokens.size, step,
        int(reference_tokens[step]), int(fused_tokens[step]), margin)
    assert margin < DECISIVE_MARGIN, (
        f"{label}: decode diverges at step {step} on a decisive token "
        f"(reference {int(reference_tokens[step])}, boosted "
        f"{int(fused_tokens[step])}, margin {margin:.3f} >= {DECISIVE_MARGIN})")


class Reference(NamedTuple):
    """One fixture half: sampled positions, logits, top-1 ids and decode."""

    positions: np.ndarray
    logits: np.ndarray
    top1: np.ndarray
    tokens: np.ndarray
    margins: np.ndarray


def _read_reference(path, prefix):
    """Load one request kind out of the fixture: keys are ``prefix``-stripped."""
    with np.load(path) as ref:
        for key in (f"{prefix}positions", f"{prefix}logits",
                    f"{prefix}top1", f"{prefix}decode_tokens",
                    f"{prefix}decode_margins"):
            if key not in ref.files:
                pytest.fail(
                    f"{path} has no {key}; regenerate it with "
                    f"accuracy_runner.py --mode reference", pytrace=False)
        return Reference(ref[f"{prefix}positions"].astype(np.int64),
                         ref[f"{prefix}logits"].astype(np.float32),
                         ref[f"{prefix}top1"].astype(np.int64),
                         ref[f"{prefix}decode_tokens"].astype(np.int64),
                         ref[f"{prefix}decode_margins"].astype(np.float32))


class FusedRun(NamedTuple):
    """One boosted run: sampled logits, per-position top-1, decode ids, timing."""

    logits: np.ndarray
    top1: np.ndarray
    tokens: np.ndarray
    prefill_seconds: float
    decode_seconds: float


def _read_fused(path):
    """Load the boosted run's logits, top-1 ids, greedy decode ids and timing."""
    with np.load(path) as fused_data:
        return FusedRun(fused_data["logits"].astype(np.float32),
                        fused_data["top1"].astype(np.int64),
                        fused_data["decode_tokens"].astype(np.int64),
                        float(fused_data["prefill_seconds"]),
                        float(fused_data["decode_seconds"]))


def _prompt_bucket(reference_path, key):
    """Return the prompt length and the smallest pooled bucket that holds it.

    The fused runner captures the same five buckets and picks one the same way;
    the case reports both so a log says which graph produced the numbers. The
    length comes from the fixture, so a longer ``--text-file`` reference works
    without touching the case.
    """
    with np.load(reference_path) as ref:
        prompt_len = int(ref[key].shape[-1])
    bucket = next((size for size in SHAPES if size >= prompt_len), None)
    assert bucket is not None, (
        f"prompt is {prompt_len} tokens, larger than the biggest bucket "
        f"{SHAPES[-1]}")
    return prompt_len, bucket


def _shape_label(reference_path, key):
    """Describe the prompt length and bucket for a case's output lines."""
    prompt_len, bucket = _prompt_bucket(reference_path, key)
    return f"{prompt_len} tokens, bucket {bucket}"


def _log_timing(label, input_tokens, fused):
    """Log the post-warmup prefill + decode latency of the run just judged."""
    log_latency(logger, label,
                (fused.prefill_seconds + fused.decode_seconds) * 1000.0,
                input_tokens=input_tokens,
                decode_tokens=int(fused.tokens.size))


def _judge_text(model_dir, parallel_size, parallel_mode, reference_path,
                tmp_path, opts=None):
    """Run the text request once and judge it against the fixture.

    ``opts`` selects an optimization preset; the runner defaults to ``mid``,
    while L0 passes ``1p`` explicitly to cover ``fuse_ffn``.
    """
    reference = _read_reference(reference_path, "")
    fused_path = str(tmp_path / "fused.npz")
    args = ["--model-dir", model_dir, "--mode", "fused",
            "--input-ids", reference_path, "--out", fused_path,
            "--parallel-mode", parallel_mode,
            "--max-new-tokens", str(reference.tokens.size)]
    if opts is not None:
        args += ["--opts", opts]
    run_torchrun(ACCURACY_RUNNER, args, parallel_size)
    fused = _read_fused(fused_path)
    label = f"End-to-end ({_shape_label(reference_path, 'input_ids')})"
    _judge_logits(label, reference, fused)
    _judge_decode(label, reference.tokens, reference.margins, fused.tokens)
    prompt_len, _ = _prompt_bucket(reference_path, "input_ids")
    _log_timing(f"qwen3_5_9b {parallel_mode}@{parallel_size} text",
                prompt_len, fused)


def _judge_image(model_dir, parallel_size, parallel_mode, reference_path,
                 tmp_path):
    """Run the image request once and judge it against the fixture half."""
    reference = _read_reference(reference_path, "image_")
    fused_path = str(tmp_path / "fused_image.npz")
    # The reference stays unsharded whatever the run does: the case measures
    # the fused path, not a different baseline per layout.
    run_torchrun(ACCURACY_RUNNER,
                 ["--model-dir", model_dir, "--mode", "fused", "--kind", "image",
                  "--input-ids", reference_path, "--out", fused_path,
                  "--parallel-mode", parallel_mode,
                  "--max-new-tokens", str(reference.tokens.size)],
                 parallel_size)
    fused = _read_fused(fused_path)
    label = f"Image ({_shape_label(reference_path, 'image_input_ids')})"
    _judge_logits(label, reference, fused)
    _judge_decode(label, reference.tokens, reference.margins, fused.tokens)
    prompt_len, _ = _prompt_bucket(reference_path, "image_input_ids")
    _log_timing(f"qwen3_5_9b {parallel_mode}@{parallel_size} image",
                prompt_len, fused)


@pytest.mark.L0
@pytest.mark.ascend_a2
@pytest.mark.accuracy
@pytest.mark.parametrize("parallel_config", [(1, "tp")], indirect=True,
                         ids=["1p"])
def test_text_logits_match_reference(model_dir, parallel_size, parallel_mode,
                                     reference_path, tmp_path):
    """Boosted 1P pooled prefill + greedy decode match the baseline."""
    _judge_text(model_dir, parallel_size, parallel_mode, reference_path,
                tmp_path, opts="1p")


@pytest.mark.ascend_a2
@pytest.mark.accuracy
@pytest.mark.parametrize("parallel_config", [(2, "tp"), (2, "cp")],
                         indirect=True, ids=["tp2", "cp2"])
def test_text_logits_match_reference_parallel(model_dir, parallel_size,
                                              parallel_mode, reference_path,
                                              tmp_path):
    """Boosted TP-2 / CP-2 text request matches the baseline."""
    _judge_text(model_dir, parallel_size, parallel_mode, reference_path,
                tmp_path)


@pytest.mark.ascend_a2
@pytest.mark.accuracy
@pytest.mark.parametrize("parallel_config", [(1, "tp"), (2, "tp"), (2, "cp")],
                         indirect=True, ids=["1p", "tp2", "cp2"])
def test_image_logits_match_reference(model_dir, parallel_size, parallel_mode,
                                      reference_path, tmp_path):
    """Boosted image request matches the pre-LiteBoost bf16 baseline."""
    _judge_image(model_dir, parallel_size, parallel_mode, reference_path,
                 tmp_path)


@functools.cache
def _perf_report(model_dir, parallel_size, parallel_mode):
    """Run the benchmark once and return ``{prefill_tokens: row}`` plus startup."""
    out = os.path.join(tempfile.mkdtemp(prefix="qwen3_5_9b_perf_"), "perf.json")
    run_torchrun(
        PERF_RUNNER,
        ["--model-dir", model_dir, "--kind", "both",
         "--lengths", ",".join(str(size) for size in SHAPES),
         "--max-new-tokens", str(MAX_NEW_TOKENS),
         "--parallel-mode", parallel_mode,
         "--json-out", out],
        parallel_size,
        deterministic=False,
    )
    with open(out, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    rows = {row["prefill_tokens"]: row for row in payload["results"]}
    missing = [size for size in SHAPES if size not in rows]
    assert not missing, f"benchmark did not report shapes {missing}"
    image_rows = {row["image_size"]: row for row in payload["image_results"]}
    missing_images = [size for size in IMAGE_SIZES if size not in image_rows]
    assert not missing_images, f"benchmark did not report images {missing_images}"
    return {"rows": rows, "image_rows": image_rows, "startup": payload["startup"],
            "parallel_mode": payload.get("parallel_mode", "tp")}


@pytest.mark.ascend_a2
@pytest.mark.perf
@pytest.mark.parametrize("shape", SHAPES)
def test_prefill_decode_latency(model_dir, parallel_size, parallel_mode, shape):
    """Report each bucket's measured prefill and decode latency.

    No latency threshold is applied: the numbers are the deliverable, and the
    job that owns the hardware compares them with the documented baseline and
    caps them itself.
    """
    row = _perf_report(model_dir, parallel_size, parallel_mode)["rows"][shape]
    logger.info("prefill %d: %.2f ms, TTFT %.2f ms, decode %.2f ms/tok "
                "(bucket %s)",
                shape, row['prefill_ms'], row['first_token_ms'],
                row['decode_ms_per_tok'], row['prefill_bucket'])
    assert row["decode_tokens"] == MAX_NEW_TOKENS
    assert row["prefill_ms"] > 0.0
    assert row["decode_ms_per_tok"] > 0.0


@pytest.mark.ascend_a2
@pytest.mark.perf
@pytest.mark.parametrize("size", IMAGE_SIZES)
def test_image_prefill_decode_latency(model_dir, parallel_size, parallel_mode,
                                      size):
    """Report one synthetic image request per resolution.

    Like the text case, only completeness is checked: the numbers are the
    deliverable and no latency threshold is applied.
    """
    row = _perf_report(model_dir, parallel_size, parallel_mode)["image_rows"][size]
    logger.info(
        "image %dx%d: vision %d tokens, prep %.2f ms, prefill %.2f ms, "
        "TTFT %.2f ms, decode %.2f ms/tok (bucket %s)",
        size, size, row['vision_tokens'], row['prep_ms'], row['prefill_ms'],
        row['first_token_ms'], row['decode_ms_per_tok'], row['prefill_bucket'])
    assert row["prefill_tokens"] > row["vision_tokens"]
    assert row["prefill_bucket"] in SHAPES
    assert row["prefill_bucket"] >= row["prefill_tokens"]
    assert row["decode_tokens"] == MAX_NEW_TOKENS
    assert row["prep_ms"] > 0.0
    assert row["prefill_ms"] > 0.0
    assert row["decode_ms_per_tok"] > 0.0


@pytest.mark.ascend_a2
@pytest.mark.perf
def test_prefill_scales_with_length(model_dir, parallel_size, parallel_mode):
    """Prefill latency grows with the token count (graph replay of each bucket)."""
    rows = _perf_report(model_dir, parallel_size, parallel_mode)["rows"]
    small, mid, large = (rows[size]["prefill_ms"] for size in (128, 512, 2048))
    logger.info("prefill scaling: 128→%.2f ms, 512→%.2f ms, 2048→%.2f ms",
                small, mid, large)
    assert small < mid < large


@pytest.mark.ascend_a2
@pytest.mark.perf
def test_decode_latency_is_stable(model_dir, parallel_size, parallel_mode):
    """Decode latency per token does not depend on the prefill bucket."""
    rows = _perf_report(model_dir, parallel_size, parallel_mode)["rows"]
    values = [row["decode_ms_per_tok"] for row in rows.values()]
    spread = max(values) / min(values)
    logger.info("decode spread across buckets: %.3fx (%.2f..%.2f ms/tok)",
                spread, min(values), max(values))
    assert spread <= DECODE_SPREAD_MAX


@pytest.mark.ascend_a2
@pytest.mark.perf
def test_graph_capture_completes(model_dir, parallel_size, parallel_mode):
    """Every bucket captured its prefill graph (no silent fallback to eager)."""
    report = _perf_report(model_dir, parallel_size, parallel_mode)
    startup = report["startup"]
    captures = {key: value for key, value in startup.items()
                if key.startswith("init_capture_")}
    logger.info("prefill graph capture (%s, world=%d): %s s",
                report['parallel_mode'], parallel_size, captures)
    # The benchmark must have run the scheme the suite asked for; otherwise a
    # --parallel-mode cp run would silently measure TP and pass.
    assert report["parallel_mode"] == parallel_mode
    assert len(captures) == len(SHAPES)
    assert all(value > 0.0 for value in captures.values())
    assert startup.get("decode_capture", 0.0) > 0.0
