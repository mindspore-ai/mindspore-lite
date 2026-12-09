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
"""Accuracy and performance tests for the Qwen3.5-35B-A3B LiteBoost adapter.

One module covers both halves of the suite; ``--mode`` picks which half runs so
the two never pay for the same checkpoint load back to back:

    pytest test_qwen3_5_35b_a3b.py --mode accuracy   # end-to-end logits
    pytest test_qwen3_5_35b_a3b.py --mode perf       # 128..3072 sweep
    pytest test_qwen3_5_35b_a3b.py --mode all        # default; runs both

Accuracy:
* ``test_end_to_end_logits_match_reference`` — the boosted prefill plus the
  captured MTP speculative decode, against the pre-LiteBoost baseline in
  ``accuracy_reference.npz``: framework-eager logits in the deployed fp16
  dtype (the host path is too slow for this checkpoint, so the fixture is
  produced on the NPU with only the TP slicing), at four positions of a fixed
  128-token prompt, a top-1 id for every position, and the greedy sequence the
  decode path has to reproduce. The fixture is optional: when
  ``accuracy_reference.npz`` is staged the case runs only the boosted half;
  when it is absent the case first generates it with
  ``accuracy_runner.py --mode reference --device npu`` and then runs the
  boosted half, as two separate torchrun processes. The unboosted reference is
  one eager prefill plus a 32-step greedy loop, not a long CPU run. The strict
  top-1 check applies only
  where the reference's top1-top2 margin is at least ``DECISIVE_MARGIN``; near
  ties may flip under fp16 rounding. The decode comparison is free-running, so
  it stops at the first divergent token and judges that step by the reference
  margin the same way.
* The same case also checks the batch-bucket reuse this adapter adds: a
  three-row request is padded to the four-row bucket, its first row must match
  the same reference, and a second request on the same decoder must reproduce
  the padded ids exactly (it replays the captured graphs instead of capturing
  again).
* Finally the same request runs twice more continued from a prefix cache: the
  first half of the prompt is prefilled on its own, and the request's suffix
  starts from the forked KV/GDN state. Both the single-row and the bucketed
  request must reproduce their uncached ids exactly.
* One more batch mixes three real prompt lengths in a single padded rectangle.
  Each row's request keeps the fixture's head and takes a distinct tail, with
  the rest of the prompt sitting in that row's padded tail, so a row that
  ignored its declared length would prefill the longer text and decode from
  it, and the rows route to different experts the way a served mix does.
  Distinct content also shifts the fp16 rounding off the single-row run, so a
  row is judged on prefill cosine/top-1 at its last real token and on an exact
  leading decode window rather than every id; the same batch runs again from
  the cached prefix and once through the plain (non-speculative) graph.

The fixture prompt is 128 tokens because that is the shipped batch shape; the
adapter's front-padded prompt kernel is exact at any length. The fixture
stores the prompt ids, so both sides see one request independent of the
tokenizer version.

Performance:
* one torchrun run of the shipped benchmark sweeps every prefill length with
  both the plain decode graph and the MTP speculative path, and prints the
  numbers it measured; the per-length case only checks that the benchmark
  reported a complete measurement. Latency thresholds are not applied here --
  the job that owns the hardware decides what is fast enough and caps it
  itself.

The cases need a checkpoint plus two 300IDUO dies, given through ``--model-dir`` /
``--tp`` (or ``LITEBOOST_MODEL_ROOT/<model>/weights`` for the checkpoint);
without them they fail, unless a hand-run passes ``--allow-input-skip`` (see
``conftest.py``).
"""
import functools
import json
import logging
import os
import tempfile
from typing import NamedTuple

import numpy as np
import pytest

from conftest import ACCURACY_RUNNER, run_torchrun

logger = logging.getLogger(__name__)

_HERE = os.path.dirname(os.path.abspath(__file__))
PERF_RUNNER = os.path.join(_HERE, "perf_runner.py")

E2E_COSINE_MIN = 0.99
E2E_TOP1_AGREEMENT_MIN = 0.90
# A sampled position whose reference top1-top2 margin is at least this large is
# a real decision: the fp16 rounding difference observed on this stack cannot
# flip it. Positions below the bar are near ties and are excluded from the
# strict comparison, otherwise a benign rounding change would be reported as a
# regression.
DECISIVE_MARGIN = 1.0

LENGTHS = (128, 256, 512, 1024, 2048, 3072)
# The benchmark's shipped settings, pinned here so a runner default change
# cannot silently shrink what was measured. The accuracy cases take their
# decode budget from the reference instead, so a fixture generated with another
# ``--max-new-tokens`` still lines up.
MAX_NEW_TOKENS = 32
NUM_SPEC = 4
DECODE_SPREAD_MAX = 1.5
# The padded-bucket half of the accuracy case: three rows, four-row bucket.
PADDED_BATCH = 3
PADDED_BUCKET = 4
# The ragged batch's rows carry different text past the shared head, so they
# route to different experts and each batch composition rounds differently in
# the fp16 kernels.  The prefill therefore has to agree with the same request
# run alone in distribution (cosine) and in next token, and the decode only
# over a leading window: past it a near tie can flip without the per-row
# length logic being wrong.
RAGGED_PREFILL_COS_MIN = 0.99
RAGGED_EXACT_TOKENS = 8


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.reshape(-1).astype(np.float64)
    b64 = b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(a64) * np.linalg.norm(b64)
    if denom == 0:
        return 1.0 if np.linalg.norm(a64) == np.linalg.norm(b64) else 0.0
    return float(np.dot(a64, b64) / denom)


def _agreement_len(left, right):
    """Number of leading ids two decode rows share."""
    for length, (a, b) in enumerate(zip(left.tolist(), right.tolist())):
        if a != b:
            return length
    return min(left.size, right.size)


def _top_margins(logits):
    """Reference top1-top2 margin at every sampled position."""
    sorted_logits = np.sort(logits, axis=1)[:, ::-1]
    return sorted_logits[:, 0] - sorted_logits[:, 1]


def _judge_logits(label, reference, fused):
    """Compare one boosted run against the fixture and print the numbers."""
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
    logger.info("%s", f"{label} logits vs pre-LiteBoost reference at positions "
                f"{positions.tolist()}: cosine={cos:.6f} "
                f"(per position {[round(value, 6) for value in cosines]}), "
                f"sampled top-1={sampled_agreement}/{len(positions)}, "
                f"decisive top-1={decisive_agreement}/{int(decisive.sum())} "
                f"(margins {[round(float(value), 3) for value in margins]}), "
                f"all-position top-1 agreement={agreement:.4f}")
    assert cos >= E2E_COSINE_MIN
    # Sampled positions decide the next token, but only the decisive ones can
    # be required to agree: a near tie below DECISIVE_MARGIN may flip under
    # fp16 rounding without any regression. The rest of the prompt keeps a
    # loose bound for the same reason.
    assert decisive_agreement == int(decisive.sum())
    assert agreement >= E2E_TOP1_AGREEMENT_MIN


def _judge_decode(label, reference_tokens, reference_margins, fused_tokens):
    """Compare the whole free-running greedy sequence token by token.

    Free-running greedy has no way back: once a token differs, the two runs
    condition on different histories and every later step is incomparable, so
    the comparison stops at the first divergence. The step that decided it is
    judged like a sampled position -- below ``DECISIVE_MARGIN`` the reference
    was a near tie and fp16 rounding may legitimately break it, so the case
    passes with a note; a decisive flip fails.
    """
    reference_tokens = reference_tokens.astype(np.int64)
    fused_tokens = fused_tokens.astype(np.int64)
    assert fused_tokens.shape == reference_tokens.shape, (
        f"{label}: boosted decode produced {fused_tokens.shape} tokens, the "
        f"reference {reference_tokens.shape}")
    mismatch = np.flatnonzero(fused_tokens != reference_tokens)
    if mismatch.size == 0:
        logger.info("%s", f"{label} decode vs reference: "
                    f"{reference_tokens.size}/{reference_tokens.size} tokens "
                    f"identical")
        return
    step = int(mismatch[0])
    margin = float(reference_margins[step])
    logger.info("%s", f"{label} decode vs reference: "
                f"{step}/{reference_tokens.size} tokens identical, divergence "
                f"at step {step} (reference {int(reference_tokens[step])}, "
                f"boosted {int(fused_tokens[step])}, reference margin "
                f"{margin:.3f}); later steps are incomparable and not judged")
    assert margin < DECISIVE_MARGIN, (
        f"{label}: decode diverges at step {step} on a decisive token "
        f"(reference {int(reference_tokens[step])}, boosted "
        f"{int(fused_tokens[step])}, margin {margin:.3f} >= {DECISIVE_MARGIN})")


class Reference(NamedTuple):
    """The fixture: sampled positions, logits, top-1 ids and decode."""

    positions: np.ndarray
    logits: np.ndarray
    top1: np.ndarray
    tokens: np.ndarray
    margins: np.ndarray


class FusedRun(NamedTuple):
    """One boosted run: logits, top-1 ids, and the batched/cached ids."""

    logits: np.ndarray
    top1: np.ndarray
    tokens: np.ndarray
    padded_tokens: np.ndarray
    reused_tokens: np.ndarray
    padded_batch: int
    padded_bucket: int
    padded_rows_agree: bool
    prefix_len: int
    prefix_tokens: np.ndarray
    prefix_padded_tokens: np.ndarray
    prefix_padded_rows_agree: bool
    ragged_lengths: np.ndarray
    ragged_tokens: np.ndarray
    ragged_single_tokens: np.ndarray
    ragged_bucket_rows_agree: bool
    ragged_prefix_tokens: np.ndarray
    ragged_plain_tokens: np.ndarray
    ragged_plain_single_tokens: np.ndarray
    ragged_prefill_cos: np.ndarray
    ragged_prefill_top1_agree: np.ndarray


def _read_reference(path):
    """Load the fixture, naming the key when it is missing."""
    with np.load(path) as ref:
        for key in ("positions", "logits", "top1", "decode_tokens",
                    "decode_margins"):
            if key not in ref.files:
                pytest.fail(
                    f"{path} has no {key}; regenerate it with "
                    f"accuracy_runner.py --mode reference", pytrace=False)
        return Reference(ref["positions"].astype(np.int64),
                         ref["logits"].astype(np.float32),
                         ref["top1"].astype(np.int64),
                         ref["decode_tokens"].astype(np.int64),
                         ref["decode_margins"].astype(np.float32))


def _read_fused(path):
    """Load the boosted run's logits, top-1 ids and greedy decode ids."""
    with np.load(path) as data:
        for key in ("logits", "top1", "decode_tokens", "padded_decode_tokens",
                    "reused_decode_tokens", "padded_batch", "padded_bucket",
                    "padded_rows_agree", "prefix_len", "prefix_decode_tokens",
                    "prefix_padded_decode_tokens", "prefix_padded_rows_agree",
                    "ragged_lengths", "ragged_decode_tokens",
                    "ragged_single_decode_tokens", "ragged_bucket_rows_agree",
                    "ragged_prefix_decode_tokens", "ragged_plain_decode_tokens",
                    "ragged_plain_single_decode_tokens", "ragged_prefill_cos",
                    "ragged_prefill_top1_agree"):
            if key not in data.files:
                pytest.fail(f"{path} has no {key}; the accuracy runner did "
                            f"not finish", pytrace=False)
        return FusedRun(data["logits"].astype(np.float32),
                        data["top1"].astype(np.int64),
                        data["decode_tokens"].astype(np.int64),
                        data["padded_decode_tokens"].astype(np.int64),
                        data["reused_decode_tokens"].astype(np.int64),
                        int(data["padded_batch"]),
                        int(data["padded_bucket"]),
                        bool(data["padded_rows_agree"]),
                        int(data["prefix_len"]),
                        data["prefix_decode_tokens"].astype(np.int64),
                        data["prefix_padded_decode_tokens"].astype(np.int64),
                        bool(data["prefix_padded_rows_agree"]),
                        data["ragged_lengths"].astype(np.int64),
                        data["ragged_decode_tokens"].astype(np.int64),
                        data["ragged_single_decode_tokens"].astype(np.int64),
                        bool(data["ragged_bucket_rows_agree"]),
                        data["ragged_prefix_decode_tokens"].astype(np.int64),
                        data["ragged_plain_decode_tokens"].astype(np.int64),
                        data["ragged_plain_single_decode_tokens"].astype(
                            np.int64),
                        data["ragged_prefill_cos"].astype(np.float32),
                        data["ragged_prefill_top1_agree"].astype(bool))


def _prompt_bucket(reference_path):
    """Return the prompt length stored in the fixture."""
    with np.load(reference_path) as ref:
        return int(ref["input_ids"].shape[-1])


def _judge_buckets(label, reference, fused):
    """Padded-bucket and prefix-cache requests reproduce the ids."""
    # The padded request must produce the same ids as the unpadded one, and
    # the second request on the same bucket must replay the captured graphs
    # exactly; a difference would mean the reload did not restore the state.
    assert fused.padded_batch == PADDED_BATCH
    assert fused.padded_bucket == PADDED_BUCKET
    padded_label = (f"{label}, batch {fused.padded_batch} on bucket "
                    f"{fused.padded_bucket}")
    _judge_decode(padded_label, reference.tokens, reference.margins,
                  fused.padded_tokens)
    assert np.array_equal(fused.reused_tokens, fused.padded_tokens), (
        f"{padded_label}: the reused bucket produced different ids from its "
        f"first request; the in-place reload did not restore the cache state")
    logger.info("%s", f"{padded_label}: rows agree={fused.padded_rows_agree}; the "
                f"reused bucket reproduced {fused.reused_tokens.size}/"
                f"{fused.padded_tokens.size} ids exactly")
    # The same request continued from a cached prefix must produce the same
    # ids: the prefix cache changes how the prompt's state is computed, not
    # what it is.  The prefix pass and the full prefill are separate fp16
    # kernels, so a near tie may flip; decisive steps must still agree.
    assert fused.prefix_len > 0
    _judge_decode(f"{label}, {fused.prefix_len}-token cached prefix",
                  fused.tokens, reference.margins, fused.prefix_tokens)
    # The bucketed request must take the same forked state: every row shares
    # the head, so the prefix broadcasts over the padded batch.
    assert fused.prefix_padded_rows_agree, (
        f"{padded_label}: rows of the cached-prefix bucket disagree")
    _judge_decode(f"{padded_label}, {fused.prefix_len}-token cached prefix",
                  fused.tokens, reference.margins, fused.prefix_padded_tokens)
    logger.info("%s", f"{padded_label}: the cached prefix reproduced the request on "
                f"the {fused.padded_bucket}-row bucket as well")


def _judge_ragged(label, fused):
    """Ragged rows, cached-prefix rerun and plain graph per row."""
    # A ragged batch mixes real prompt lengths in one padded rectangle, and
    # past the shared head the rows carry different text, so they route to
    # different experts -- the input mix a deployment actually sees.  A row
    # that ignored its declared length would have prefilled the longer text
    # and decoded from it, so every row has to follow its own request.
    # Distinct content also gives each batch composition its own MoE group
    # layout, and the fp16 kernels round slightly differently, so the prefill
    # is judged by cosine and top-1 at each row's last real token (same
    # distribution, same next token) and the decode by an exact leading
    # window; a near tie can flip later without the row logic being wrong.
    lengths = fused.ragged_lengths.tolist()
    assert lengths == sorted(set(lengths)), (
        f"{label}: ragged lengths {lengths} are not distinct and ascending")
    cosines = fused.ragged_prefill_cos
    assert (cosines >= RAGGED_PREFILL_COS_MIN).all(), (
        f"{label}: ragged prefill last-token cosine {cosines.tolist()} is "
        f"below {RAGGED_PREFILL_COS_MIN}; a row's logits differ from the same "
        f"request run alone")
    top1_agree = fused.ragged_prefill_top1_agree
    assert top1_agree.all(), (
        f"{label}: ragged prefill next token differs from the same request "
        f"run alone on row {int(np.flatnonzero(~top1_agree)[0])}")
    exact = RAGGED_EXACT_TOKENS
    decoded = [
        _agreement_len(fused.ragged_tokens[row],
                       fused.ragged_single_tokens[row])
        for row in range(len(lengths) - 1)]
    assert min(decoded) >= exact, (
        f"{label}: ragged row {int(np.argmin(decoded))} "
        f"({lengths[int(np.argmin(decoded))]} tokens) agrees with the same "
        f"request alone on only {min(decoded)} of {exact} leading ids; the "
        f"mixed batch decoded {fused.ragged_tokens[int(np.argmin(decoded))].tolist()}, "
        f"alone {fused.ragged_single_tokens[int(np.argmin(decoded))].tolist()}")
    assert np.array_equal(fused.ragged_tokens[-1], fused.tokens), (
        f"{label}: the full-length row of the ragged batch differs from the "
        f"single-row request; the shorter rows' padding leaked into it")
    assert fused.ragged_bucket_rows_agree, (
        f"{label}: the bucket-padded row of the ragged batch differs from "
        f"row 0")
    prefix = [_agreement_len(fused.ragged_prefix_tokens[row],
                             fused.ragged_tokens[row])
              for row in range(len(lengths))]
    assert min(prefix) >= exact, (
        f"{label}, {fused.prefix_len}-token cached prefix: row "
        f"{int(np.argmin(prefix))} agrees with the uncached ragged batch on "
        f"only {min(prefix)} of {exact} leading ids; the forked prefix state "
        f"does not carry per-row lengths")
    # The plain graph is the same check without the speculative block: one
    # static KV / conv window / recurrent state per row, advanced from that
    # row's own position.  Compared against its own single-row runs rather
    # than the MTP ids, because a 5-token verify block and a single-token step
    # are different fp16 kernels and only the per-row stop is under test.
    plain = [_agreement_len(fused.ragged_plain_tokens[row],
                            fused.ragged_plain_single_tokens[row])
             for row in range(len(lengths))]
    assert min(plain) >= exact, (
        f"{label}, plain graph: ragged row {int(np.argmin(plain))} agrees "
        f"with the same request alone on only {min(plain)} of {exact} leading "
        f"ids; the static KV/conv/state rows did not follow each row's own "
        f"last token")
    logger.info("%s", f"{label}: ragged batch {lengths} followed each single-row "
                f"request (prefill cos {np.min(cosines):.6f}, exact for "
                f"{exact} ids, decoded {decoded} of "
                f"{fused.ragged_tokens.shape[1]} alike; prefix {prefix}, "
                f"plain {plain})")


@pytest.mark.ascend_300iduo
@pytest.mark.accuracy
def test_end_to_end_logits_match_reference(model_dir, parallel_size,
                                           parallel_mode, reference_path,
                                           tmp_path):
    """Boosted prefill + MTP decode match the pre-LiteBoost baseline."""
    fused_path = str(tmp_path / "fused.npz")
    if reference_path is None:
        # No fixture staged: generate A first, then run B, in two processes.
        reference_path = str(tmp_path / "accuracy_reference.npz")
        logger.info("%s", "no reference fixture beside the checkpoint: "
                    "generating it on the NPU before the boosted run")
        run_torchrun(ACCURACY_RUNNER,
                     ["--model-dir", model_dir, "--mode", "reference",
                      "--device", "npu", "--out", reference_path,
                      "--max-new-tokens", str(MAX_NEW_TOKENS)],
                     parallel_size)
    reference = _read_reference(reference_path)
    run_torchrun(ACCURACY_RUNNER,
                 ["--model-dir", model_dir, "--mode", "fused",
                  "--input-ids", reference_path, "--out", fused_path,
                  "--parallel-mode", parallel_mode,
                  "--max-new-tokens", str(reference.tokens.size)],
                 parallel_size)
    fused = _read_fused(fused_path)
    label = f"End-to-end ({_prompt_bucket(reference_path)} tokens)"
    _judge_logits(label, reference, fused)
    _judge_decode(label, reference.tokens, reference.margins, fused.tokens)
    _judge_buckets(label, reference, fused)
    _judge_ragged(label, fused)


@functools.cache
def _perf_report(model_dir, parallel_size, parallel_mode, text_file):
    """Run the benchmark once and return ``{prefill_tokens: row}`` plus startup."""
    out = os.path.join(tempfile.mkdtemp(prefix="qwen3_5_35b_a3b_perf_"),
                       "perf.json")
    run_torchrun(
        PERF_RUNNER,
        ["--model-dir", model_dir,
         "--text-file", text_file,
         "--lengths", ",".join(str(length) for length in LENGTHS),
         "--max-new-tokens", str(MAX_NEW_TOKENS),
         "--parallel-mode", parallel_mode,
         "--json-out", out],
        parallel_size,
    )
    with open(out, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    rows = {row["prefill_tokens"]: row for row in payload["results"]}
    missing = [length for length in LENGTHS if length not in rows]
    assert not missing, f"benchmark did not report lengths {missing}"
    return {"rows": rows, "startup": payload["startup"],
            "parallel_mode": payload.get("parallel_mode", "tp"),
            "world_size": payload.get("world_size", 0),
            "num_spec": payload.get("num_spec", 0),
            "max_new_tokens": payload.get("max_new_tokens", 0)}


@pytest.mark.ascend_300iduo
@pytest.mark.perf
@pytest.mark.parametrize("length", LENGTHS)
def test_prefill_decode_latency(model_dir, parallel_size, parallel_mode,
                                text_file, length):
    """Report each length's measured plain and MTP prefill/decode latency.

    No latency threshold is applied: the numbers are the deliverable, and the
    job that owns the hardware compares them with the documented baseline and
    caps them itself.
    """
    row = _perf_report(model_dir, parallel_size, parallel_mode,
                       text_file)["rows"][length]
    logger.info("%s", f"{length} tokens: plain prefill {row['prefill_ms']:.2f} ms, "
                f"decode {row['decode_ms_per_tok']:.2f} ms/tok; MTP prefill "
                f"{row['spec_prefill_ms']:.2f} ms, decode "
                f"{row['spec_decode_ms_per_tok']:.2f} ms/tok, accept "
                f"{row['spec_accept_rate']:.2%}")
    assert row["decode_tokens"] == MAX_NEW_TOKENS
    assert row["prefill_ms"] > 0.0
    assert row["decode_ms_per_tok"] > 0.0
    assert row["spec_prefill_ms"] > 0.0
    assert row["spec_decode_ms_per_tok"] > 0.0
    assert 0.0 < row["spec_accept_rate"] <= 1.0


@pytest.mark.ascend_300iduo
@pytest.mark.perf
def test_prefill_scales_with_length(model_dir, parallel_size, parallel_mode,
                                    text_file):
    """Prefill latency grows with the token count (graph replay per length)."""
    rows = _perf_report(model_dir, parallel_size, parallel_mode,
                        text_file)["rows"]
    small, mid, large = (rows[length]["prefill_ms"] for length in (128, 512, 3072))
    logger.info("%s", f"prefill scaling: 128→{small:.2f} ms, 512→{mid:.2f} ms, "
                f"3072→{large:.2f} ms")
    assert small < mid < large


@pytest.mark.ascend_300iduo
@pytest.mark.perf
def test_decode_latency_is_stable(model_dir, parallel_size, parallel_mode,
                                  text_file):
    """Decode latency per token does not depend on the prefill length."""
    rows = _perf_report(model_dir, parallel_size, parallel_mode,
                        text_file)["rows"]
    values = [rows[length]["decode_ms_per_tok"] for length in LENGTHS]
    spread = max(values) / min(values)
    logger.info("%s", f"decode spread across lengths: {spread:.3f}x "
                f"({min(values):.2f}..{max(values):.2f} ms/tok)")
    assert spread <= DECODE_SPREAD_MAX


@pytest.mark.ascend_300iduo
@pytest.mark.perf
def test_graph_capture_completes(model_dir, parallel_size, parallel_mode,
                                 text_file):
    """Every length captured its decode graphs (no silent fallback to eager)."""
    report = _perf_report(model_dir, parallel_size, parallel_mode, text_file)
    startup = report["startup"]
    captures = startup["plain_capture_s"]
    spec_warmups = startup["spec_warmup_s"]
    logger.info("%s", f"plain decode captures: {captures} s; first spec request "
                f"per length (the 128 bucket also captures): {spec_warmups} s")
    # The benchmark must have run the scheme and settings the suite asked for;
    # otherwise a config drift would silently change what was measured.
    assert report["parallel_mode"] == parallel_mode
    assert report["world_size"] == parallel_size
    assert report["num_spec"] == NUM_SPEC
    assert report["max_new_tokens"] == MAX_NEW_TOKENS
    assert set(captures) == {str(length) for length in LENGTHS}
    assert all(value > 0.0 for value in captures.values())
    assert spec_warmups[str(LENGTHS[0])] > 0.0
