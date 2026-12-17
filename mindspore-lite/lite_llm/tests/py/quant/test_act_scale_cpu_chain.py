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
"""Integrated calibration, weight reload, and weight directory validation on a tiny Qwen3."""

from __future__ import annotations

import importlib.util
import json

import numpy as np
import pytest

requires_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None
    or importlib.util.find_spec("transformers") is None,
    reason="needs torch + transformers",
)

HIDDEN = 128
LAYERS = 2
VOCAB = 128


def _tiny_qwen3(tmp_path):
    """Random-init 2-layer Qwen3 saved as an HF directory (CPU, fp32 init)."""
    import torch
    from transformers import AutoModelForCausalLM, Qwen3Config

    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=256,
        num_hidden_layers=LAYERS,
        num_attention_heads=8,
        num_key_value_heads=8,
        head_dim=16,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    torch.manual_seed(5)
    model = AutoModelForCausalLM.from_config(config)
    # One deliberately loud projection so the plan is not uniformly 1024.
    with torch.no_grad():
        model.model.layers[1].mlp.up_proj.weight.mul_(400.0)
    model = model.to(torch.float16)
    path = tmp_path / "tiny-qwen3"
    model.save_pretrained(str(path), safe_serialization=True)
    return path


def _tokens(tmp_path):
    """Save two deterministic calibration windows with in-vocabulary token IDs."""
    path = tmp_path / "calib_tokens.npy"
    rng = np.random.default_rng(3)
    np.save(path, rng.integers(0, VOCAB, size=(2, 16), dtype=np.int64))
    return path


@requires_torch
def test_online_rtn_weight_validation(tmp_path):
    """Calibrate on actual activations, then validate the generated weights before replay."""
    import torch
    from mslite_llm_quant.cli import main
    from mslite_llm_quant.model.quantized_weights import load_quant_weights
    from mslite_llm_quant.calibration.x_scale_rules import HARD_SCALE_FLOOR, validate_weight_dir_x_scales

    if torch.cuda.device_count() != 1:
        pytest.skip('requires one visible CUDA device')
    model = _tiny_qwen3(tmp_path)
    tokens = _tokens(tmp_path)
    out = tmp_path / 'weights'
    assert main(['quantize', '--model', str(model), '--quant-algo', 'rtn', '--calib-tokens', str(tokens),
                 '--output', str(out)]) == 0
    store = load_quant_weights(out)
    validate_weight_dir_x_scales(store)
    manifest = store.manifest
    assert manifest['schema_version'] == 2 and manifest['x_scale_mode'] == 'adaptive'
    assert manifest['x_scale_floor'] == HARD_SCALE_FLOOR and manifest['x_scale_candidates']
    assert manifest['lm_head_x_scale_rule'] == 'calibrated'
    scales = manifest['x_scales']
    assert len(scales) == LAYERS * 7 + 1 and 'lm_head.weight' in scales
    assert all(value >= HARD_SCALE_FLOOR for value in scales.values())
    assert scales['model.layers.1.mlp.down_proj.weight'] < 1024.0
    for key, arrays in store.items():
        assert arrays['x_scale'].item() == scales[key]
        assert 'smooth' not in arrays


@requires_torch
def test_cuda_unified_replay(tmp_path, monkeypatch):
    """Check quantization, manifest dispatch, independent windows and unchanged weights."""
    import torch
    from mslite_llm_quant.cli import main

    if torch.cuda.device_count() != 1:
        pytest.skip('requires one visible CUDA device')
    pytest.importorskip('triton')
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    monkeypatch.setenv('HF_DATASETS_OFFLINE', '1')
    model = str(_tiny_qwen3(tmp_path))
    tokens = str(_tokens(tmp_path))
    for kind in ('fp16', 's16s4', 's8s4k'):
        weights = tmp_path / kind
        report = tmp_path / (kind + '-scores')
        options = ['eval', '--model', model, '--tasks', 'ppl', '--test-tokens', tokens, '--output', str(report)]
        if kind != 'fp16':
            flags = ['--calib-tokens', tokens]
            assert main(['quantize', '--model', model, '--quant-type', kind, '--output', str(weights), *flags]) == 0
            if kind == 's16s4':
                meta = json.loads((weights / 'manifest.json').read_bytes())
                assert meta['algo'] == 'gptq' and meta['smooth_alpha'] is None
                assert meta['act_scale_plan']['method'] == 'online S16 MSE'
            options.extend(['--quant-weights', str(weights)])
        assert main(options) == 0
        result = json.loads((report / 'ppl.json').read_bytes())
        assert result['positions'] == 30 and result['batch_size'] == 1 and result['stride'] is None
        assert result['linear_count'] == 15 and np.isfinite(result['ppl'])
        assert not (weights / 'reports').exists()


def _check_s8s4k_artifacts(weights, mode, alpha, accum):
    """Check input metadata and head scales before exercising immutable replay."""
    from safetensors.torch import load_file

    manifest = (weights / 'manifest.json').read_bytes()
    config = json.loads(manifest)['s8s4k_config']
    assert config['input_mode'] == mode
    assert config['smooth_alpha'] == alpha
    assert config['accumulator'] == accum
    data = load_file(str(weights / 'weights' / 'lm_head.safetensors'))
    assert data['os'].unique().numel() == 1
    assert bool((data['smooth'] == 1).all()) == (alpha is None)
    if mode != 'dynamic':
        assert data['xs'].numel() == data['zp'].numel() == 1
        assert data['xs'].item() > 0
    return manifest


def _replay_ppl(model, weights, tokens, dest, flags):
    """Replay the saved projections on two windows and return their PPL report."""
    from mslite_llm_quant.cli import main

    assert main(['eval', '--model', model, '--quant-weights', str(weights), '--tasks', 'ppl',
                 '--test-tokens', tokens, '--output', str(dest), *flags]) == 0
    result = json.loads((dest / 'ppl.json').read_bytes())
    assert result['positions'] == 30 and np.isfinite(result['ppl'])
    return result


@requires_torch
@pytest.mark.parametrize('mode,alpha,accum', [('static-sym', None, 's16'), ('static-asym', 0.7, 's16'),
                                             ('dynamic', 0., 's32')])
def test_s8s4k_replay_options(tmp_path, mode, alpha, accum):
    """Check static parameters, projection-wide calibration and immutable replay across modes."""
    import torch
    from mslite_llm_quant.cli import main

    if torch.cuda.device_count() != 1:
        pytest.skip('requires one visible CUDA device')
    pytest.importorskip('triton')
    model = str(_tiny_qwen3(tmp_path))
    tokens = str(_tokens(tmp_path))
    weights = tmp_path / 'weights'
    options = ['--no-smooth-quant'] if alpha is None else ['--smooth-alpha', str(alpha)]
    if mode == 'static-asym':
        options += ['--mode', 'fakequant', '--accum', 'fp32']
    assert main(['quantize', '--model', model, '--calib-tokens', tokens, '--quant-type', 's8s4k',
                 '--input-mode', mode, '--output-granularity', 'per-tensor', '--output-bits', '12',
                 '--reserve-bits', '2', '--output', str(weights), *options]) == 0
    manifest = _check_s8s4k_artifacts(weights, mode, alpha, accum)
    for name, flags in [('default', []), ('retarget', ['--output-granularity', 'per-channel', '--reserve-bits', '1']),
                        ('fakequant', ['--mode', 'fakequant', '--accum', 'fp16', '--fakequant', 'input,weight'])]:
        result = _replay_ppl(model, weights, tokens, tmp_path / name, flags)
        actual = result['s8s4k_config']
        assert actual['accumulator'] == accum
        if name == 'retarget':
            assert actual['output_granularity'] == 'per-channel' and actual['reserve_bits'] == 1
    assert (weights / 'manifest.json').read_bytes() == manifest


def _check_s16_smoothing(weights):
    """Q/K/V share a nontrivial smoothing vector; the tied head retains unit scales."""
    from mslite_llm_quant.model.quantized_weights import load_quant_weights

    store = load_quant_weights(weights)
    assert store.manifest['smooth_alpha'] == 0.5
    q, k, v = [store.lookup(f'model.layers.0.self_attn.{key}_proj.weight')['smooth'] for key in 'qkv']
    assert np.array_equal(q, k) and np.array_equal(k, v) and not np.all(q == 1)
    assert np.all(store.lookup('lm_head.weight')['smooth'] == 1)


@requires_torch
@pytest.mark.parametrize('algo,mode', [('rtn', 'simulate'), ('gptq', 'fakequant')])
def test_s16_smooth_replay(tmp_path, algo, mode):
    """Check shared smooth vectors and replay from freshly calibrated S16S4 artifacts."""
    import torch
    from mslite_llm_quant.cli import main

    if torch.cuda.device_count() != 1:
        pytest.skip('requires one visible CUDA device')
    pytest.importorskip('triton')
    model = str(_tiny_qwen3(tmp_path))
    tokens = str(_tokens(tmp_path))
    weights = tmp_path / 'smooth'
    options = ['--mode', 'fakequant', '--accum', 'fp32'] if mode == 'fakequant' else []
    assert main(['quantize', '--model', model, '--quant-type', 's16s4', '--quant-algo', algo,
                 '--calib-tokens', tokens, '--smooth-quant', '--smooth-alpha', '0.5',
                 '--output', str(weights), *options]) == 0
    _check_s16_smoothing(weights)
    for name, flags in [('sim', []), ('fake', ['--mode', 'fakequant', '--fakequant', 'input', '--accum', 'fp16'])]:
        result = _replay_ppl(model, weights, tokens, tmp_path / name, flags)
        assert result['smooth_alpha'] == 0.5


@requires_torch
@pytest.mark.parametrize('kind,accum', [('s16s4', 'fp16'), ('s8s4k', 'fp32')])
def test_fakequant_fit_and_replay(tmp_path, kind, accum):
    """Verify every replay switch combination on one immutable set of offline peaks."""
    import torch
    from mslite_llm_quant.cli import main

    if torch.cuda.device_count() != 1:
        pytest.skip('requires one visible CUDA device')
    pytest.importorskip('triton')
    model = str(_tiny_qwen3(tmp_path))
    tokens = str(_tokens(tmp_path))
    flags = ['--model', model, '--calib-tokens', tokens]
    if kind == 's16s4':
        flags += ['--quant-algo', 'rtn', '--no-smooth-quant']
    weights = tmp_path / kind
    assert main(['quantize', *flags, '--quant-type', kind, '--output', str(weights), '--mode', 'fakequant',
                 '--accum', accum, '--output-granularity', 'per-tensor']) == 0
    saved = (weights / 'manifest.json').read_bytes()
    meta = json.loads(saved)['fakequant']
    assert len(meta['peaks']) == 15 and len(meta['peaks']['lm_head'][0]) == VOCAB
    assert meta['config']['accum'] == accum
    for mask in ('none', 'input', 'weight', 'output', 'input,weight', 'input,output', 'weight,output',
                 'input,weight,output'):
        opts = ['--mode', 'fakequant', '--accum', 'fp32' if accum == 'fp16' else 'fp16', '--fakequant', mask,
                '--output-granularity', 'per-channel', '--output-bits', '8', '--reserve-bits', '1']
        report = _replay_ppl(model, weights, tokens, tmp_path / mask, opts)
        assert report['fakequant']['parts'] == ([] if mask == 'none' else mask.split(','))
        assert report['fakequant']['output_bits'] == 8 and report['calibration_fakequant'] == meta['config']
    assert (weights / 'manifest.json').read_bytes() == saved


@requires_torch
def test_output_fakequant_headroom():
    """Use S14 for calibration without saturating the S16 output prematurely."""
    from argparse import Namespace
    import torch
    from mslite_llm_quant.calibration.calib import FakeQuant

    if torch.cuda.device_count() != 1:
        pytest.skip('requires one visible CUDA device')
    pytest.importorskip('triton')
    opts = Namespace(fakequant=['output'], accum='fp32', output_bits=16, reserve_bits=2,
                     output_granularity='per-channel')
    # Channel 0 uses unit steps, channel 1 half-steps. Exceed S14 without saturating to S14.
    saved = {'peaks': {'p': [[8191, 4095.5], [8192, 4096]]}}
    q = FakeQuant(opts, saved)
    x = torch.tensor([[10000], [-10000], [40000], [-40000], [0.5]], device='cuda', dtype=torch.float16)
    w = torch.ones((2, 1), device='cuda', dtype=torch.float16)
    out = q.project('p', x, w, None)
    assert out.tolist() == [[10000, 10000], [-10000, -10000], [32768, 16384], [-32768, -16384], [0, 0.5]]
    opts.output_granularity = 'per-tensor'
    shared = FakeQuant(opts, saved).project('p', x, w, None)
    assert torch.equal(shared[:, 0], shared[:, 1])


@requires_torch
@pytest.mark.parametrize('bits', [2, 8, 16, 26, 32])
def test_signed_output_boundaries(bits):
    """The positive endpoint must stay in range even when FP32 cannot represent it."""
    from argparse import Namespace
    import torch
    from mslite_llm_quant.calibration.calib import FakeQuant

    q = FakeQuant(Namespace(fakequant=['output'], accum='fp32', output_bits=bits,
                            reserve_bits=0, output_granularity='per-channel'))
    limit = 1 << (bits - 1)
    values = torch.tensor([-limit * 2, -limit, -0.5, 0.5, limit, limit * 2], dtype=torch.float32)
    assert q.output_codes(values, 1.).tolist() == [-limit, -limit, 0, 0, limit - 1, limit - 1]
