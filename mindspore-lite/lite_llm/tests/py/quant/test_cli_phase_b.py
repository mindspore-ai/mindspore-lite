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
"""Unified HF calibration, quantization and evaluation CLI contracts."""

import pytest

from mslite_llm_quant.cli import build_parser, main


def test_default_algo_is_gptq():
    """A token-only quantization request defaults to S16S4 with GPTQ."""
    args = build_parser().parse_args(['quantize', '--model', 'm', '--output', 'o', '--calib-tokens', 't.npy'])
    assert args.quant_algo == 'gptq' and args.quant_type == 's16s4'


@pytest.mark.parametrize('flag', ['--act-scale-plan', '--calib-dir', '--x-scale', '--x-scale-mode'])
def test_external_statistics_are_not_cli_inputs(flag):
    """Online fitting must not accept obsolete externally supplied statistics."""
    with pytest.raises(SystemExit):
        build_parser().parse_args(['quantize', '--model', 'm', '--output', 'o', '--calib-tokens', 't.npy', flag, 'x'])


@pytest.mark.parametrize('options', [['quantize', '--calib-tokens', 't.npy'],
                                     ['eval', '--tasks', 'ppl', '--test-tokens', 't.npy']])
def test_reject_file_before_model_load(tmp_path, options, capsys):
    """Both commands require a local HF directory, not an individual model file."""
    source = tmp_path / 'source.gguf'
    source.touch()
    assert main([*options, '--model', str(source), '--output', str(tmp_path / 'o')]) == 1
    assert 'Hugging Face model directory' in capsys.readouterr().err


@pytest.mark.parametrize('command', ['calibrate', 'act-scale'])
def test_calibration_is_not_a_subcommand(command):
    """The supported CLI integrates calibration into quantize."""
    with pytest.raises(SystemExit):
        build_parser().parse_args([command, '--model', 'm', '--calib-tokens', 't.npy', '--output', 'o'])


@pytest.mark.parametrize('options', [
    'quantize --quant-type s8s4k --quant-algo rtn --calib-tokens c.npy',
    'quantize --quant-type s8s4k --calib-dataset coig',
    'quantize --quant-type s8s4k --calib-tokens c.npy --mode fakequant --accum fp16 --output-bits 3',
    'quantize --quant-type s8s4k --calib-tokens c.npy --smooth-alpha nan',
    'quantize --quant-type s8s4k --calib-tokens c.npy --smooth-alpha 0 --no-smooth-quant',
    'quantize --quant-type s8s4k --calib-tokens c.npy --accum fp16',
    'quantize --quant-type s8s4k --calib-tokens c.npy --output-bits 8 --reserve-bits 7',
    'quantize --quant-type s16s4 --input-mode static-sym',
    'eval --tasks ppl --test-tokens t.npy --output-granularity per-tensor',
    'quantize --quant-type s16s4',
    'eval --tasks ppl --test-tokens t.npy --batch-size 2',
    'eval --tasks arc_easy',
    'eval --tasks ppl --test-tokens t.npy --limit 99',
    'eval --tasks piqa,piqa --task-manifest data',
    'eval --tasks bad_task',
])
def test_invalid_combination_before_loading_model(options, capsys):
    """Reject conflicting options before any CUDA dependency is loaded."""
    assert main([*options.split(), '--model', 'm', '--output', 'o']) == 1
    assert 'error:' in capsys.readouterr().err


def test_unified_dataset_selection():
    """Named calibration and test sources are selected independently."""
    from mslite_llm_quant.cli import _validate_calibration, _validate_eval

    parser = build_parser()
    common = ['--model', 'm', '--output', 'o', '--dataset-dir', 'local']
    args = parser.parse_args(['quantize', '--quant-type', 's8s4k', '--calib-dataset', 'coig', *common])
    _validate_calibration(args)
    assert (args.calib_samples, args.calib_seqlen, args.seed) == (256, 1024, 1234)
    args = parser.parse_args(['eval', '--tasks', 'ppl', '--ppl-dataset', 'wikitext2', *common])
    _validate_eval(args)
    assert args.tasks == ['ppl'] and args.quant_weights is None
    tasks = 'arc_easy,arc_challenge,hellaswag,lambada_openai,piqa,winogrande'
    args = parser.parse_args(['eval', '--tasks', tasks, '--task-manifest', 'tasks.json', '--limit', '5', *common[:4]])
    _validate_eval(args)
    assert args.tasks == tasks.split(',') and args.limit == 5


def test_weight_fingerprint_includes_binary_shards(tmp_path):
    """Same configuration does not imply identical PyTorch checkpoint weights."""
    from mslite_llm_quant.model.model_weights import model_hashes

    (tmp_path / 'config.json').write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='fingerprint'):
        model_hashes(tmp_path)
    shard = tmp_path / 'pytorch_model-00001-of-00001.bin'
    shard.write_bytes(b'first')
    before = model_hashes(tmp_path)
    shard.write_bytes(b'second')
    assert model_hashes(tmp_path) != before
