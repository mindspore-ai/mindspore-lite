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
"""Quantize with inline calibration or evaluate a model."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from functools import partial
from importlib import import_module
from pathlib import Path

evaluation = import_module(f'{__package__}.eval')


def _quant_options(parser):
    """Register solver, model and calibration arguments."""
    parser.add_argument("--model", required=True, help="Local Hugging Face model directory")
    parser.add_argument("--output", required=True, help="Output weight-dir path")
    parser.add_argument(
        "--quant-type",
        default="s16s4",
        choices=("s16s4", "s8s4k"),
        help="s16s4 (default) or s8s4k",
    )
    parser.add_argument(
        "--quant-algo",
        default="gptq",
        choices=("rtn", "gptq"),
        help="GPTQ computes Gram matrices during calibration. RTN is S16S4 only.",
    )
    parser.add_argument(
        "--damp-percent",
        type=float,
        default=0.01,
        help="GPTQ Hessian damp percent of mean diagonal (default: 0.01)",
    )
    parser.add_argument("--model-id", default=None, help="Optional model id recorded in manifest")
    parser.add_argument("--verbose", action="store_true")
    _calibration_source(parser)


def _calibration_source(parser):
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--calib-tokens', type=Path, help='Pre-tokenized calibration input')
    source.add_argument('--calib-dataset', choices=('wikitext2', 'coig'))
    parser.add_argument('--dataset-dir', type=Path, help='Local raw dataset directory')
    parser.add_argument('--calib-samples', type=int)
    parser.add_argument('--calib-seqlen', type=int)
    parser.add_argument('--seed', type=int)


def _projection_options(parser):
    group = parser.add_argument_group('Projection arithmetic and offline output calibration')
    group.add_argument('--mode', choices=('simulate', 'fakequant'), default='simulate')
    group.add_argument('--fakequant', help='Comma-separated input,weight,output or none (default: all three)')
    group.add_argument('--accum', choices=('fp16', 'fp32'), help='Required for fakequant matrix accumulation')
    group.add_argument('--output-bits', type=int, help='Calibration width and FakeQuant saturation width')
    group.add_argument('--reserve-bits', type=int, help='Headroom excluded from calibration, not saturation')
    group.add_argument('--output-granularity', choices=('per-tensor', 'per-channel'))


def _validate_smoothing(args):
    """A disabled transform is not equivalent to a zero smoothing exponent."""
    if args.quant_type == 's8s4k':
        args.input_mode = args.input_mode or 'dynamic'
    elif args.input_mode is not None:
        raise ValueError('--input-mode requires --quant-type s8s4k')
    elif args.smooth_quant is None and args.smooth_alpha is None:
        return
    if args.smooth_quant is False:
        if args.smooth_alpha is not None:
            raise ValueError('Cannot set --smooth-alpha with --no-smooth-quant')
        return
    args.smooth_alpha = 0.3 if args.smooth_alpha is None else args.smooth_alpha
    if not 0 <= args.smooth_alpha <= 1:
        raise ValueError('Expected 0 <= --smooth-alpha <= 1')


def _validate_projection(args):
    """Simulation derives the accumulator from the input; only FakeQuant selects a float accumulator."""
    if getattr(args, 'mode', None) is None:
        return
    if args.action == 'quantize':
        _validate_smoothing(args)
    _validate_widths(args)
    if args.mode != 'fakequant':
        if args.fakequant is not None or args.accum is not None:
            raise ValueError('--fakequant and --accum require --mode fakequant')
        return
    if not args.accum:
        raise ValueError('Specify --accum fp16 or fp32 for FakeQuant')
    if args.action == 'eval' and not args.quant_weights:
        raise ValueError('FakeQuant replay requires --quant-weights')
    parts = 'input,weight,output' if args.fakequant is None else args.fakequant
    fields = [] if parts == 'none' else [key.strip() for key in parts.split(',')]
    if len(set(fields)) != len(fields) or set(fields).difference(('input', 'weight', 'output')):
        raise ValueError('Expected independent input,weight,output switches or none')
    args.fakequant = fields


def _validate_widths(args):
    """When replaying weights, omitted bit widths are resolved from the manifest."""
    supplied = (args.output_bits, args.reserve_bits, args.output_granularity) != (None, None, None)
    if args.action == 'quantize':
        if args.quant_type != 's8s4k' and args.mode != 'fakequant':
            if supplied:
                raise ValueError('Output calibration requires S8S4K or FakeQuant')
            return
        args.output_bits = 16 if args.output_bits is None else args.output_bits
        args.reserve_bits = 2 if args.reserve_bits is None else args.reserve_bits
        args.output_granularity = args.output_granularity or 'per-channel'
    elif not args.quant_weights and supplied:
        raise ValueError('Output calibration requires --quant-weights')
    bits = args.output_bits if args.output_bits is not None else 32
    reserved = args.reserve_bits if args.reserve_bits is not None else 0
    if not 2 <= bits <= 32 or not 0 <= reserved <= bits - 2:
        raise ValueError('Expected 2 <= output bits <= 32 and at least two calibration bits')


def _eval_options(parser):
    """Register read-only model and task inputs separately from report output."""
    tasks = evaluation.LM_TASKS

    parser.add_argument('--model', type=Path, required=True, help='Local HF model')
    parser.add_argument('--quant-weights', type=Path, help='Read-only weight directory; omit for FP16')
    parser.add_argument('--output', type=Path, required=True, help='New report directory')
    parser.add_argument('--tasks', required=True, help='Comma-separated: ' + ','.join(('ppl', *tasks)))
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--test-tokens', type=Path)
    source.add_argument('--ppl-dataset', choices=('wikitext2', 'coig'))
    parser.add_argument('--dataset-dir', type=Path, help='Local PPL corpus')
    parser.add_argument('--task-manifest', type=Path, help='Frozen lm-eval manifest')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--limit', type=int, help='Example limit for lm-eval only')


def build_parser():
    """One command tree for both installed and module entry points."""
    parser = argparse.ArgumentParser(prog='python -m quant.cli', allow_abbrev=False)
    actions = parser.add_subparsers(dest='action', required=True, parser_class=argparse.ArgumentParser)
    quant = actions.add_parser('quantize', help='Calibrate and fit S16S4 or S8S4K weights')
    evaluate = actions.add_parser('eval', help='Evaluate FP16 or a saved quantized model')
    _quant_options(quant)
    s8 = quant.add_argument_group('Input calibration and shared SmoothQuant')
    s8.add_argument('--input-mode', choices=('dynamic', 'static-sym', 'static-asym'),
                    help='Dynamic per-token S8 uses S32; static per-tensor S8 uses S16')
    s8.add_argument('--smooth-quant', action=argparse.BooleanOptionalAction,
                    help='SmoothQuant (default: on for S8S4K, off for S16S4)')
    s8.add_argument('--smooth-alpha', type=float, help='SmoothQuant exponent in [0, 1] (default: 0.3)')
    _eval_options(evaluate)
    for subparser in (quant, evaluate):
        _projection_options(subparser)
    return parser


def _validate_eval(args):
    """Check task selection, input sources, and batch constraints before loading a model."""
    available = evaluation.LM_TASKS

    args.tasks = [name.strip() for name in args.tasks.split(',')]
    names = set(args.tasks)
    if len(args.tasks) != len(names) or names.difference(('ppl', *available)):
        raise ValueError('Expected distinct supported task names; see eval --help')
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError('Batch size and limit must be positive')
    if ('ppl' in names) != bool(args.test_tokens or args.ppl_dataset):
        raise ValueError('Only ppl requires --test-tokens or --ppl-dataset')
    if bool(args.ppl_dataset) != bool(args.dataset_dir):
        raise ValueError('Use --dataset-dir together with --ppl-dataset')
    if 'ppl' in names and args.batch_size != 1:
        raise ValueError('PPL requires --batch-size 1')
    if bool(names.intersection(available)) != bool(args.task_manifest):
        raise ValueError('Use --task-manifest with lm-eval tasks only')
    if args.limit and names.difference(available):
        raise ValueError('--limit is for lm-eval tasks only')


def _validate_calibration(args):
    """Validate the requested source and the solver-specific calibration contract."""
    if bool(args.calib_dataset) != bool(args.dataset_dir):
        raise ValueError('Use --dataset-dir together with --calib-dataset')
    if not args.calib_dataset and any(x is not None for x in (args.calib_samples, args.calib_seqlen, args.seed)):
        raise ValueError('Sampling options require --calib-dataset')
    if not (args.calib_dataset or args.calib_tokens):
        raise ValueError('Specify --calib-tokens or --calib-dataset')
    if args.quant_type == 's8s4k':
        if args.quant_algo != 'gptq' or args.damp_percent != 0.01:
            raise ValueError('S8S4K uses GPTQ with damping 0.01 and its own token calibration')
    _sampling_options(args)


def _sampling_options(args):
    """Default to the frozen calibration shapes without resampling token files."""
    count, length = (256, 1024) if args.calib_dataset == 'coig' else (128, 2048)
    args.calib_samples = count if args.calib_samples is None else args.calib_samples
    args.calib_seqlen = length if args.calib_seqlen is None else args.calib_seqlen
    args.seed = 1234 if args.seed is None else args.seed
    if min(args.calib_samples, args.calib_seqlen) <= 0 or not 0 <= args.seed < 2**32:
        raise ValueError('Invalid sample count, length or seed')


def _dispatch(args):
    """Load CUDA dependencies only for operations that need them."""
    _validate_projection(args)
    if args.action == 'eval':
        _validate_eval(args)
    else:
        _validate_calibration(args)
    args.model, args.output = Path(args.model), Path(args.output)
    if not args.model.is_dir() or not (args.model / 'config.json').is_file():
        raise ValueError('Expected a local Hugging Face model directory containing config.json')
    if args.output.exists():
        raise ValueError(f'Refusing to overwrite {args.output}')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'
    import torch
    load_cuda_model = import_module(f'{__package__}.model.model_weights').load_cuda_model

    with torch.inference_mode():
        model = load_cuda_model(args)
        if args.action == 'eval':
            return evaluation.evaluate(args, model)
        if args.quant_type == 's16s4':
            gptq = import_module(f'{__package__}.algorithms.gptq')
            weights = import_module(f'{__package__}.model.quantized_weights')
            s16 = import_module(f'{__package__}.operators.s16s4')
            solver = partial(gptq.gptq_group128, damp_percent=args.damp_percent)
            return s16.fit_s16_online(args, model, solver, weights.write_weight_dir)
        import_module(f'{__package__}.operators.s8s4k').fit_s8s4k(args, model)
    return args.output


def main(argv=None) -> int:
    """Run a local quantization or evaluation command and report its output path."""
    argv = sys.argv[1:] if argv is None else argv
    try:
        parser = build_parser()
        args = parser.parse_args(argv)
        logging.basicConfig(level=logging.DEBUG if getattr(args, 'verbose', False) else logging.INFO)
        out = _dispatch(args)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        sys.stderr.write(f'error: {exc}\n')
        return 1
    sys.stdout.write(f'{out}\n')
    return 0


if __name__ == "__main__":
    sys.exit(main())
