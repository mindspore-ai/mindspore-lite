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
"""Shared offline evaluation for FP16, S16S4 and S8S4K models."""

import json
import logging
import math
from pathlib import Path

from .calibration.calib import FakeQuant, load_tokens
from .model.model_weights import model_hashes, save_json, sha256_file


# Only bundled, non-generative lm-eval definitions may be selected by a manifest.
_TASK_FILES = {
    "arc_easy": "arc/arc_easy.yaml",
    "arc_challenge": "arc/arc_challenge.yaml",
    "hellaswag": "hellaswag/hellaswag.yaml",
    "lambada_openai": "lambada/lambada_openai.yaml",
    "piqa": "piqa/piqa.yaml",
    "winogrande": "winogrande/default.yaml",
}
LM_TASKS = tuple(_TASK_FILES)
_HARNESS_VERSION = "0.4.13"


def _frozen_task(name, entry, root, directory):
    """Check the installed task definition and its local evaluation split before use."""
    from lm_eval.api.task import ConfigurableTask
    from lm_eval.tasks._yaml_loader import load_yaml

    definition = root / _TASK_FILES[name]
    hashes = entry["task_definition_hashes"]
    if entry["task_yml"] != _TASK_FILES[name] or definition.name not in hashes:
        raise ValueError(f"Unexpected task definition: {name}")
    for filename, digest in hashes.items():
        if Path(filename).name != filename or sha256_file(definition.parent / filename) != digest:
            raise ValueError(f"Task definition checksum mismatch: {name}/{filename}")
    config = load_yaml(definition)
    split = config.get("test_split") or config.get("validation_split")
    if config["task"] != name or split != entry["split"]:
        raise ValueError(f"Unexpected task or evaluation split: {name}")
    data = (directory / entry["local"]).resolve(strict=True)
    if data.suffix != ".parquet" or not data.is_file() or sha256_file(data) != entry["sha256"]:
        raise ValueError(f"Invalid frozen parquet: {name}")
    config.update(dataset_path="parquet", dataset_name=None, dataset_kwargs={"data_files": {split: str(data)}},
                  training_split=None, num_fewshot=0)
    if split == "test":
        config["validation_split"] = None
    task = ConfigurableTask(config=config)
    if len(task.eval_docs) != entry["n"] or not entry["n"]:
        raise ValueError(f"Evaluation split size mismatch: {name}")
    return task


class _ScoringModel:
    """Expose only likelihood calls; HFLM must not re-tie a replaced output head."""

    def __init__(self, model):
        self._model = model
        self.config = model.config
        self.device = model.device
        self.name_or_path = model.name_or_path
        self.batches = {}

    def __call__(self, input_ids, **kwargs):
        size = input_ids.shape[0]
        self.batches[size] = self.batches.get(size, 0) + 1
        return self._model(input_ids, **kwargs)


def _task_report(raw, name, entry, limit):
    """Reject incomplete task results before reporting accuracy."""
    count = min(entry["n"], limit) if limit is not None else entry["n"]
    samples = raw["samples"][name]
    if len(samples) != count or {row["doc_id"] for row in samples} != set(range(count)):
        raise RuntimeError(f"Incomplete or duplicated evaluation samples: {name}")
    score = float(raw["results"][name]["acc,none"])
    if not 0 <= score <= 1:
        raise RuntimeError(f"Invalid accuracy: {name}")
    rows = [{"doc_id": int(row["doc_id"]), "doc_hash": row["doc_hash"], "prompt_hash": row["prompt_hash"],
             "target_hash": row["target_hash"], "acc": float(row["acc"]), "responses": row["filtered_resps"]}
            for row in samples]
    return {"acc": score, "n": count, "expected_n": entry["n"], "split": entry["split"],
            "data_sha256": entry["sha256"], "samples": rows}


def _task_inputs(args, names):
    """Resolve task definitions against the local versioned manifest."""
    from importlib.metadata import distribution

    invalid_limit = args.limit is not None and args.limit < 1
    if not args.task_manifest or args.batch_size < 1 or invalid_limit:
        raise ValueError("Expected --task-manifest, positive --batch-size and optional positive --limit")
    manifest = Path(args.task_manifest)
    frozen = json.loads(manifest.read_bytes())
    package = distribution("lm-eval")
    if package.version != _HARNESS_VERSION or frozen["version"] != _HARNESS_VERSION:
        raise ValueError(f"Expected lm-eval and task manifest version {_HARNESS_VERSION}")
    entries = frozen["entries"]
    root = package.locate_file("lm_eval/tasks")
    return entries, [_frozen_task(name, entries[name], root, manifest.parent) for name in names]


def evaluate_tasks(model, args):
    """Score selected frozen zero-shot tasks on an already loaded model, without generation."""
    names = [name for name in args.tasks if name in LM_TASKS]
    if not names:
        return {}
    if model.training or len(names) != len(set(names)):
        raise ValueError("Expected an evaluation-mode model and distinct task names")
    entries, tasks = _task_inputs(args, names)
    from datasets import config
    from huggingface_hub import constants
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    if not constants.HF_HUB_OFFLINE or not config.HF_DATASETS_OFFLINE:
        raise RuntimeError("Set HF_HUB_OFFLINE=1 and HF_DATASETS_OFFLINE=1 before importing Hugging Face")
    scorer = _ScoringModel(model)
    lm = HFLM(pretrained=scorer, tokenizer=str(args.model), backend="causal", device=str(model.device),
              batch_size=args.batch_size, max_length=2048, trust_remote_code=False)
    raw = simple_evaluate(model=lm, tasks=tasks, num_fewshot=0, limit=args.limit, log_samples=True,
                          apply_chat_template=False, confirm_run_unsafe_code=False, bootstrap_iters=0)
    reports = {name: _task_report(raw, name, entries[name], args.limit) for name in names}
    return {"tasks": reports, "primary_metric": "acc", "num_fewshot": 0, "limit": args.limit,
            "average_acc": sum(r["acc"] for r in reports.values()) / len(reports),
            "harness_version": _HARNESS_VERSION, "task_manifest_sha256": sha256_file(args.task_manifest),
            "batch_size": args.batch_size, "batch_histogram": scorer.batches}


def score_windows(ids):
    """Only score new targets; overlapping tokens supply context, never extra labels."""
    if ids.ndim == 2:
        for row in ids:
            yield row, 1
        return
    first = 1
    for start in range(0, len(ids), 1024):
        end = min(start + 2048, len(ids))
        yield ids[start:end], first - start
        first = end
        if end == len(ids):
            break


def _score(model, ids):
    """Accumulate loss and predictions for every non-overlapping target."""
    import torch

    loss = 0.0
    predictions = []
    for index, (window, first) in enumerate(score_windows(ids)):
        x = window.cuda()
        hidden = model.model(input_ids=x[None, :], use_cache=False).last_hidden_state[0]
        for start in range(first, len(x), 128):
            stop = min(start + 128, len(x))
            logits = model.lm_head(hidden[start - 1:stop - 1]).float()
            nll = torch.nn.functional.cross_entropy(logits, x[start:stop], reduction='none')
            loss += nll.double().sum().item()
            predictions.append(logits.argmax(-1).int().cpu())
        if index % 32 == 0:
            logging.getLogger(__name__).info('Completed window %d', index + 1)
    top = torch.cat(predictions)
    if not math.isfinite(loss) or len(top) != ids.numel() - (1 if ids.ndim == 1 else len(ids)):
        raise RuntimeError('Invalid next-token loss or incomplete test coverage')
    return loss, top


def _ppl(args, model, provenance):
    from safetensors.torch import save_file

    ids, digest = load_tokens(args, 'test', model.config)
    loss, top = _score(model, ids)
    save_file({'top1': top}, str(args.output / 'top1.safetensors'))
    save_json(args.output / 'ppl.json', {
        **provenance, 'test_sha256': digest, 'positions': len(top), 'batch_size': 1,
        'test_source': args.ppl_dataset or str(args.test_tokens), 'test_shape': list(ids.shape),
        'context': 2048 if ids.ndim == 1 else ids.size(1), 'stride': 1024 if ids.ndim == 1 else None,
        'loss_sum': loss, 'ppl': math.exp(loss / len(top)),
    })


def _load_model(model, args):
    """Select a verified replay backend without falling back to unquantized weights."""
    import torch

    info = {'linear_count': sum(isinstance(m, torch.nn.Linear) for m in model.modules())}
    if args.quant_weights is None:
        return model.cuda().eval(), dict(info, arithmetic='fp16', model=model_hashes(args.model))
    manifest = args.quant_weights / 'manifest.json'
    meta = json.loads(manifest.read_bytes())
    info['manifest_sha256'] = sha256_file(manifest)
    fakequant = FakeQuant(args, meta.get('fakequant', {})) if args.mode == 'fakequant' else None
    if fakequant:
        info['fakequant'] = fakequant.config()
    if 'fakequant' in meta:
        info['calibration_fakequant'] = meta['fakequant']['config']
    if meta.get('quant_type') == 's16s4':
        from .model.quantized_weights import load_replay_store
        from .operators.s16s4 import reload_s16s4
        info['smooth_alpha'] = meta.get('smooth_alpha')
        if not fakequant and any(v is not None for v in (args.output_bits, args.reserve_bits, args.output_granularity)):
            raise ValueError('S16S4 simulation has no output quantizer')
        info['arithmetic'] = 'fakequant' if fakequant else 's16s4-fp16'
        store = load_replay_store(args.quant_weights, model.name_or_path)
        return reload_s16s4(model, store, fakequant), info
    from .operators.s8s4k import reload_s8s4k
    model = reload_s8s4k(model, args, meta, fakequant)
    info.update(arithmetic='fakequant' if fakequant else args.s8s4k_config['arithmetic'],
                s8s4k_config=args.s8s4k_config,
                calibration_arithmetic=meta.get('arithmetic', 'legacy-unspecified'))
    return model, info


def evaluate(args, model):
    """Reuse one model for all requested evaluations."""
    model, provenance = _load_model(model, args)
    args.output.mkdir(parents=True)
    if 'ppl' in args.tasks:
        _ppl(args, model, provenance)
    if args.task_manifest:
        save_json(args.output / 'tasks.json', {**provenance, **evaluate_tasks(model, args)})
    return args.output
