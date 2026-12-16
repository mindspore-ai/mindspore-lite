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
"""Package a newly compiled merged target/inject and the matching DFlash draft.

Old three-graph OMC files cannot implement this contract. Merge the ONNX
graphs and compile the merged model before invoking this tool.
"""

import argparse
import json
import os
import sys
from pathlib import Path

if not __package__:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
from utils.msl_pack import pack  # pylint: disable=wrong-import-position


def resources(manifest):
    """Enumerate actual graph/table resources without including legacy metadata."""
    names = {manifest["model"]["tokenizer"]}
    for graph in manifest["graphs"]:
        names.update((graph["file"], graph["weights"]))
        for port in graph["inputs"]:
            if "table" in port:
                names.add(port["table"])
    return sorted(names)


def _is_int(value):
    """Return whether a value is a JSON integer rather than a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def physical_dimension(value, dimensions):
    """Resolve a static manifest shape term (literal, dimension or product)."""
    if _is_int(value):
        return value
    result = 1
    for term in value.split("*"):
        term = term.strip()
        factor = dimensions[term] if term in dimensions else int(term)
        if not _is_int(factor) or factor <= 0:
            raise ValueError("physical dimensions must be positive integers")
        result *= factor
    return result


def _validate_graph_capacity(graph, config, contract, capacity):
    """Check one graph's logical limit, gears and padded cache storage."""
    logical = graph.get("options", {}).get("logical_context_length", 0)
    if not _is_int(logical) or not 0 < logical <= 2**31 - 1:
        raise ValueError("DFlash requires a positive logical_context_length")
    gears = {gear["seq"] for gear in graph["gears"].values()}
    if any(gear <= 0 or capacity % gear or capacity - logical < gear - 1 for gear in gears):
        raise ValueError("compiled cache capacity must include padding space for every gear")
    expected = set(contract["sequence_gears"]) if graph["kind"] == "dflash_target" else {config["block_size"]}
    if gears != expected:
        raise ValueError("manifest gears differ from compiled sequence gears")
    for entry in graph["inputs"]:
        for port in entry.get("tensors", [entry]):
            role = port.get("role")
            if role not in {"kv_cache", "attention_mask"}:
                continue
            dimension = port["shape"][2 if role == "kv_cache" else -1]
            physical = physical_dimension(dimension, graph["dims"])
            if physical != capacity:
                raise ValueError(f"compiled cache capacity mismatch: {port['name']}")
    return logical


def validate_capacity(manifest, config, contract):
    """Match logical limits and padded storage to the compiled graph contract."""
    graphs = {graph["kind"]: graph for graph in manifest["graphs"]}
    if set(graphs) != {"dflash_target", "dflash_predict"} or len(manifest["graphs"]) != 2:
        raise ValueError("expected one DFlash target and one predict graph")
    capacity = config["max_length"]
    limits = {_validate_graph_capacity(graph, config, contract, capacity) for graph in graphs.values()}
    if len(limits) != 1:
        raise ValueError("target and predict must use the same logical context limit")


def cache_ports(graph):
    """Expand cache names for the package's pipeline sharing declarations."""
    ports = set()
    for entry in graph["inputs"]:
        repeat = entry.get("repeat")
        count = physical_dimension(repeat["count"], graph["dims"]) if repeat else 1
        for index in range(count):
            for port in entry.get("tensors", [entry]):
                if port.get("role") != "kv_cache":
                    continue
                name = port["name"]
                if repeat:
                    name = name.replace("{" + repeat["var"] + "}", str(index))
                ports.add(name)
    return ports


def validate_cache_sharing(pipeline, graphs):
    """Each predict KV input imports exactly one explicitly connected target KV input."""
    prefill, predict, _ = pipeline["stages"]
    sources = cache_ports(graphs[prefill["graph"]])
    destinations = cache_ports(graphs[predict["graph"]])
    imports = {name: 0 for name in destinations}
    for link in pipeline.get("sharing", []):
        if link["to"]["stage"] != predict["id"]:
            continue
        source, destination = link["from"]["inputs"], link["to"]["inputs"]
        if len(source) != len(destination):
            raise ValueError("sharing input arrays must have the same length")
        for donor, borrower in zip(source, destination):
            if borrower not in destinations:
                continue
            if link["from"]["stage"] != prefill["id"] or donor not in sources:
                raise ValueError("predict KV must import a declared target KV input")
            imports[borrower] += 1
    if not imports or any(count != 1 for count in imports.values()):
        raise ValueError("every predict KV input must have exactly one target sharing source")


def validate_wiring(manifest, config):
    """Check the supported DFlash package layout before writing the MSL file."""
    graphs = {graph["id"]: graph for graph in manifest["graphs"]}
    pipeline = next(entry for entry in manifest["pipelines"] if entry["id"] == manifest["model"]["task"])
    generation = manifest.get("generation", {})
    if not isinstance(generation, dict):
        raise ValueError("generation must be an object")
    stages = pipeline["stages"]
    layout = [(graphs[stage["graph"]]["kind"], stage["iterate"], stage.get("when")) for stage in stages]
    expected = [("dflash_target", "per_chunk", None), ("dflash_predict", "per_step", None),
                ("dflash_target", "per_step", None)]
    if layout != expected or stages[0]["graph"] != stages[2]["graph"]:
        raise ValueError("expected prefill, predict and verify stages for the target/predict pair")
    for stage in stages[1:]:
        if graphs[stage["graph"]]["gears"][stage["gear"]]["seq"] != config["block_size"]:
            raise ValueError("predict and verify stage gears must match the compiled block size")
    validate_cache_sharing(pipeline, graphs)


def _collect_files(target, draft, merged, manifest):
    """Resolve every declared resource and decide its compression policy."""
    files = []
    for name in resources(manifest):
        root = merged if name.startswith("target_inject/") else draft if name.startswith("draft/") else target
        source = root / name
        if not source.is_file():
            raise FileNotFoundError(source)
        compress = 0 if source.suffix in (".omc", ".weight") or "embedding" in name else 1
        files.append((name, str(source), compress))
    return files


def package(target, draft, merged, output, manifest_path):
    """Publish a complete V2 MSL only after all resources have been checked."""
    if output.exists():
        raise FileExistsError(output)
    config = json.loads((draft / "dflash.json").read_text(encoding="utf-8"))
    if config["version"] != 6 or config["quantization"] != "s16s4" or config["cache_layout"] != "NZ":
        raise ValueError("expected DFlash v6 S16S4 NZ compiled resources")
    contract = json.loads((merged / "target_inject/merge.json").read_text(encoding="utf-8"))
    if contract.get("kind") != "dflash_target_inject" or contract.get("config") != config:
        raise ValueError("merged graph must have been exported with this exact draft configuration")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_capacity(manifest, config, contract)
    validate_wiring(manifest, config)
    files = _collect_files(target, draft, merged, manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive staging directory prevents races and never replaces another export.
    staging = output.parent / (output.name + ".staging")
    staging.mkdir()
    declaration = staging / "manifest.json"
    declaration.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    files.append(("manifest.json", str(declaration), 1))
    staged = staging / "model.msl"
    pack(str(staged), {}, files)
    os.link(staged, output)
    staged.unlink()
    return declaration


def main():
    """Package already compiled resources, never relabel old OMC files as merged."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-resources", type=Path, required=True)
    parser.add_argument("--draft-resources", type=Path, required=True)
    parser.add_argument("--merged-resources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="Generated manifest for these compiled graphs")
    args = parser.parse_args()
    print(package(args.target_resources, args.draft_resources, args.merged_resources, args.output, args.manifest))


if __name__ == "__main__":
    main()
