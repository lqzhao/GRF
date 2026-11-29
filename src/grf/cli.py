"""Command-line entry points; paths are always supplied by the user."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re

from . import __version__


def provenance(config, urdf):
    from .io import config_sha256, file_sha256

    return {"version": __version__, "config_sha256": config_sha256(config),
            "urdf_sha256": file_sha256(urdf),
            "implementation": {p.name: file_sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}}


def run_sample(pipeline, observations_path, initial_path, output, sample_index, base, overwrite=False, resume=False, history=False):
    from .io import file_sha256, load_initial_state, load_observations, write_json
    from .robots import robot_spec

    output = Path(output)
    if output.resolve() in {Path(observations_path).resolve(), Path(initial_path).resolve()}:
        raise ValueError("Output must differ from input files")
    record_provenance = {**base, "observations_sha256": file_sha256(observations_path),
                         "initial_state_sha256": file_sha256(initial_path), "sample_index": sample_index}
    if output.exists():
        old = json.loads(output.read_text(encoding="utf-8"))
        if resume:
            if old.get("provenance") != record_provenance:
                raise ValueError(f"Cannot resume an output with different inputs, code, or configuration: {output.name}")
            return "cached"
        if not overwrite:
            raise FileExistsError(f"Output exists: {output}; use --overwrite or --resume")
    initial = load_initial_state(initial_path, robot_spec(pipeline.config.robot).active_count)
    observations = load_observations(observations_path)
    result = pipeline.refine(observations, initial, sample_index=sample_index, include_history=history)
    result["provenance"] = record_provenance
    write_json(output, result)
    return result["status"]


def run_refine(args):
    import torch
    from .io import load_config
    from .pipeline import RefinementPipeline

    torch.set_num_threads(args.threads)
    config = load_config(args.config)
    pipeline = RefinementPipeline(args.urdf, config, args.device)
    status = run_sample(pipeline, args.observations, args.initial, args.output, args.sample_index,
                        provenance(config, args.urdf), args.overwrite, args.resume, args.history)
    print(json.dumps({"status": status, "output": str(args.output)}))


def read_manifest(path):
    records, seen = [], set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict) or not {"id", "observations", "initial"} <= record.keys():
            raise ValueError(f"Manifest line {line_number} must contain id, observations, and initial")
        name = record["id"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in seen:
            raise ValueError(f"Manifest line {line_number} has an invalid or repeated ID")
        seen.add(name)
        for key in ("observations", "initial"):
            record[key] = (path.parent / record[key]).resolve()
        index = record.get("sample_index", len(records))
        if not isinstance(index, int) or index < 0:
            raise ValueError("sample_index must be a nonnegative integer")
        record["sample_index"] = index
        records.append(record)
    if not records:
        raise ValueError("Manifest is empty")
    return records


def run_batch(args):
    import torch
    from .io import load_config, write_json
    from .pipeline import RefinementPipeline

    torch.set_num_threads(args.threads)
    config = load_config(args.config)
    pipeline = RefinementPipeline(args.urdf, config, args.device)
    base = provenance(config, args.urdf)
    records = read_manifest(args.manifest)
    assigned = records[args.shard_index::args.num_shards]
    counts = {"refined": 0, "retained_initial": 0, "cached": 0}
    args.output.mkdir(parents=True, exist_ok=True)
    for i, record in enumerate(assigned):
        status = run_sample(pipeline, record["observations"], record["initial"],
            args.output / (record["id"] + ".json"), record["sample_index"], base,
            args.overwrite, args.resume, args.history)
        counts[status] += 1
        print(json.dumps({"id": record["id"], "status": status, "completed": i + 1,
                          "assigned": len(assigned), "shard": args.shard_index}), flush=True)
    summary = {"frames_in_manifest": len(records), "assigned_frames": len(assigned),
               "shard_index": args.shard_index, "num_shards": args.num_shards, "counts": counts,
               "config": asdict(config), "provenance": base}
    write_json(args.output / f"summary.shard_{args.shard_index}.json", summary)


def run_inspect(args):
    from .robots import RobotKinematics, link_meshes

    robot = RobotKinematics(args.urdf, "cpu", args.robot, args.baxter_geometry)
    result = {"robot": args.robot, "root": robot.spec.root,
              "joint_order": robot.spec.joints[:robot.active_count],
              "physical_joint_order": robot.spec.joints,
              "keypoint_link_order": [robot.spec.links[i] for i in robot.spec.keypoint_indices],
              "joint_limits_rad": robot.limits[:robot.active_count].tolist()}
    if args.check_meshes:
        result["link_mesh_faces"] = [len(m.faces) for m in link_meshes(args.urdf, robot.spec)]
    print(json.dumps(result, indent=2))


def run_pack(args):
    import numpy as np
    from .io import load_observations

    if args.output.exists() and not args.overwrite:
        raise FileExistsError("Output exists; use --overwrite")
    camera = json.loads(args.intrinsics.read_text(encoding="utf-8"))
    payload = {"mask": np.load(args.mask, allow_pickle=False), "depth_m": np.load(args.depth, allow_pickle=False),
               "K": np.asarray(camera["K"] if isinstance(camera, dict) else camera)}
    if args.keypoints:
        keypoints = json.loads(args.keypoints.read_text(encoding="utf-8"))
        if not isinstance(keypoints, dict) or set(keypoints) != {"keypoints_uv", "keypoint_confidence"}:
            raise ValueError("Keypoint JSON must contain exactly keypoints_uv and keypoint_confidence")
        payload.update(keypoints)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".npz.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **payload)
        load_observations(temporary)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps({"output": str(args.output)}))


def run_evaluate(args):
    import numpy as np
    from .io import write_json
    from .metrics import add_errors, summarize_errors

    errors = add_errors(np.load(args.predicted, allow_pickle=False), np.load(args.ground_truth, allow_pickle=False))
    summary = summarize_errors(errors, args.threshold, args.auc_method)
    if args.output:
        write_json(args.output, summary)
    print(json.dumps(summary, indent=2, allow_nan=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description="GRF: robot state refinement using geometric feedback")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, function in (("refine", run_refine), ("batch", run_batch)):
        p = commands.add_parser(command, help="Refine one frame" if command == "refine" else "Refine a JSONL manifest")
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--urdf", type=Path, required=True)
        p.add_argument("--device", default="cuda:0")
        p.add_argument("--threads", type=int, default=2)
        p.add_argument("--output", type=Path, required=True)
        group = p.add_mutually_exclusive_group()
        group.add_argument("--overwrite", action="store_true")
        group.add_argument("--resume", action="store_true")
        p.add_argument("--history", action="store_true", help="Include optimizer histories in the output")
        if command == "refine":
            p.add_argument("--observations", type=Path, required=True)
            p.add_argument("--initial", type=Path, required=True)
            p.add_argument("--sample-index", type=int, default=0)
        else:
            p.add_argument("--manifest", type=Path, required=True)
            p.add_argument("--shard-index", type=int, default=0)
            p.add_argument("--num-shards", type=int, default=1)
        p.set_defaults(function=function)
    p = commands.add_parser("inspect", help="Inspect joint and keypoint conventions in an external URDF")
    p.add_argument("--robot", choices=("panda", "kuka", "baxter"), required=True)
    p.add_argument("--urdf", type=Path, required=True)
    p.add_argument("--baxter-geometry", choices=("source", "manufacturer"), default="source")
    p.add_argument("--check-meshes", action="store_true")
    p.set_defaults(function=run_inspect)
    p = commands.add_parser("pack", help="Package external mask and metric-depth arrays")
    for name in ("mask", "depth", "intrinsics", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--keypoints", type=Path)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(function=run_pack)
    p = commands.add_parser("evaluate", help="Evaluate camera-frame keypoint arrays [N,K,3] in metres")
    p.add_argument("--predicted", type=Path, required=True)
    p.add_argument("--ground-truth", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--threshold", type=float, default=.1, help="ADD-AUC threshold in metres")
    p.add_argument("--auc-method", choices=("grid", "exact"), default="grid")
    p.set_defaults(function=run_evaluate)
    args = parser.parse_args(argv)
    if getattr(args, "threads", 1) <= 0 or getattr(args, "sample_index", 0) < 0:
        parser.error("threads must be positive and sample-index must be nonnegative")
    if args.command == "batch" and (args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards):
        parser.error("require num-shards >= 1 and 0 <= shard-index < num-shards")
    try:
        args.function(args)
    except (ValueError, OSError, ImportError) as error:
        parser.exit(2, f"grf: {error}\n")
