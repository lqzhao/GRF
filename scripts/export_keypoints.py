"""Export all predicted camera-frame landmarks in manifest order."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from grf.cli import read_manifest
from grf.io import load_config
from grf.robots import RobotKinematics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "urdf", "manifest", "results", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stage", choices=("initial", "cycle1", "final"), default="final")
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = load_config(args.config)
    fk = RobotKinematics(args.urdf, "cpu", config.robot, config.baxter_geometry)
    arrays = []
    for row in read_manifest(args.manifest):
        record = json.loads((args.results / (row["id"] + ".json")).read_text(encoding="utf-8"))
        state = record["stages"][args.stage]
        with torch.no_grad():
            base = fk.keypoints_base(torch.tensor(state["q_rad"], dtype=torch.float32)).numpy()
        camera = base @ np.asarray(state["rotation_C_B"], np.float64).T + np.asarray(state["translation_C_B_m"], np.float64)
        arrays.append(camera)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    keypoints = np.stack(arrays)
    np.save(args.output, keypoints, allow_pickle=False)
    print(json.dumps({"frames": len(arrays), "shape": list(keypoints.shape), "output": str(args.output)}))


if __name__ == "__main__":
    main()
