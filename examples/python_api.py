"""Use the Python API with externally prepared observations and an initializer."""
import argparse
from pathlib import Path

from grf import RefinementPipeline
from grf.io import load_config, load_initial_state, load_observations, write_json
from grf.robots import robot_spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "urdf", "observations", "initial", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    config = load_config(args.config)
    observation = load_observations(args.observations)
    initial = load_initial_state(args.initial, robot_spec(config.robot).active_count)
    pipeline = RefinementPipeline(args.urdf, config, args.device)
    result = pipeline.refine(observation, initial, sample_index=0)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
