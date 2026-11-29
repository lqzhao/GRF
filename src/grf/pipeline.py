"""Single-frame refinement with explicit handling of unusable observations."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import time

import numpy as np
import torch

from .refinement import GRFRefiner, make_initial_state, make_observation, result_to_dict
from .robots import robot_spec


def finite_metadata(value):
    if isinstance(value, dict):
        return {k: finite_metadata(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_metadata(v) for v in value]
    return None if isinstance(value, float) and not np.isfinite(value) else value


def retained_result(initial: dict, reason: str) -> dict:
    state = {name: np.asarray(initial[name], np.float64).tolist()
             for name in ("q_rad", "rotation_C_B", "translation_C_B_m")}
    state.update(objective=None, loss_components={})
    return {"status": "retained_initial", "reason": reason,
            "stages": {name: dict(state) for name in ("initial", "cycle1", "final")}, "optimizer": {}}


class RefinementPipeline:
    """Reuse one robot model across frames; all inputs remain external arrays.

    Parameters use radians, metres, and robot-root-to-camera transformations.
    Known unusable observation cases return the initializer with a reason.
    Malformed inputs and unexpected backend errors raise exceptions.
    """

    def __init__(self, urdf_path, config, device="cuda"):
        self.urdf_path = Path(urdf_path)
        self.config = config
        config.validate()
        self.device = torch.device(device)
        self._refiner = None

    def refine(self, observations: dict, initial: dict, sample_index=0, include_history=False):
        count = robot_spec(self.config.robot).active_count
        for name, shape in (("q_rad", (count,)), ("rotation_C_B", (3, 3)), ("translation_C_B_m", (3,))):
            values = np.asarray(initial[name], np.float64)
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid initial {name}; expected finite values of shape {shape}")
        mask = observations["mask"]
        area = int((mask > .5).sum())
        reason = None
        if area < 16 or area == mask.size:
            reason = "invalid_or_degenerate_predicted_mask"
        elif len(observations["points_camera"]) < 16:
            reason = "insufficient_valid_predicted_depth"
        if any(np.max(np.abs(np.asarray(initial[name], np.float64))) > np.finfo(np.float32).max
               for name in ("q_rad", "rotation_C_B", "translation_C_B_m")):
            reason = "initializer_not_float32_representable"
        started = time.perf_counter()
        if reason:
            result = retained_result(initial, reason)
        else:
            if self._refiner is None:
                self._refiner = GRFRefiner(self.urdf_path, device=self.device, config=self.config)
            observation = make_observation(**observations, device=self.device,
                max_points=self.config.observed_points, seed=self.config.seed + int(sample_index))
            state = make_initial_state(initial["q_rad"], initial["rotation_C_B"], initial["translation_C_B_m"], self.device)
            try:
                raw = self._refiner.refine(observation, state, sample_seed=int(sample_index))
                result = result_to_dict(raw, include_history=include_history)
                result.update(status="refined", reason=None)
            except RuntimeError as error:
                if str(error) != "degenerate robot mask":
                    raise
                result = retained_result(initial, "degenerate_multiscale_foreground_support")
            if not all(np.isfinite(np.asarray(stage[name], np.float64)).all()
                       for stage in result["stages"].values()
                       for name in ("q_rad", "rotation_C_B", "translation_C_B_m")):
                result = retained_result(initial, "nonfinite_numerical_proposal")
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        result.update(runtime_seconds=time.perf_counter() - started, sample_index=int(sample_index), config=asdict(self.config))
        return finite_metadata(result)
