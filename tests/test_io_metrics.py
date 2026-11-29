import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from grf.cli import main, provenance, read_manifest, run_sample
from grf.io import load_config, load_initial_state, load_observations, unproject_depth
from grf.metrics import add_auc, add_errors
from grf.pipeline import RefinementPipeline
from grf.refinement import GRFConfig


class MetricTests(unittest.TestCase):
    def test_auc_keeps_failed_predictions_in_denominator(self):
        self.assertAlmostEqual(add_auc([0., .05, .1, np.inf], method="exact"), 37.5)
        self.assertAlmostEqual(add_auc([0.], method="grid"), 99.99)
        self.assertEqual(add_auc([.1, np.inf]), 0.)

    def test_add_uses_all_camera_frame_keypoints(self):
        truth = np.zeros((2, 3, 3))
        predicted = truth.copy()
        predicted[0, :, 0] = .02
        predicted[1, :, 1] = .05
        np.testing.assert_allclose(add_errors(predicted, truth), [.02, .05])

    def test_nan_metrics_raise_instead_of_dropping_rows(self):
        with self.assertRaises(ValueError):
            add_auc([0., np.nan])


class InputTests(unittest.TestCase):
    def test_depth_unprojection_round_trip(self):
        K = np.array([[100., 0, 2], [0, 100., 1], [0, 0, 1]])
        mask, depth = np.ones((3, 5)), np.full((3, 5), 1.5)
        points, pixels, _, _ = unproject_depth(mask, depth, K)
        projected = points @ K.T
        np.testing.assert_allclose(projected[:, :2] / projected[:, 2:], pixels, atol=1.e-6)

    def test_invalid_depth_is_filtered_without_shrinking_mask(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "observations.npz"
            mask, depth = np.ones((8, 8)), np.ones((8, 8))
            depth[0, 0], depth[0, 1], depth[0, 2] = np.nan, 0., -1.
            np.savez(path, mask=mask, depth_m=depth, K=np.eye(3))
            result = load_observations(path)
            self.assertEqual(len(result["points_camera"]), 61)
            np.testing.assert_equal(result["mask"], mask)

    def test_conflicting_representations_raise(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "observations.npz"
            np.savez(path, mask=np.ones((8, 8)), depth_m=np.ones((8, 8)),
                     points_camera=np.zeros((0, 3)), pixels_uv=np.zeros((0, 2)), K=np.eye(3))
            with self.assertRaises(ValueError):
                load_observations(path)

    def test_initializer_requires_proper_rotation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "initial.json"
            path.write_text(json.dumps({"q_rad": [0.] * 6, "rotation_C_B": np.zeros((3, 3)).tolist(), "translation_C_B_m": [0, 0, 1]}))
            with self.assertRaises(ValueError):
                load_initial_state(path, 6)

    def test_pack_command_generates_valid_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            np.save(root / "mask.npy", np.ones((8, 8)))
            np.save(root / "depth.npy", np.ones((8, 8)))
            (root / "K.json").write_text(json.dumps({"K": np.eye(3).tolist()}))
            with contextlib.redirect_stdout(io.StringIO()):
                main(["pack", "--mask", str(root / "mask.npy"), "--depth", str(root / "depth.npy"),
                      "--intrinsics", str(root / "K.json"), "--output", str(root / "packed.npz")])
            self.assertEqual(len(load_observations(root / "packed.npz")["points_camera"]), 64)


class ManifestAndPipelineTests(unittest.TestCase):
    def test_manifest_rejects_duplicate_or_escaping_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.jsonl"
            for ids in (("same", "same"), ("../escape",)):
                path.write_text("\n".join(json.dumps({"id": s, "observations": "a.npz", "initial": "a.json"}) for s in ids))
                with self.assertRaises(ValueError):
                    read_manifest(path)

    def test_manifest_preserves_explicit_global_sampling_index(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.jsonl"
            path.write_text(json.dumps({"id": "frame", "observations": "a.npz", "initial": "a.json", "sample_index": 73}))
            self.assertEqual(read_manifest(path)[0]["sample_index"], 73)

    def test_unusable_initialization_is_preserved_as_finite_float64(self):
        config = GRFConfig.for_robot("kuka")
        pipeline = RefinementPipeline("unused.urdf", config, "cpu")
        initial = {"q_rad": np.zeros(6), "rotation_C_B": np.eye(3), "translation_C_B_m": np.array([0., 0., 1.e100])}
        obs = {"mask": np.ones((8, 8)), "points_camera": np.empty((0, 3))}
        result = pipeline.refine(obs, initial)
        self.assertEqual(result["reason"], "initializer_not_float32_representable")
        self.assertEqual(result["stages"]["final"]["translation_C_B_m"][2], 1.e100)
        self.assertIsNone(pipeline._refiner)

    def test_resume_checks_input_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            urdf = root / "robot.urdf"
            urdf.write_text("<robot name='unused'/>")
            config = GRFConfig.for_robot("kuka")
            pipeline = RefinementPipeline(urdf, config, "cpu")
            initial = root / "initial.json"
            initial.write_text(json.dumps({"q_rad": [0.] * 6, "rotation_C_B": np.eye(3).tolist(), "translation_C_B_m": [0, 0, 1]}))
            obs = root / "observations.npz"
            np.savez(obs, mask=np.zeros((8, 8)), depth_m=np.ones((8, 8)), K=np.eye(3))
            output = root / "result.json"
            base = provenance(config, urdf)
            self.assertEqual(run_sample(pipeline, obs, initial, output, 0, base), "retained_initial")
            self.assertEqual(run_sample(pipeline, obs, initial, output, 0, base, resume=True), "cached")
            initial.write_text(initial.read_text().replace("1]", "2]"))
            with self.assertRaises(ValueError):
                run_sample(pipeline, obs, initial, output, 0, base, resume=True)


if __name__ == "__main__":
    unittest.main()
