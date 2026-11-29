import tempfile
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import torch

from grf.association import associate_links
from grf.refinement import GRFConfig, preserve_empty_joint_intervals, q_to_raw, raw_to_q, so3_exp
from grf.robots import RobotKinematics, link_meshes, robot_spec


def toy_urdf(path, robot):
    """Construct tiny primitive geometry at test runtime; no assets are stored."""
    spec = robot_spec(robot)
    root = ET.Element("robot", name="test_robot")
    for name in spec.links:
        link = ET.SubElement(root, "link", name=name)
        collision = ET.SubElement(link, "collision")
        ET.SubElement(collision, "origin", xyz="0 0 0.02", rpy="0 0 0")
        geometry = ET.SubElement(collision, "geometry")
        ET.SubElement(geometry, "box", size="0.03 0.04 0.05")

    def joint(name, parent, child, xyz, fixed=False):
        node = ET.SubElement(root, "joint", name=name, type="fixed" if fixed else "revolute")
        ET.SubElement(node, "parent", link=parent)
        ET.SubElement(node, "child", link=child)
        ET.SubElement(node, "origin", xyz=xyz, rpy="0 0 0")
        if not fixed:
            ET.SubElement(node, "axis", xyz="0 0 1")
            ET.SubElement(node, "limit", lower="-2", upper="2", effort="10", velocity="1")
    if robot == "baxter":
        for side, offset in (("right", 1), ("left", 2)):
            links = (spec.root,) + tuple(spec.links[offset::2])
            names = tuple(n for n in spec.joints if n.startswith(side + "_"))
            for i, name in enumerate(names):
                joint(name, links[i], links[i + 1], "0 0 0" if i == 0 else "0.04 0 0.1")
            joint(side + "_hand_fixed", links[-2], links[-1], "0 0 0.05", True)
    else:
        for i, name in enumerate(spec.joints):
            joint(name, spec.links[i], spec.links[i + 1], "0.04 0 0.1")
        if robot == "panda":
            joint("hand_fixed", spec.links[-2], spec.links[-1], "0 0 0.05", True)
    path.write_bytes(ET.tostring(root))
    return path


class AssociationTests(unittest.TestCase):
    def test_duplicate_samples_do_not_create_link_ambiguity(self):
        observed = torch.tensor([[0., 0., 1.]])
        surface = torch.tensor([[.001, 0., 1.], [.001, 0., 1.], [.02, 0., 1.]])
        self.assertEqual(associate_links(observed, surface, torch.tensor([0, 0, 1])).tolist(), [0])
        self.assertEqual(associate_links(observed, surface[[0, 2]], torch.tensor([0, 1])).tolist(), [0])

    def test_distinct_link_ambiguity_and_invalid_points(self):
        surface = torch.tensor([[-.001, 0., 1.], [.001, 0., 1.]])
        self.assertEqual(associate_links(torch.tensor([[0., 0., 1.]]), surface, torch.tensor([0, 1])).tolist(), [-1])
        points = torch.tensor([[float("nan"), 0., 1.], [0., 0., -1.], [0., 0., 2.]])
        self.assertEqual(associate_links(points, surface, torch.tensor([0, 1])).tolist(), [-1, -1, -1])


class NumericalTests(unittest.TestCase):
    def test_empty_joint_intersection_is_frozen_without_nan(self):
        limits = torch.tensor([[.6, .5], [-1., 1.]])
        current = torch.tensor([.4, .2])
        guarded, frozen = preserve_empty_joint_intervals(limits, current)
        self.assertEqual(frozen, [0])
        recovered = raw_to_q(q_to_raw(current, guarded), guarded)
        torch.testing.assert_close(recovered, current)

    def test_small_rotation_has_finite_gradient(self):
        value = torch.zeros(3, requires_grad=True)
        rotation = so3_exp(value)
        torch.testing.assert_close(rotation, torch.eye(3))
        rotation[0, 1].backward()
        self.assertTrue(torch.isfinite(value.grad).all())

    def test_baxter_defaults_respect_interleaved_joint_order(self):
        config = GRFConfig.for_robot("baxter")
        config.validate()
        self.assertEqual(config.base_joint_trust_deg[::2], config.base_joint_trust_deg[1::2])
        self.assertEqual(config.q_prior_sigma_deg[::2], config.q_prior_sigma_deg[1::2])


class GeometryTests(unittest.TestCase):
    def test_all_robot_conventions_have_expected_landmark_dimensions(self):
        with tempfile.TemporaryDirectory() as temp:
            for name, count in (("panda", 7), ("kuka", 8), ("baxter", 17)):
                with self.subTest(robot=name):
                    path = toy_urdf(Path(temp) / (name + ".urdf"), name)
                    fk = RobotKinematics(path, "cpu", name)
                    points = fk.keypoints_base(torch.zeros(fk.active_count))
                    self.assertEqual(tuple(points.shape), (count, 3))
                    self.assertTrue(torch.isfinite(points).all())

    def test_baxter_branches_are_independent(self):
        with tempfile.TemporaryDirectory() as temp:
            fk = RobotKinematics(toy_urdf(Path(temp) / "robot.urdf", "baxter"), "cpu", "baxter")
            q = torch.zeros(12)
            before = fk.keypoints_base(q)
            q[0] = .3
            delta = fk.keypoints_base(q) - before
            self.assertGreater(float(delta[1::2].abs().max()), .001)
            torch.testing.assert_close(delta[2::2], torch.zeros_like(delta[2::2]))

    def test_collision_origins_are_applied(self):
        with tempfile.TemporaryDirectory() as temp:
            path = toy_urdf(Path(temp) / "robot.urdf", "kuka")
            meshes = list(link_meshes(path, robot_spec("kuka")))
            for mesh in meshes:
                np.testing.assert_allclose(mesh.vertices.mean(0), [0., 0., .02], atol=1.e-8)


if __name__ == "__main__":
    unittest.main()
