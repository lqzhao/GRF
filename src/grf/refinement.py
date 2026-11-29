#!/usr/bin/env python3
"""Geometric Refinement with Feedback for articulated robot states."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from pytorch3d.ops import knn_points
from pytorch3d.renderer import (
    BlendParams,
    MeshRasterizer,
    MeshRenderer,
    PerspectiveCameras,
    RasterizationSettings,
    SoftSilhouetteShader,
)
from pytorch3d.structures import Meshes
from scipy.ndimage import distance_transform_edt


from .robots import RobotKinematics, RobotMeshModel, robot_spec
from .association import associate_links


@dataclass(frozen=True)
class GRFConfig:
    """Numerical settings with explicit robot, surface, and observation variants."""

    robot: str = "panda"
    baxter_geometry: str = "source"
    association_mode: str = "distinct_link"
    gate_first_q: bool = False
    keypoint_weight: float = 0.
    keypoint_scale_px: float = 4.
    mesh_geometry: str = "collision"
    profile: str = "balanced"
    q_steps_per_level: int = 24
    surface_points: int = 3072
    observed_points: int = 1536
    max_faces_per_link: int = 800
    faces_per_pixel: int = 8
    boundary_clip_full_px: float = 25.0
    mask_weight: float = 0.70
    boundary_weight: float = 0.25
    q_prior_weight: float = 0.10
    q_prior_sigma_deg: Tuple[float, ...] = (15., 25., 25., 25., 8., 8.)
    terminal_joint_prior_sigma_deg: float = 30.0
    link_cloud_weight: float = 0.45
    link_cloud_scale_m: float = 0.02
    assignment_max_m: float = 0.055
    assignment_margin_m: float = 0.0015
    cloud_trim_fraction: float = 0.80
    base_joint_trust_deg: Tuple[float, ...] = (1.5, 3., 3., 3., 1.5, 1.5)
    probe_deg: float = 0.25
    trust_floor_deg: float = 0.15
    ray_count: int = 384
    validation_fraction: float = 0.30
    t_steps: int = 18
    t_lr: float = 0.08
    t_max_rotation_deg: float = 0.50
    t_max_translation_xy_m: float = 0.002
    t_max_translation_z_m: float = 0.003
    contour_weight: float = 1.0
    anchor_weight: float = 0.08
    anchor_max_rms_px: float = 4.0
    consensus_min_relative_improvement: float = 0.003
    second_q_trust_scale: float = 0.25
    second_t_bound_scale: float = 0.50
    second_q_min_objective_improvement: float = 0.002
    second_q_min_contour_improvement: float = 0.001
    candidate_alphas: Tuple[float, ...] = (0., .25, .5, 1.)
    seed: int = 0

    @classmethod
    def for_robot(cls, robot: str, **kwargs):
        robot_spec(robot)
        defaults = cls()
        # Baxter is interleaved right/left by joint, not two concatenated arms.
        trust = (tuple(v for v in defaults.base_joint_trust_deg for _ in range(2))
                 if robot == "baxter" else defaults.base_joint_trust_deg)
        sigma = (tuple(v for v in defaults.q_prior_sigma_deg for _ in range(2))
                 if robot == "baxter" else defaults.q_prior_sigma_deg)
        return cls(robot=robot, **{
            "base_joint_trust_deg": trust,
            "q_prior_sigma_deg": sigma,
            **kwargs,
        })

    def validate(self) -> None:
        active = robot_spec(self.robot).active_count
        if self.association_mode not in {"legacy", "distinct_link"}:
            raise ValueError("Unknown association mode")
        if self.keypoint_weight < 0 or self.keypoint_scale_px <= 0:
            raise ValueError("Invalid image-keypoint loss settings")
        if self.mesh_geometry not in {"collision", "visual"}:
            raise ValueError("Unknown URDF surface representation")
        if self.profile not in {"smoke", "balanced", "accurate"}:
            raise ValueError(f"unknown profile: {self.profile}")
        if len(self.base_joint_trust_deg) != active:
            raise ValueError("base_joint_trust_deg must match the active joint count")
        if len(self.q_prior_sigma_deg) != active:
            raise ValueError("q_prior_sigma_deg must match the active joint count")
        if self.q_steps_per_level <= 0 or self.t_steps <= 0:
            raise ValueError("optimization step counts must be positive")
        if not 0. < self.cloud_trim_fraction <= 1.:
            raise ValueError("cloud_trim_fraction must be in (0, 1]")


@dataclass(frozen=True)
class RenderConfig:
    scales: Tuple[Tuple[int, int], ...]
    renderer_sigma: Tuple[float, ...]
    renderer_gamma: Tuple[float, ...]
    q_lr: Tuple[float, ...]
    faces_per_pixel: int


def render_config(profile: str, image_hw: Tuple[int, int],
                  faces_per_pixel: int) -> RenderConfig:
    """Build an aspect-ratio preserving rendering pyramid."""
    height, width = image_hw
    if profile == "smoke":
        long_sides = (168,)
        sigma = gamma = (1.e-4,)
        q_lr = (.010,)
    elif profile == "balanced":
        long_sides = (252, 504)
        sigma = gamma = (5.e-5, 1.e-5)
        q_lr = (.020, .008)
    elif profile == "accurate":
        long_sides = (168, 336, 504)
        sigma = gamma = (1.e-4, 5.e-5, 1.e-5)
        q_lr = (.030, .015, .0075)
    else:
        raise ValueError(f"unknown profile: {profile}")
    scale = max(height, width)
    sizes = tuple((max(2, round(height * side / scale)),
                   max(2, round(width * side / scale))) for side in long_sides)
    return RenderConfig(sizes, sigma, gamma, q_lr, faces_per_pixel)


@dataclass
class Observation:
    mask: torch.Tensor
    points_camera: torch.Tensor
    pixels_uv: torch.Tensor
    confidence: torch.Tensor
    ray_points_camera: torch.Tensor
    ray_pixels_uv: torch.Tensor
    ray_confidence: torch.Tensor
    K: torch.Tensor
    image_hw: Tuple[int, int]
    keypoints_uv: torch.Tensor | None = None
    keypoint_confidence: torch.Tensor | None = None


@dataclass
class InitialState:
    joint_angles: torch.Tensor
    rotation: torch.Tensor
    translation: torch.Tensor


@dataclass
class PoseState:
    physical_joint_angles: torch.Tensor
    rotation: torch.Tensor
    translation: torch.Tensor
    loss: float
    components: Dict[str, float]

    def detached(self) -> "PoseState":
        return PoseState(
            self.physical_joint_angles.detach().clone(), self.rotation.detach().clone(),
            self.translation.detach().clone(), float(self.loss),
            dict(self.components),
        )


@dataclass
class RefinementResult:
    initial: PoseState
    cycle1: PoseState
    final: PoseState
    q1_info: Dict[str, object]
    t1_info: Dict[str, object]
    q2_info: Dict[str, object]
    t2_info: Dict[str, object]
    config: Dict[str, object] = field(default_factory=dict)


def preserve_empty_joint_intervals(limits: torch.Tensor, current: torch.Tensor):
    """Retain the supplied coordinate if its local/URDF intersection is empty."""
    lower, upper = limits[:, 0], limits[:, 1]
    infeasible = lower > upper
    lower = torch.where(infeasible, current, lower)
    upper = torch.where(infeasible, current, upper)
    frozen = torch.where(infeasible)[0].detach().cpu().tolist()
    return torch.stack((lower, upper), 1), frozen


def q_to_raw(q: torch.Tensor, limits: torch.Tensor) -> torch.Tensor:
    width = limits[:, 1] - limits[:, 0]
    normalized = 2. * (q - limits[:, 0]) / width.clamp_min(1.e-12) - 1.
    normalized = torch.where(width > 0, normalized, torch.zeros_like(normalized))
    return torch.atanh(normalized.clamp(-1. + 1.e-5, 1. - 1.e-5))


def raw_to_q(raw: torch.Tensor, limits: torch.Tensor) -> torch.Tensor:
    normalized = .5 * (torch.tanh(raw) + 1.)
    return limits[:, 0] + normalized * (limits[:, 1] - limits[:, 0])


def skew(vector: torch.Tensor) -> torch.Tensor:
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(3, 3)


def so3_exp(rotation_vector: torch.Tensor) -> torch.Tensor:
    theta2 = (rotation_vector * rotation_vector).sum()
    theta = torch.sqrt(theta2.clamp_min(1.e-16))
    small = theta2 < 1.e-8
    a = torch.where(small, 1. - theta2 / 6. + theta2 * theta2 / 120.,
                    torch.sin(theta) / theta)
    b = torch.where(small, .5 - theta2 / 24. + theta2 * theta2 / 720.,
                    (1. - torch.cos(theta)) / theta2.clamp_min(1.e-16))
    matrix = skew(rotation_vector)
    identity = torch.eye(3, device=rotation_vector.device,
                         dtype=rotation_vector.dtype)
    return identity + a * matrix + b * (matrix @ matrix)


def se3_left_update(rotation_vector: torch.Tensor, translation_twist: torch.Tensor,
                    rotation_anchor: torch.Tensor,
                    translation_anchor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    theta2 = (rotation_vector * rotation_vector).sum()
    theta = torch.sqrt(theta2.clamp_min(1.e-16))
    small = theta2 < 1.e-8
    b = torch.where(small, .5 - theta2 / 24. + theta2 * theta2 / 720.,
                    (1. - torch.cos(theta)) / theta2.clamp_min(1.e-16))
    c = torch.where(
        small, 1. / 6. - theta2 / 120. + theta2 * theta2 / 5040.,
        (theta - torch.sin(theta)) /
        (theta2.clamp_min(1.e-16) * theta),
    )
    matrix = skew(rotation_vector)
    identity = torch.eye(3, device=rotation_vector.device,
                         dtype=rotation_vector.dtype)
    delta_rotation = so3_exp(rotation_vector)
    V = identity + b * matrix + c * (matrix @ matrix)
    rotation = delta_rotation @ rotation_anchor
    translation = delta_rotation @ translation_anchor + V @ translation_twist
    return rotation, translation


class MaskRenderer:
    def __init__(self, K: torch.Tensor, source_hw: Tuple[int, int],
                 config: RenderConfig, device: torch.device):
        self.renderers: List[MeshRenderer] = []
        source_h, source_w = source_hw
        for level, (height, width) in enumerate(config.scales):
            sx, sy = width / source_w, height / source_h
            camera = PerspectiveCameras(
                focal_length=torch.tensor(
                    [[-float(K[0, 0]) * sx, -float(K[1, 1]) * sy]],
                    device=device,
                ),
                principal_point=torch.tensor(
                    [[float(K[0, 2]) * sx, float(K[1, 2]) * sy]],
                    device=device,
                ),
                in_ndc=False,
                image_size=torch.tensor([[height, width]], device=device),
                device=device,
            )
            blend = BlendParams(sigma=config.renderer_sigma[level],
                                gamma=config.renderer_gamma[level])
            settings = RasterizationSettings(
                image_size=(height, width),
                blur_radius=math.log(1. / 1.e-4 - 1.) * blend.sigma,
                faces_per_pixel=config.faces_per_pixel,
                max_faces_per_bin=100000,
            )
            self.renderers.append(MeshRenderer(
                rasterizer=MeshRasterizer(cameras=camera,
                                          raster_settings=settings),
                shader=SoftSilhouetteShader(blend_params=blend),
            ))

    def render(self, mesh: Meshes, rotation: torch.Tensor,
               translation: torch.Tensor, level: int) -> torch.Tensor:
        rgba = self.renderers[level](
            meshes_world=mesh, R=rotation.T[None], T=translation[None],
        )
        return rgba[0, ..., 3].clamp(0., 1.)


@dataclass
class PyramidTarget:
    mask: torch.Tensor
    outside_distance: torch.Tensor
    inside_distance: torch.Tensor


def build_targets(mask: torch.Tensor, source_hw: Tuple[int, int],
                  render: RenderConfig, clip_full_px: float) -> List[PyramidTarget]:
    source_h, source_w = source_hw
    output = []
    for height, width in render.scales:
        resized = F.interpolate(mask[None, None], (height, width),
                                mode="nearest")[0, 0]
        binary = resized.detach().cpu().numpy() > .5
        if not binary.any() or binary.all():
            raise RuntimeError("degenerate robot mask")
        full_scale = .5 * (height / source_h + width / source_w)
        clip = max(1., clip_full_px * full_scale)
        outside = np.clip(distance_transform_edt(~binary), 0., clip) / clip
        inside = np.clip(distance_transform_edt(binary), 0., clip) / clip
        output.append(PyramidTarget(
            resized,
            torch.from_numpy(outside.astype(np.float32)).to(mask.device),
            torch.from_numpy(inside.astype(np.float32)).to(mask.device),
        ))
    return output


class ConditionalRefiner:
    """Shared differentiable geometry used by the q and T conditional steps."""

    def __init__(self, fk: RobotKinematics, mesh: RobotMeshModel,
                 global_limits: torch.Tensor, config: GRFConfig):
        self.fk, self.mesh, self.global_limits, self.config = (
            fk, mesh, global_limits, config,
        )
        self.render_config: RenderConfig | None = None
        self.renderer: MaskRenderer | None = None
        self.targets: List[PyramidTarget] = []
        self.observation: Observation | None = None
        self.q_reference: torch.Tensor | None = None
        self.local_limits: torch.Tensor | None = None
        self.point_links: torch.Tensor | None = None
        self.assigned_fraction = 0.
        self.ray_uv: torch.Tensor | None = None

    def bind(self, observation: Observation, q6: torch.Tensor,
             rotation: torch.Tensor, translation: torch.Tensor) -> torch.Tensor:
        q7 = self.fk.expand(q6)
        self.observation = observation
        self.render_config = render_config(
            self.config.profile, observation.image_hw,
            self.config.faces_per_pixel,
        )
        self.renderer = MaskRenderer(
            observation.K, observation.image_hw, self.render_config,
            observation.mask.device,
        )
        self.targets = build_targets(
            observation.mask, observation.image_hw, self.render_config,
            self.config.boundary_clip_full_px,
        )
        self.q_reference = q7.detach()
        return q7

    def set_observability_rays(self, observation: Observation, seed: int) -> None:
        points = observation.ray_points_camera
        valid = torch.isfinite(points).all(1) & (points[:, 2] > .05)
        indices = torch.where(valid)[0].cpu().numpy()
        if len(indices) < 16:
            raise RuntimeError("not enough valid camera-space points")
        confidence = observation.ray_confidence[valid].detach().cpu().numpy()
        weights = np.maximum(confidence, 0.) + 1.e-6
        weights /= weights.sum()
        rng = np.random.default_rng(seed)
        count = min(self.config.ray_count, len(indices))
        chosen = rng.choice(indices, count, replace=False, p=weights)
        rng.shuffle(chosen)
        validation = max(16, round(count * self.config.validation_fraction))
        train = chosen[validation:]
        if len(train) < 8:
            train = chosen
        self.ray_uv = observation.ray_pixels_uv[torch.as_tensor(
            train, device=points.device, dtype=torch.long,
        )]

    @staticmethod
    def _float_parts(parts: Dict[str, torch.Tensor]) -> Dict[str, float]:
        return {key: float(value.detach().cpu()) for key, value in parts.items()}

    def initialize_link_assignments(self, q7: torch.Tensor,
                                    rotation: torch.Tensor,
                                    translation: torch.Tensor) -> None:
        assert self.observation is not None
        if self.config.link_cloud_weight == 0:
            self.point_links = torch.full((len(self.observation.points_camera),), -1,
                                          dtype=torch.long, device=q7.device)
            self.assigned_fraction = 0.
            return
        with torch.no_grad():
            _, surface_base = self.mesh.geometry(q7)
            surface_camera = surface_base @ rotation.T + translation
            if self.config.association_mode == "distinct_link":
                self.point_links = associate_links(
                    self.observation.points_camera, surface_camera,
                    self.mesh.surface_link, self.config.assignment_max_m,
                    self.config.assignment_margin_m,
                )
                self.assigned_fraction = float((self.point_links >= 0).float().mean().cpu())
                return
            found = knn_points(self.observation.points_camera[None],
                               surface_camera[None], K=2)
            distance = torch.sqrt(found.dists[0].clamp_min(1.e-12))
            surface_index = found.idx[0, :, 0]
            labels = self.mesh.surface_link[surface_index].clone()
            confident = (
                (distance[:, 0] <= self.config.assignment_max_m)
                & ((distance[:, 1] - distance[:, 0])
                   >= self.config.assignment_margin_m)
            )
            labels[~confident] = -1
            self.point_links = labels
            self.assigned_fraction = float(confident.float().mean().cpu())

    def _link_cloud_loss(self, q7: torch.Tensor, rotation: torch.Tensor,
                         translation: torch.Tensor) -> torch.Tensor:
        assert self.observation is not None and self.point_links is not None
        if self.config.link_cloud_weight == 0:
            return q7.new_zeros(())
        _, surface_base = self.mesh.geometry(q7)
        surface_camera = surface_base @ rotation.T + translation
        total = surface_camera.new_zeros(())
        count = 0
        for link in range(len(self.mesh.vertices_local)):
            observed = self.observation.points_camera[self.point_links == link]
            surface = surface_camera[self.mesh.surface_link == link]
            if len(observed) < 6 or len(surface) < 8:
                continue
            distance = torch.sqrt(knn_points(
                observed[None], surface[None], K=1,
            ).dists[0, :, 0].clamp_min(1.e-12))
            keep = max(1, math.ceil(self.config.cloud_trim_fraction * len(distance)))
            normalized = (
                torch.sort(distance).values[:keep]
                / self.config.link_cloud_scale_m
            )
            robust = torch.where(normalized < 1., .5 * normalized.square(),
                                 normalized - .5)
            total = total + robust.sum()
            count += len(robust)
        return total / max(count, 1)

    def loss(self, q7: torch.Tensor, rotation: torch.Tensor,
             translation: torch.Tensor, level: int) -> Tuple[
                 torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        assert self.renderer is not None and self.q_reference is not None
        mesh, _ = self.mesh.geometry(q7)
        alpha = self.renderer.render(mesh, rotation, translation, level)
        target = self.targets[level]
        eps = 1.e-6
        intersection = (alpha * target.mask).sum()
        union = alpha.sum() + target.mask.sum() - intersection
        silhouette = 1. - (intersection + eps) / (union + eps)
        outside = (
            alpha * (1. - target.mask) * target.outside_distance
        ).sum() / alpha.sum().clamp_min(eps)
        missing = (
            (1. - alpha) * target.mask * target.inside_distance
        ).sum() / target.mask.sum().clamp_min(eps)
        boundary = outside + missing
        q_delta = q7 - self.q_reference
        sigma = torch.deg2rad(torch.tensor(
            self.config.q_prior_sigma_deg, device=q7.device,
            dtype=q7.dtype,
        ))
        q_prior = (q_delta[:self.fk.active_count] / sigma).square().mean() + (
            q_delta[self.fk.active_count:] / math.radians(self.config.terminal_joint_prior_sigma_deg)
        ).square().mean()
        link_cloud = self._link_cloud_loss(q7, rotation, translation)
        total = (
            self.config.mask_weight * silhouette
            + self.config.boundary_weight * boundary
            + self.config.q_prior_weight * q_prior
            + self.config.link_cloud_weight * link_cloud
        )
        image_keypoints = q7.new_zeros(())
        if self.config.keypoint_weight:
            image_keypoints = self._image_keypoint_loss(q7, rotation, translation)
            total = total + self.config.keypoint_weight * image_keypoints
        return total, {
            "total": total, "silhouette": silhouette,
            "boundary": boundary, "q_prior": q_prior,
            "link_cloud": link_cloud,
            "image_keypoints": image_keypoints,
        }, alpha

    def _image_keypoint_loss(self, q7, rotation, translation):
        assert self.observation is not None
        target = self.observation.keypoints_uv
        weights = self.observation.keypoint_confidence
        if target is None or weights is None:
            raise ValueError("Image-keypoint refinement requires predicted UV/confidence inputs")
        uv = self.project_keypoints(q7[:self.fk.active_count], rotation, translation)
        residual = torch.linalg.vector_norm(uv-target, dim=1)/self.config.keypoint_scale_px
        robust = torch.where(residual < 1., .5*residual.square(), residual-.5)
        weights = weights.clamp_min(0.)
        return (robust*weights).sum()/weights.sum().clamp_min(1.e-8)

    def state(self, q7: torch.Tensor, rotation: torch.Tensor,
              translation: torch.Tensor, level: int) -> PoseState:
        with torch.no_grad():
            total, parts, _ = self.loss(q7, rotation, translation, level)
        return PoseState(q7, rotation, translation, float(total),
                         self._float_parts(parts)).detached()

    def optimize_q(self, state: PoseState, steps: int, phase: str) -> Tuple[
            PoseState, List[Dict[str, float]]]:
        assert self.local_limits is not None and self.render_config is not None
        current, history = state.detached(), []
        for level in range(len(self.render_config.scales)):
            raw = q_to_raw(current.physical_joint_angles, self.local_limits).detach().requires_grad_(True)
            optimizer = torch.optim.Adam([raw], lr=self.render_config.q_lr[level])
            best = self.state(current.physical_joint_angles, current.rotation, current.translation, level)
            for step in range(steps):
                optimizer.zero_grad(set_to_none=True)
                q7 = raw_to_q(raw, self.local_limits)
                total, _, _ = self.loss(q7, current.rotation, current.translation, level)
                if not torch.isfinite(total):
                    break
                total.backward()
                torch.nn.utils.clip_grad_norm_([raw], 10.)
                optimizer.step()
                candidate = self.state(
                    raw_to_q(raw, self.local_limits), current.rotation,
                    current.translation, level,
                )
                history.append({
                    "phase": phase, "level": level, "step": step + 1,
                    **candidate.components,
                })
                if candidate.loss < best.loss:
                    best = candidate
            current = best
        return current, history

    def _depth_at_rays(self, q7: torch.Tensor, rotation: torch.Tensor,
                       translation: torch.Tensor, level: int) -> torch.Tensor:
        assert self.renderer is not None and self.observation is not None
        assert self.ray_uv is not None
        mesh, _ = self.mesh.geometry(q7)
        rasterizer = self.renderer.renderers[level].rasterizer
        fragments = rasterizer(meshes_world=mesh, R=rotation.T[None],
                               T=translation[None])
        zbuffer = fragments.zbuf[0, ..., 0]
        source_h, source_w = self.observation.image_hw
        height, width = zbuffer.shape
        x = self.ray_uv[:, 0] * (width / source_w)
        y = self.ray_uv[:, 1] * (height / source_h)
        grid = torch.stack((2. * x / max(width - 1, 1) - 1.,
                            2. * y / max(height - 1, 1) - 1.), -1)
        return F.grid_sample(
            zbuffer[None, None], grid.view(1, -1, 1, 2),
            mode="bilinear", padding_mode="zeros", align_corners=True,
        )[0, 0, :, 0]

    @torch.no_grad()
    def observable_trust(self, q7: torch.Tensor, rotation: torch.Tensor,
                         translation: torch.Tensor) -> Tuple[
                             torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.render_config is not None
        level = len(self.render_config.scales) - 1
        epsilon = math.radians(self.config.probe_deg)
        sensitivity = []
        for joint in range(self.fk.active_count):
            positive, negative = q7.clone(), q7.clone()
            positive[joint] += epsilon
            negative[joint] -= epsilon
            zp = self._depth_at_rays(positive, rotation, translation, level)
            zn = self._depth_at_rays(negative, rotation, translation, level)
            valid = (zp > .05) & (zn > .05)
            value = (
                torch.sqrt(((zp[valid] - zn[valid]) / (2. * epsilon)).square().mean())
                if int(valid.sum()) >= 8 else zp.new_zeros(())
            )
            sensitivity.append(value)
        sensitivity = torch.stack(sensitivity)
        positive = sensitivity[sensitivity > 0]
        normalizer = (
            torch.quantile(positive, .75).clamp_min(1.e-8)
            if len(positive) else sensitivity.new_tensor(1.)
        )
        observability = (sensitivity / normalizer).clamp(0., 1.)
        base = sensitivity.new_tensor(self.config.base_joint_trust_deg)
        trust = self.config.trust_floor_deg + (
            base - self.config.trust_floor_deg
        ) * torch.sqrt(observability)
        return trust, sensitivity, observability

    def project_keypoints(self, q6: torch.Tensor, rotation: torch.Tensor,
                          translation: torch.Tensor) -> torch.Tensor:
        assert self.observation is not None
        base = self.fk.keypoints_base(q6)
        camera = base @ rotation.T + translation
        homogeneous = camera @ self.observation.K.T
        return homogeneous[:, :2] / homogeneous[:, 2:3].clamp_min(1.e-4)


class GRFRefiner:
    """Public single-frame q-T-q-T method."""

    def __init__(self, urdf_path: Path,
                 device: torch.device | str = "cuda",
                 config: GRFConfig | None = None):
        self.device = torch.device(device)
        self.config = config or GRFConfig()
        self.config.validate()
        self.fk = RobotKinematics(urdf_path, self.device, self.config.robot,
                                  self.config.baxter_geometry)
        self.global_limits = self.fk.limits
        self.mesh = RobotMeshModel(
            self.fk, urdf_path, self.config, self.device,
        )
        self.conditional = ConditionalRefiner(
            self.fk, self.mesh, self.global_limits, self.config,
        )

    def _validate(self, observation: Observation, initial: InitialState) -> None:
        if initial.joint_angles.shape != (self.fk.active_count,):
            raise ValueError("initial q must match the robot active joint count")
        if initial.rotation.shape != (3, 3):
            raise ValueError("initial rotation must have shape [3,3]")
        if initial.translation.shape != (3,):
            raise ValueError("initial translation must have shape [3]")
        if observation.mask.shape != observation.image_hw:
            raise ValueError("mask and image_hw disagree")
        if observation.points_camera.ndim != 2 or observation.points_camera.shape[1] != 3:
            raise ValueError("points_camera must have shape [N,3]")
        if observation.pixels_uv.shape != (len(observation.points_camera), 2):
            raise ValueError("pixels_uv must have shape [N,2]")
        if self.config.keypoint_weight:
            count = len(self.fk.spec.keypoint_indices)
            if observation.keypoints_uv is None or observation.keypoints_uv.shape != (count, 2):
                raise ValueError("Predicted keypoints must match the robot's landmark order")
            if observation.keypoint_confidence is None or observation.keypoint_confidence.shape != (count,):
                raise ValueError("Keypoint confidence must have shape [landmark_count]")
            if not torch.isfinite(observation.keypoints_uv).all() or not torch.isfinite(observation.keypoint_confidence).all():
                raise ValueError("Predicted keypoints/confidence must be finite")

    def _q_step(self, observation: Observation, q6: torch.Tensor,
                rotation: torch.Tensor, translation: torch.Tensor,
                seed: int) -> Tuple[torch.Tensor, Dict[str, object]]:
        engine = self.conditional
        q7 = engine.bind(observation, q6, rotation, translation)
        engine.set_observability_rays(observation, seed)
        engine.initialize_link_assignments(q7, rotation, translation)
        trust, sensitivity, observability = engine.observable_trust(
            q7, rotation, translation,
        )
        trust7 = torch.deg2rad(torch.cat((trust, trust.new_full((self.fk.fixed_count,), .05))))
        engine.local_limits = torch.stack((
            torch.maximum(self.global_limits[:, 0], q7 - trust7),
            torch.minimum(self.global_limits[:, 1], q7 + trust7),
        ), 1)
        engine.local_limits, frozen = preserve_empty_joint_intervals(engine.local_limits, q7)
        assert engine.render_config is not None
        initial = engine.state(q7, rotation, translation,
                               len(engine.render_config.scales) - 1)
        final, history = engine.optimize_q(
            initial, self.config.q_steps_per_level, "q1",
        )
        selected_q = final.physical_joint_angles[:self.fk.active_count]
        acceptance = {}
        if self.config.gate_first_q:
            mask0 = initial.components["silhouette"] + .25 * initial.components["boundary"]
            candidates = []
            for alpha in self.config.candidate_alphas:
                q = q6 + alpha * (selected_q-q6)
                state = engine.state(self.fk.expand(q), rotation, translation,
                                     len(engine.render_config.scales)-1)
                mask = state.components["silhouette"] + .25 * state.components["boundary"]
                objective_gain = (initial.loss-state.loss)/max(abs(initial.loss), 1.e-9)
                contour_gain = (mask0-mask)/max(abs(mask0), 1.e-9)
                valid = alpha == 0. or (
                    objective_gain >= self.config.second_q_min_objective_improvement
                    and contour_gain >= self.config.second_q_min_contour_improvement)
                candidates.append(dict(alpha=float(alpha), q=q, loss=state.loss,
                    objective_relative_improvement=objective_gain,
                    contour_relative_improvement=contour_gain, valid=valid))
            chosen = min((c for c in candidates if c["valid"]), key=lambda c: c["loss"])
            selected_q = chosen["q"]
            acceptance = dict(accepted=chosen["alpha"] > 0., selected_alpha=chosen["alpha"],
                candidates=[{k:v for k,v in c.items() if k != "q"} for c in candidates])
        return selected_q, {
            **acceptance,
            "frozen_infeasible_joints": frozen,
            "joint_trust_deg": trust.detach().cpu().tolist(),
            "joint_sensitivity": sensitivity.detach().cpu().tolist(),
            "joint_observability": observability.detach().cpu().tolist(),
            "assigned_fraction": engine.assigned_fraction,
            "history": history,
        }

    def _contour_terms(self, q6: torch.Tensor, rotation: torch.Tensor,
                       translation: torch.Tensor,
                       anchor_uv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        engine = self.conditional
        assert engine.renderer is not None and engine.render_config is not None
        level = len(engine.render_config.scales) - 1
        mesh, _ = engine.mesh.geometry(self.fk.expand(q6))
        alpha = engine.renderer.render(mesh, rotation, translation, level)
        target = engine.targets[level]
        eps = 1.e-6
        outside = (
            alpha * (1. - target.mask) * target.outside_distance
        ).sum() / alpha.sum().clamp_min(eps)
        missing = (
            (1. - alpha) * target.mask * target.inside_distance
        ).sum() / target.mask.sum().clamp_min(eps)
        contour = outside + missing
        uv = engine.project_keypoints(q6, rotation, translation)
        anchor = torch.sqrt(((uv - anchor_uv).square()).sum(1).mean() + eps)
        return contour, anchor

    def _t_step(self, observation: Observation, q6: torch.Tensor,
                rotation0: torch.Tensor, translation0: torch.Tensor,
                steps: int, bound_scale: float) -> Tuple[
                    Tuple[torch.Tensor, torch.Tensor], Dict[str, object]]:
        engine = self.conditional
        engine.bind(observation, q6, rotation0, translation0)
        anchor_uv = engine.project_keypoints(
            q6, rotation0, translation0,
        ).detach()
        raw_rotation = torch.zeros(3, device=self.device, requires_grad=True)
        raw_translation = torch.zeros(3, device=self.device, requires_grad=True)
        optimizer = torch.optim.Adam((raw_rotation, raw_translation),
                                     lr=self.config.t_lr)
        rotation_bound = math.radians(
            self.config.t_max_rotation_deg * bound_scale,
        )
        translation_bound = raw_translation.new_tensor((
            self.config.t_max_translation_xy_m * bound_scale,
            self.config.t_max_translation_xy_m * bound_scale,
            self.config.t_max_translation_z_m * bound_scale,
        ))

        def variables() -> Tuple[torch.Tensor, torch.Tensor]:
            return se3_left_update(
                rotation_bound * torch.tanh(raw_rotation),
                translation_bound * torch.tanh(raw_translation),
                rotation0, translation0,
            )

        with torch.no_grad():
            contour0, anchor0 = self._contour_terms(
                q6, rotation0, translation0, anchor_uv,
            )
        best = (float("inf"), rotation0.detach(), translation0.detach())
        history = []
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            rotation, translation = variables()
            contour, anchor = self._contour_terms(
                q6, rotation, translation, anchor_uv,
            )
            loss = (
                self.config.contour_weight * contour
                + self.config.anchor_weight
                * (anchor / self.config.anchor_max_rms_px).square()
            )
            if not torch.isfinite(loss):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_((raw_rotation, raw_translation), 10.)
            optimizer.step()
            with torch.no_grad():
                rotation_now, translation_now = variables()
                contour_now, anchor_now = self._contour_terms(
                    q6, rotation_now, translation_now, anchor_uv,
                )
                value = (
                    self.config.contour_weight * contour_now
                    + self.config.anchor_weight
                    * (anchor_now / self.config.anchor_max_rms_px).square()
                )
                history.append({
                    "step": step + 1, "objective": float(value),
                    "contour": float(contour_now),
                    "anchor_rms_px": float(anchor_now),
                })
                if float(value) < best[0]:
                    best = (float(value), rotation_now.detach().clone(),
                            translation_now.detach().clone())
        rotation1, translation1 = best[1], best[2]
        with torch.no_grad():
            contour1, anchor1 = self._contour_terms(
                q6, rotation1, translation1, anchor_uv,
            )
        relative = (
            (float(contour0) - float(contour1))
            / max(abs(float(contour0)), 1.e-9)
        )
        accepted = relative >= self.config.consensus_min_relative_improvement
        if not accepted:
            rotation1, translation1 = rotation0, translation0
        delta_rotation = rotation1 @ rotation0.T
        cosine = ((torch.trace(delta_rotation) - 1.) / 2.).clamp(-1., 1.)
        return (rotation1, translation1), {
            "accepted": accepted,
            "contour_before": float(contour0),
            "contour_after": float(contour1),
            "contour_relative_improvement": relative,
            "anchor_rms_px": float(anchor1),
            "rotation_delta_deg": float(torch.rad2deg(torch.acos(cosine))),
            "translation_delta_mm": float(
                1000. * torch.linalg.vector_norm(translation1 - translation0)
            ),
            "history": history,
        }

    def _second_q_step(self, observation: Observation, q6: torch.Tensor,
                       initial_q6: torch.Tensor, rotation: torch.Tensor,
                       translation: torch.Tensor, seed: int) -> Tuple[
                           torch.Tensor, Dict[str, object]]:
        engine = self.conditional
        q7 = engine.bind(observation, q6, rotation, translation)
        engine.set_observability_rays(observation, seed)
        engine.initialize_link_assignments(q7, rotation, translation)
        trust, _, observability = engine.observable_trust(
            q7, rotation, translation,
        )
        trust = trust * self.config.second_q_trust_scale
        local = torch.deg2rad(torch.cat((trust, trust.new_full((self.fk.fixed_count,), .05))))
        full = torch.deg2rad(q7.new_tensor(
            (*self.config.base_joint_trust_deg, *([.05] * self.fk.fixed_count)),
        ))
        anchor = self.fk.expand(initial_q6)
        lower = torch.maximum(
            self.global_limits[:, 0], torch.maximum(q7 - local, anchor - full),
        )
        upper = torch.minimum(
            self.global_limits[:, 1], torch.minimum(q7 + local, anchor + full),
        )
        engine.local_limits = torch.stack((lower, upper), 1)
        engine.local_limits, frozen = preserve_empty_joint_intervals(engine.local_limits, q7)
        assert engine.render_config is not None
        level = len(engine.render_config.scales) - 1
        initial = engine.state(q7, rotation, translation, level)
        steps = max(4, round(
            self.config.q_steps_per_level * self.config.second_q_trust_scale,
        ))
        proposal, history = engine.optimize_q(initial, steps, "q2")
        delta = proposal.physical_joint_angles[:self.fk.active_count] - q6

        def score(candidate_q: torch.Tensor) -> Tuple[PoseState, float]:
            candidate = engine.state(
                self.fk.expand(candidate_q),
                rotation, translation, level,
            )
            mask = (
                candidate.components["silhouette"]
                + .25 * candidate.components["boundary"]
            )
            return candidate, mask

        _, mask0 = score(q6)
        candidates = []
        for alpha in self.config.candidate_alphas:
            candidate_q = q6 + alpha * delta
            state, mask = score(candidate_q)
            objective_gain = (initial.loss - state.loss) / max(
                abs(initial.loss), 1.e-9,
            )
            contour_gain = (mask0 - mask) / max(abs(mask0), 1.e-9)
            valid = alpha == 0. or (
                objective_gain >= self.config.second_q_min_objective_improvement
                and contour_gain >= self.config.second_q_min_contour_improvement
            )
            candidates.append({
                "alpha": float(alpha), "q": candidate_q,
                "loss": state.loss,
                "objective_relative_improvement": objective_gain,
                "contour_relative_improvement": contour_gain,
                "valid": valid,
            })
        selected = min(
            (candidate for candidate in candidates if candidate["valid"]),
            key=lambda candidate: candidate["loss"],
        )
        return selected["q"], {
            "accepted": selected["alpha"] > 0.,
            "selected_alpha": selected["alpha"],
            "frozen_infeasible_joints": frozen,
            "joint_trust_deg": trust.detach().cpu().tolist(),
            "joint_observability": observability.detach().cpu().tolist(),
            "candidates": [
                {key: value for key, value in candidate.items() if key != "q"}
                for candidate in candidates
            ],
            "history": history,
        }

    def refine(self, observation: Observation, initial: InitialState,
               sample_seed: int = 0) -> RefinementResult:
        self._validate(observation, initial)
        q0 = initial.joint_angles.to(self.device, dtype=torch.float32)
        rotation0 = initial.rotation.to(self.device, dtype=torch.float32)
        translation0 = initial.translation.to(self.device, dtype=torch.float32)
        original_rotation, original_translation = rotation0.clone(), translation0.clone()
        seed = self.config.seed + int(sample_seed)

        q1, q1_info = self._q_step(
            observation, q0, rotation0, translation0, seed,
        )
        (rotation1, translation1), t1_info = self._t_step(
            observation, q1, rotation0, translation0,
            self.config.t_steps, 1.,
        )
        q2, q2_info = self._second_q_step(
            observation, q1, q0, rotation1, translation1, seed,
        )
        second_t_steps = max(4, round(self.config.t_steps * .5))
        (rotation2, translation2), t2_info = self._t_step(
            observation, q2, rotation1, translation1,
            second_t_steps, self.config.second_t_bound_scale,
        )

        engine = self.conditional
        q7_0 = engine.bind(observation, q0, original_rotation, original_translation)
        engine.initialize_link_assignments(q7_0, original_rotation, original_translation)
        assert engine.render_config is not None
        level = len(engine.render_config.scales) - 1
        initial_state = engine.state(q7_0, original_rotation, original_translation, level)
        cycle1_state = engine.state(
            self.fk.expand(q1), rotation1, translation1, level,
        )
        final_state = engine.state(
            self.fk.expand(q2), rotation2, translation2, level,
        )
        return RefinementResult(
            initial_state, cycle1_state, final_state,
            q1_info, t1_info, q2_info, t2_info,
            config=asdict(self.config),
        )


def make_observation(mask: np.ndarray, points_camera: np.ndarray,
                     pixels_uv: np.ndarray, K: np.ndarray,
                     device: torch.device | str,
                     confidence: np.ndarray | None = None,
                     max_points: int | None = None,
                     seed: int = 0, keypoints_uv: np.ndarray | None = None,
                     keypoint_confidence: np.ndarray | None = None) -> Observation:
    """Validate NumPy arrays and move a deterministic point sample to device."""
    mask = np.asarray(mask, np.float32)
    points = np.asarray(points_camera, np.float32)
    pixels = np.asarray(pixels_uv, np.float32)
    K = np.asarray(K, np.float32)
    if mask.ndim != 2 or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("expected mask [H,W] and points_camera [N,3]")
    if pixels.shape != (len(points), 2) or K.shape != (3, 3):
        raise ValueError("expected pixels_uv [N,2] and K [3,3]")
    if confidence is None:
        confidence = np.ones(len(points), np.float32)
    confidence = np.asarray(confidence, np.float32)
    if confidence.shape != (len(points),):
        raise ValueError("confidence must have shape [N]")
    ray_points, ray_pixels, ray_confidence = points, pixels, confidence
    if max_points is not None and len(points) > max_points:
        rng = np.random.default_rng(seed)
        selected = rng.choice(len(points), int(max_points), replace=False)
        points, pixels, confidence = (
            points[selected], pixels[selected], confidence[selected],
        )
    device = torch.device(device)
    return Observation(
        mask=torch.from_numpy(mask).to(device),
        points_camera=torch.from_numpy(points).to(device),
        pixels_uv=torch.from_numpy(pixels).to(device),
        confidence=torch.from_numpy(confidence).to(device),
        ray_points_camera=torch.from_numpy(ray_points).to(device),
        ray_pixels_uv=torch.from_numpy(ray_pixels).to(device),
        ray_confidence=torch.from_numpy(ray_confidence).to(device),
        K=torch.from_numpy(K).to(device),
        image_hw=tuple(map(int, mask.shape)),
        keypoints_uv=(None if keypoints_uv is None else torch.as_tensor(
            keypoints_uv,device=device,dtype=torch.float32)),
        keypoint_confidence=(None if keypoint_confidence is None else torch.as_tensor(
            keypoint_confidence,device=device,dtype=torch.float32)),
    )


def make_initial_state(joint_angles: np.ndarray, rotation: np.ndarray,
                       translation: np.ndarray,
                       device: torch.device | str) -> InitialState:
    device = torch.device(device)
    return InitialState(
        torch.as_tensor(joint_angles, device=device, dtype=torch.float32),
        torch.as_tensor(rotation, device=device, dtype=torch.float32),
        torch.as_tensor(translation, device=device, dtype=torch.float32),
    )


def _tensor_list(value: torch.Tensor) -> list:
    return value.detach().cpu().numpy().astype(np.float64).tolist()


def result_to_dict(result: RefinementResult,
                   include_history: bool = False) -> Dict[str, object]:
    def state(value: PoseState) -> Dict[str, object]:
        return {
            "q_rad": _tensor_list(value.physical_joint_angles[:len(result.config["base_joint_trust_deg"])]),
            "rotation_C_B": _tensor_list(value.rotation),
            "translation_C_B_m": _tensor_list(value.translation),
            "objective": value.loss,
            "loss_components": value.components,
        }

    optimizer = {
        "q1": result.q1_info, "t1": result.t1_info,
        "q2": result.q2_info, "t2": result.t2_info,
    }
    if not include_history:
        for key, value in list(optimizer.items()):
            cleaned = value.copy()
            cleaned.pop("history", None)
            optimizer[key] = cleaned
    return {
        "stages": {
            "initial": state(result.initial),
            "cycle1": state(result.cycle1),
            "final": state(result.final),
        },
        "optimizer": optimizer,
    }


__all__ = (
    "InitialState", "Observation", "RefinementResult", "GRFConfig",
    "GRFRefiner", "make_initial_state", "make_observation", "result_to_dict",
)
