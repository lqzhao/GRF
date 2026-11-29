"""URDF kinematics, coordinate conventions, and articulated link geometry."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytorch_kinematics as pk
from scipy.spatial.transform import Rotation
import torch
import trimesh
from pytorch3d.structures import Meshes


@dataclass(frozen=True)
class RobotSpec:
    name: str
    root: str
    tips: tuple[str, ...]
    links: tuple[str, ...]
    joints: tuple[str, ...]
    active_count: int
    keypoint_indices: tuple[int, ...]


def robot_spec(name: str) -> RobotSpec:
    if name == "panda":
        links = tuple(f"panda_link{i}" for i in range(8)) + ("panda_hand",)
        return RobotSpec(name, links[0], (links[-1],), links,
                         tuple(f"panda_joint{i}" for i in range(1, 8)),
                         6, (0, 2, 3, 4, 6, 7, 8))
    if name == "kuka":
        links = tuple(f"iiwa_link_{i}" for i in range(8))
        return RobotSpec(name, links[0], (links[-1],), links,
                         tuple(f"iiwa_joint_{i}" for i in range(1, 8)),
                         6, tuple(range(8)))
    if name == "baxter":
        parts = ("s0", "s1", "e0", "e1", "w0", "w1", "w2")
        links = ("torso",) + tuple(
            f"{side}_{part}"
            for part in ("upper_shoulder", "lower_shoulder", "upper_elbow",
                         "lower_elbow", "upper_forearm", "lower_forearm",
                         "wrist", "hand") for side in ("right", "left"))
        joints = tuple(f"{side}_{p}" for p in parts for side in ("right", "left"))
        return RobotSpec(name, "torso", ("right_hand", "left_hand"),
                         links, joints, 12, tuple(range(17)))
    raise ValueError(f"Unknown robot: {name}")


class RobotKinematics:
    def __init__(self, urdf_path: Path, device, robot: str, baxter_geometry="source"):
        self.spec = robot_spec(robot)
        self.active_count = self.spec.active_count
        self.fixed_count = len(self.spec.joints) - self.active_count
        text = Path(urdf_path).read_bytes()
        if baxter_geometry not in {"source", "manufacturer"}:
            raise ValueError("Unknown Baxter geometry variant")
        if robot == "baxter" and baxter_geometry == "manufacturer":
            # Manufacturer constant, independently verified against:
            # https://github.com/RethinkRobotics/baxter_common/blob/master/baxter_description/urdf/baxter.urdf
            # Apply to an in-memory copy; preserve the input URDF file.
            document = ET.fromstring(text)
            origin = next(j for j in document.findall("joint")
                          if j.get("name") == "left_s0").find("origin")
            original = np.fromstring(origin.get("xyz"), sep=" ")
            factory = np.array([.055695, 0., .011038])
            if not (np.allclose(original, 0) or np.allclose(original, factory)):
                raise ValueError("Unrecognized Baxter left-shoulder origin")
            origin.set("xyz", "0.055695 0 0.011038")
            text = ET.tostring(document)
        self.chains = [pk.build_serial_chain_from_urdf(text, tip, self.spec.root)
                       .to(dtype=torch.float32, device=device) for tip in self.spec.tips]
        for chain in self.chains:
            if not set(chain.get_joint_parameter_names()) <= set(self.spec.joints):
                raise ValueError("Unexpected joint names in robot chain")
        elements = {j.get("name"): j for j in ET.fromstring(text).findall("joint")}
        self.limits = torch.tensor([
            [float(elements[n].find("limit").get(k)) for k in ("lower", "upper")]
            for n in self.spec.joints], dtype=torch.float32, device=device)

    def expand(self, q: torch.Tensor) -> torch.Tensor:
        if q.shape[-1] != self.active_count:
            raise ValueError(f"{self.spec.name} expects {self.active_count} active joints")
        return torch.cat((q, q.new_zeros((*q.shape[:-1], self.fixed_count))), -1)

    def link_transforms(self, q: torch.Tensor):
        if q.ndim != 2 or q.shape[1] != len(self.spec.joints):
            raise ValueError("Expected a batch of physical joint vectors")
        transforms = {}
        for chain in self.chains:
            order = [self.spec.joints.index(n) for n in chain.get_joint_parameter_names()]
            transforms.update(chain.forward_kinematics(q[:, order], end_only=False))
        matrices = torch.stack([transforms[n].get_matrix() for n in self.spec.links], 1)
        return matrices[..., :3, :3], matrices[..., :3, 3]

    def keypoints_base(self, q: torch.Tensor):
        _, t = self.link_transforms(self.expand(q)[None])
        return t[0, list(self.spec.keypoint_indices)]


def _mesh_path(filename: str, urdf_path: Path) -> Path:
    if filename.startswith("package://"):
        package, relative = filename[len("package://"):].split("/", 1)
        for ancestor in urdf_path.parents:
            candidate = ancestor / relative if ancestor.name == package else ancestor / package / relative
            if candidate.is_file():
                return candidate
    else:
        candidate = urdf_path.parent / filename
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Cannot resolve URDF mesh {filename}")


def link_meshes(urdf_path: Path, spec: RobotSpec, geometry_kind="collision"):
    if geometry_kind not in {"collision", "visual"}:
        raise ValueError("Expected collision or visual URDF geometry")
    links = {e.get("name"): e for e in ET.parse(urdf_path).getroot().findall("link")}
    for name in spec.links:
        geometries = []
        elements = links[name].findall(geometry_kind)
        if not elements and geometry_kind == "visual":
            elements = links[name].findall("collision")
        for collision in elements:
            geometry = collision.find("geometry")
            mesh = geometry.find("mesh")
            cylinder, sphere, box = (geometry.find(t) for t in ("cylinder", "sphere", "box"))
            if mesh is not None:
                path = _mesh_path(mesh.get("filename"), urdf_path)
                # Public Baxter collision meshes also ship STL equivalents.
                # Avoid an optional COLLADA parser without altering the mesh frame.
                if path.suffix.lower() == ".dae" and path.with_suffix(".STL").is_file():
                    path = path.with_suffix(".STL")
                loaded = trimesh.load(path, force="mesh", process=False)
                loaded.vertices *= np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            elif cylinder is not None:
                loaded = trimesh.creation.cylinder(float(cylinder.get("radius")),
                                                   float(cylinder.get("length")), sections=32)
            elif sphere is not None:
                loaded = trimesh.creation.icosphere(subdivisions=2, radius=float(sphere.get("radius")))
            elif box is not None:
                loaded = trimesh.creation.box(np.fromstring(box.get("size"), sep=" "))
            else:
                raise ValueError(f"Unsupported collision geometry for {name}")
            origin = collision.find("origin")
            if origin is not None:
                r = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" "))
                loaded.vertices = r.apply(loaded.vertices) + np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            geometries.append(loaded)
        if not geometries:
            raise ValueError(f"No collision geometry for {name}")
        yield trimesh.util.concatenate(geometries)


class RobotMeshModel:
    def __init__(self, fk, urdf_path: Path, config, device):
        self.fk, self.device = fk, device
        self.vertices_local, self.faces_local = [], []
        triangles, triangle_links, global_faces = [], [], []
        offset = 0
        for i, mesh in enumerate(link_meshes(urdf_path, fk.spec,
                                            getattr(config,"mesh_geometry","collision"))):
            vertices = np.asarray(mesh.vertices, dtype=np.float32).copy()
            faces = np.asarray(mesh.faces, dtype=np.int64).copy()
            if len(faces) > config.max_faces_per_link:
                import open3d as o3d
                source = o3d.geometry.TriangleMesh(
                    o3d.utility.Vector3dVector(vertices.astype(np.float64)),
                    o3d.utility.Vector3iVector(faces.astype(np.int32)),
                )
                # Binary STL stores independent vertices per triangle. Weld
                # exact duplicates first, or the decimator deletes disconnected
                # triangles instead of collapsing edges of the actual surface.
                source.remove_duplicated_vertices()
                source.remove_degenerate_triangles()
                source.remove_duplicated_triangles()
                simplified = source.simplify_quadric_decimation(config.max_faces_per_link)
                vertices = np.asarray(simplified.vertices, dtype=np.float32).copy()
                faces = np.asarray(simplified.triangles, dtype=np.int64).copy()
            self.vertices_local.append(torch.tensor(vertices, device=device))
            self.faces_local.append(torch.tensor(faces, device=device))
            global_faces.append(torch.tensor(faces + offset, device=device))
            offset += len(vertices)
            triangles.append(vertices[faces].astype(np.float64))
            triangle_links.append(np.full(len(faces), i, dtype=np.int64))
        self.faces_global = torch.cat(global_faces)
        triangles = np.concatenate(triangles)
        links = np.concatenate(triangle_links)
        areas = .5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                             triangles[:, 2] - triangles[:, 0]), axis=1)
        rng = np.random.default_rng(config.seed)
        chosen = rng.choice(len(areas), config.surface_points, p=areas / areas.sum())
        a, b = np.sqrt(rng.random(len(chosen))), rng.random(len(chosen))
        weights = np.stack((1-a, a*(1-b), a*b), 1)
        points = (triangles[chosen] * weights[..., None]).sum(1).astype(np.float32)
        self.surface_local = torch.tensor(points, device=device)
        self.surface_link = torch.tensor(links[chosen], device=device)

    def geometry(self, q):
        r, t = self.fk.link_transforms(q[None])
        vertices = [v @ r[0, i].T + t[0, i] for i, v in enumerate(self.vertices_local)]
        mesh = Meshes(verts=[torch.cat(vertices)], faces=[self.faces_global])
        surface = torch.einsum("nij,nj->ni", r[0, self.surface_link], self.surface_local) + t[0, self.surface_link]
        return mesh, surface
