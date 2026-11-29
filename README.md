# GRF: Monocular Robot State Refinement via Geometric Feedback

GRF refines an articulated robot's joint angles and robot-to-camera pose using
fixed depth and foreground predictions. The current state is rendered into a
geometric reference; bounded articulation and pose updates renew this reference
over two feedback rounds. Refinement requires no additional training.

This repository contains the refinement backend, URDF geometry handling,
command-line tools, evaluation metrics, and examples. It supports Panda, KUKA
iiwa, and Baxter. Dataset files, pretrained weights, robot meshes, and prediction
caches are supplied externally.

## Installation

The tested environment is Linux, Python 3.10, PyTorch 2.4.1 with CUDA 12.1,
and PyTorch3D 0.7.8. A CUDA-capable GPU is recommended for refinement.

From the repository root:

```bash
conda create -n grf python=3.10 -y
conda activate grf

python -m pip install torch==2.4.1 torchvision==0.19.1 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt

# Build the PyTorch3D revision used by the numerical backend.
python -m pip install --no-build-isolation \
  "git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47"
python -m pip install -e . --no-deps

grf --help
```

Building CUDA extensions requires a matching CUDA toolkit, including `nvcc`,
and a C++ compiler. Follow the official [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/)
and [PyTorch3D installation guide](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md)
when selecting another supported environment. If the toolkit is outside the
compiler's search path, set `CUDA_HOME` to its installation directory.

## External inputs

Each frame needs:

1. An initial joint vector and robot-root-to-camera transform.
2. Camera intrinsics and a predicted foreground mask.
3. Predicted metric depth, or an already unprojected foreground point cloud.
4. The robot's URDF and all referenced mesh assets.

The KUKA and Baxter configurations also use the initializer's predicted 2D
keypoints and confidence weights. Their exact ordering is documented in
[the input format](docs/input_format.md).

Compatible frontend projects include [RoboPEPP](https://github.com/raktimgg/RoboPEPP)
for initialization, [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)
for depth, and [RobotSeg](https://github.com/showlab/RobotSeg) for foreground masks.
Run these projects with their own dependencies and externally downloaded weights,
then export the arrays described below. GRF keeps these predictions fixed during
refinement. Metric-depth conversion should follow the depth model's instructions;
all depth values passed to GRF must be in metres.

For the supported robot conventions, the [RoboPEPP URDF directory](https://github.com/raktimgg/RoboPEPP/tree/main/urdfs)
provides the corresponding descriptions and meshes. Keep its relative directory
structure intact so `package://` and relative mesh references remain resolvable.
Store these assets outside this repository, or in the ignored `external/` directory.

```bash
grf inspect --robot kuka --urdf external/urdfs/iiwa_description/urdf/iiwa7.urdf \
  --check-meshes
```

## Refine one frame

Prepare an observation archive with the following NumPy fields:

```python
import numpy as np

np.savez_compressed(
    "observations.npz",
    mask=predicted_mask,                 # [H,W], values in [0,1]
    depth_m=predicted_metric_depth,       # [H,W], metres
    K=camera_intrinsics,                 # [3,3], full-image pixel coordinates
    keypoints_uv=predicted_keypoints,     # [K,2], needed when keypoint_weight > 0
    keypoint_confidence=keypoint_weights, # [K], needed when keypoint_weight > 0
)
```

Alternatively, package existing arrays with the CLI:

```bash
grf pack --mask predicted_mask.npy --depth predicted_depth_m.npy \
  --intrinsics camera.json --keypoints predicted_keypoints.json \
  --output observations.npz
```

Here `camera.json` contains `{"K": [[...], [...], [...]]}`, and the keypoint
file contains `keypoints_uv` and `keypoint_confidence`. Omit the keypoint fields
for a configuration with `keypoint_weight: 0.0`.

Save the initializer as `initial.json`. For KUKA, its schema is:

```json
{
  "q_rad": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  "rotation_C_B": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
  "translation_C_B_m": [0.0, 0.0, 1.5]
}
```

These numbers illustrate the format; replace them with the initializer's output.
Run refinement using the external robot assets:

```bash
grf refine --config configs/kuka.json \
  --urdf external/urdfs/iiwa_description/urdf/iiwa7.urdf \
  --observations observations.npz --initial initial.json \
  --device cuda:0 --output outputs/frame.json
```

The JSON output contains `initial`, `cycle1`, and `final` states under `stages`,
optimizer diagnostics, the configuration, and input/code hashes. The final
joint vector is `stages.final.q_rad`; the transform uses
`stages.final.rotation_C_B` and `stages.final.translation_C_B_m`.

Empty masks, insufficient valid depth, or numerically unusable initializers
retain the initial state with `status: "retained_initial"` and an explicit
`reason`. These frames remain in the output. Malformed input files raise errors.

## Batch processing

Use a JSONL manifest with one object per frame. Paths are relative to the
manifest file:

```json
{"id":"000001","observations":"observations/000001.npz","initial":"initial/000001.json"}
{"id":"000002","observations":"observations/000002.npz","initial":"initial/000002.json"}
```

```bash
grf batch --config configs/kuka.json \
  --urdf external/urdfs/iiwa_description/urdf/iiwa7.urdf \
  --manifest data/test.jsonl --device cuda:0 --output outputs/kuka

# Resume only outputs whose inputs, code, configuration, and sample index match.
grf batch --config configs/kuka.json \
  --urdf external/urdfs/iiwa_description/urdf/iiwa7.urdf \
  --manifest data/test.jsonl --device cuda:0 --output outputs/kuka --resume
```

For multiple GPUs, run one process per shard with the same manifest and output
directory. For example, use `--shard-index 0 --num-shards 2 --device cuda:0`
and `--shard-index 1 --num-shards 2 --device cuda:1`. Sampling uses the original
manifest row index, so sharding does not change a frame's random seed. An
explicit nonnegative `sample_index` can also be stored in each manifest row.

## Robot configurations

| Configuration | Active joint angles | Evaluated keypoints | Predicted 2D keypoints |
|---|---:|---:|---|
| `configs/panda.json` | 6 | 7 | Optional; weight is zero |
| `configs/kuka.json` | 6 | 8 | Required; weight is 0.5 |
| `configs/baxter.json` | 12 | 17 | Required; weight is 0.5 |

The Panda configuration uses geometric evidence and the original sample-based
association test. The KUKA and Baxter configurations use distinct-link
association, first-step acceptance checks, and predicted 2D keypoints. All use
the balanced rendering pyramid and two feedback rounds. A `smoke` profile is
available for checking integration at lower rendering resolution; its results
should be reported with that profile.

Baxter joint angles are interleaved right/left by joint, rather than grouped by
arm. Its configuration uses the manufacturer's left-shoulder origin in an
in-memory URDF copy; the input file is never modified. See
[coordinate conventions](docs/input_format.md#robot-conventions) for the full order.

## Evaluation

Export predicted camera-frame keypoints in manifest order:

```bash
python scripts/export_keypoints.py --config configs/kuka.json \
  --urdf external/urdfs/iiwa_description/urdf/iiwa7.urdf \
  --manifest data/test.jsonl --results outputs/kuka \
  --stage final --output outputs/kuka_keypoints.npy
```

Given ground-truth keypoints with the same `[N,K,3]` shape and ordering:

```bash
grf evaluate --predicted outputs/kuka_keypoints.npy \
  --ground-truth data/ground_truth_keypoints_m.npy \
  --output outputs/metrics.json
```

Coordinates must be in metres. The default ADD-AUC uses the released
0.01 mm threshold grid over `[0,100 mm)`. `--auc-method exact` instead evaluates
the continuous empirical integral. Failed predictions remain in the denominator.
Annotation loading is confined to this evaluation step.

The complete KUKA/Baxter evaluation with frozen RoboPEPP initializations produced:

| Dataset | Frames | Initial ADD-AUC | GRF ADD-AUC | Gain (pp) |
|---|---:|---:|---:|---:|
| KUKA Photo | 5,999 | 76.38 | 76.84 | +0.46 |
| KUKA DR | 5,997 | 71.13 | 71.39 | +0.26 |
| Baxter DR | 5,982 | 41.19 | 41.77 | +0.58 |

## Python API

```python
from grf import RefinementPipeline
from grf.io import load_config, load_initial_state, load_observations

config = load_config("configs/kuka.json")
pipeline = RefinementPipeline("external/urdfs/iiwa_description/urdf/iiwa7.urdf", config)
observation = load_observations("observations.npz")
initial = load_initial_state("initial.json", joint_count=6)
result = pipeline.refine(observation, initial, sample_index=0)
```

`examples/python_api.py` provides a complete runnable version.

## Tests and source layout

```bash
python -m unittest discover -s tests -v
python scripts/check_release.py
```

Tests create their small fixtures at runtime and require no dataset or weights.

```text
configs/             Robot-specific numerical configurations
docs/                Input schema and coordinate conventions
examples/            Python API example
scripts/             Keypoint export and release-content checks
src/grf/             Refinement, geometry, association, I/O, CLI, and metrics
tests/               Input, geometry, and numerical regression tests
```

## Citation and acknowledgements

```bibtex
@misc{zhao2026grf,
  title={GRF: Monocular Robot State Refinement via Geometric Feedback},
  author={Zhao, Linqing and Wang, Yihan and Sun, Shuofeng and Lu, Jiwen and Yan, Haibin},
  year={2026},
  note={Manuscript}
}
```

GRF uses [PyTorch3D](https://github.com/facebookresearch/pytorch3d),
[pytorch_kinematics](https://github.com/UM-ARM-Lab/pytorch_kinematics),
[Trimesh](https://github.com/mikedh/trimesh), and
[Open3D](https://github.com/isl-org/Open3D). Frontend models and robot assets
remain governed by their respective projects' licenses.

The GRF source code is released under the [MIT License](LICENSE).
