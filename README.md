# GRF: Monocular Robot State Refinement via Geometric Feedback

GRF refines an articulated robot's joint angles and robot-to-camera pose using
fixed depth and foreground predictions. The current state is rendered into a
geometric reference; bounded articulation and pose updates renew this reference
over two feedback rounds. Refinement requires no additional training.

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

## Acknowledgements

GRF uses [PyTorch3D](https://github.com/facebookresearch/pytorch3d),
[pytorch_kinematics](https://github.com/UM-ARM-Lab/pytorch_kinematics),
[Trimesh](https://github.com/mikedh/trimesh), and
[Open3D](https://github.com/isl-org/Open3D). Frontend models and robot assets
remain governed by their respective projects' licenses.

The GRF source code is released under the [MIT License](LICENSE).
