# Input format and coordinate conventions

## Camera and units

- Joint angles: radians.
- Points, translations, and depth: metres.
- Camera coordinates: OpenCV convention, with x right, y down, and z forward.
- Pixel coordinates: `(u,v) = (column,row)` in the full observation image.
- `rotation_C_B` and `translation_C_B_m` map the URDF root frame to the camera:
  `point_camera = rotation_C_B @ point_robot + translation_C_B_m`.
- `K` is the full-image 3×3 zero-skew pinhole camera matrix. Masks, depth, and keypoints
  must use the same image coordinates; undo any frontend crop/resize first.

## Observation archive

Use NumPy `.npz` with `allow_pickle=False` compatible arrays.

| Field | Shape | Meaning |
|---|---|---|
| `mask` | `[H,W]` | Predicted foreground support, finite values in `[0,1]` |
| `K` | `[3,3]` | Camera intrinsics |
| `depth_m` | `[H,W]` | Predicted depth in metres |
| `depth_confidence` | `[H,W]`, optional | Nonnegative point-sampling confidence |
| `keypoints_uv` | `[K,2]`, optional | Initializer's predicted image keypoints |
| `keypoint_confidence` | `[K]`, optional | Nonnegative image-keypoint weights |

`robot_mask` is accepted as an alias for `mask`; supply one name only.
Image keypoints and their confidence weights must be provided together and
are required when the configuration's `keypoint_weight` is positive.

For an initializer that filters keypoints before PnP, export its selected
confidence weights in the full landmark order, setting unselected entries to
zero. The 2D observations are predictions, not projections of ground truth.

Instead of `depth_m`, a precomputed foreground cloud can be supplied:

| Field | Shape | Meaning |
|---|---|---|
| `points_camera` | `[N,3]` | Foreground camera-frame points, in metres |
| `pixels_uv` | `[N,2]` | Corresponding full-image pixels |
| `confidence` | `[N]`, optional | Nonnegative point-sampling confidence |

Do not combine this representation with `depth_m`. Invalid or behind-camera
points are removed, while the original foreground mask is retained. At least
16 valid foreground depth points are needed for refinement. Missing confidence
defaults to uniform weights.

## Initial state

The initializer JSON contains:

| Field | Shape |
|---|---|
| `q_rad` | `[active_joint_count]` |
| `rotation_C_B` | `[3,3]` |
| `translation_C_B_m` | `[3]` |

All entries must be finite. `rotation_C_B` must be a proper rotation matrix.
The coordinate domain and limits come from the supplied URDF.

## Robot conventions

Run `grf inspect --robot ROBOT --urdf FILE` to print the exact joint and
keypoint link order expected by the selected robot.

### Panda

- Root: `panda_link0`.
- Active angles: `panda_joint1` through `panda_joint6`.
- Physical chain also contains `panda_joint7`.
- Landmark links: `panda_link0`, `panda_link2`, `panda_link3`, `panda_link4`,
  `panda_link6`, `panda_link7`, `panda_hand`.

### KUKA iiwa

- Root: `iiwa_link_0`.
- Active angles: `iiwa_joint_1` through `iiwa_joint_6`.
- Physical chain also contains `iiwa_joint_7`.
- Landmark links: `iiwa_link_0` through `iiwa_link_7`.

### Baxter

- Root: `torso`.
- Active angle order:
  `right_s0, left_s0, right_s1, left_s1, right_e0, left_e0, right_e1, left_e1,
  right_w0, left_w0, right_w1, left_w1`.
- Physical chain additionally contains `right_w2, left_w2`, in that order.
- Landmark order starts at `torso`, then interleaves right/left links for
  `upper_shoulder, lower_shoulder, upper_elbow, lower_elbow, upper_forearm,
  lower_forearm, wrist, hand` (17 landmarks in total).

The omitted terminal axial angles are fixed to zero in reported states and
keypoint evaluation. Small bounded terminal angles can be used internally when
optimizing mesh alignment.

With `baxter_geometry: "manufacturer"`, the left-shoulder origin is
`(0.055695, 0, 0.011038)` metres, matching the
[manufacturer's description](https://github.com/RethinkRobotics/baxter_common/blob/master/baxter_description/urdf/baxter.urdf).
This is applied only to an in-memory URDF copy. Initial camera pose and
refinement must use the same geometry convention.

## Outputs and evaluation order

Each result contains:

- `status` and `reason`.
- `stages.initial`, `stages.cycle1`, and `stages.final`, each with the same joint
  and pose fields as the initializer, plus objective diagnostics.
- `optimizer` diagnostics and optional histories.
- `config`, `sample_index`, `runtime_seconds`, and input/code `provenance` hashes.

Batch output filenames are manifest IDs. Keypoint export follows manifest row
order, independently of processing/shard completion order. Ground-truth arrays
must use exactly that order and the robot-specific landmark convention above.

The default ADD-AUC reproduces the released threshold-grid convention:

```python
thresholds = numpy.arange(0.0, 0.1, 0.00001)
cdf = numpy.mean(add_errors[:, None] <= thresholds[None, :], axis=0)
auc_percent = numpy.trapz(cdf, dx=0.00001) / 0.1 * 100
```

`grf.metrics` computes the same quantity using sorted errors to avoid allocating
an `[N,10000]` comparison matrix. An infinite ADD error contributes zero AUC
and stays in the denominator; NaN inputs are rejected. Because this grid omits
the final 100 mm endpoint, even a zero-error set has grid AUC 99.99 rather than
100. The `exact` option includes the full integration interval.
