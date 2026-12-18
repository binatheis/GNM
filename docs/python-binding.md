# GNM v4 with the AudioRig Python binding

This guide explains how to use **GNM v4** and **GMR v4** through the Python
binding maintained by the `binatheis/GNM` fork (the AudioRig lineage). It
describes the pure-Python, NumPy-only `gnm-shape` wheel, the bundled model
files, the new image-to-parameters path, and the practical possibilities and
limits of the binding.

> **Status (2026-12-18).** The fork is synced with `google/GNM` `main`
> (`1acea7d`, including the `5713f60` prediction release), which added GNM
> v4.0 support and the official `gnm.prediction` package
> (`gnm.shape.conversion` was released at the same time). This fork
> adds the v4.0 HEAD weights to its offline wheel and packages the official
> prediction and OpenXR conversion code. The former fork-local GMR wrapper was
> removed in favour of the official implementation; see
> [GNM Prediction and GMR v4](#gnm-prediction-and-gmr-v4).

---

## 1. What this Python binding is

The fork keeps the upstream `gnm.shape` NumPy implementation and packages it
for **Blender / AudioRig**, where importing TensorFlow, JAX, or PyTorch is
undesirable. The binding is the `gnm-shape` distribution built by
[`.github/workflows/build-wheel.yml`](../.github/workflows/build-wheel.yml)
from the trimmed [`ci/wheel/pyproject.toml`](../ci/wheel/pyproject.toml).

| Item | Value |
| :--- | :--- |
| Distribution name | `gnm-shape` |
| Version | `4.0.0+audiorig.3` |
| Wheel filename | `gnm_shape-4.0.0+audiorig.3-py3-none-any.whl` |
| Import path | `gnm.shape` (kept for compatibility with upstream and AudioRig) |
| Runtime dependencies | `numpy`, `absl-py`, `etils[enp,epath]`, `immutabledict`, `jaxtyping`, `typeguard==2.13.3`, `typing-extensions` |
| Python | 3.12 or newer |
| Model versions | GNM v4.0 (primary) and GNM v3.0 (legacy compatibility) |
| Backend | NumPy GNM shape by default; prediction runtimes are optional extras |

What is **included** in the wheel:

* `gnm.shape.gnm_numpy`, the NumPy GNM backend.
* The GNM v4.0 `HEAD` weights bundled for offline loading.
* The legacy GNM v3.0 `HEAD` weights, also offline.
* Upstream model loading, data-schema, UDIM, landmarks, and semantic-sampler
  helpers that do not require TensorFlow.
* The **official upstream** `gnm.prediction` package: GLR/GMR predictors, the
  JAX fitter, model catalog/loaders, and the prediction examples.
* The official `gnm.shape.conversion` package, including the OpenXR expression
  mapper.

The **mandatory** install stays NumPy-only: importing `gnm.shape.gnm_numpy` does
not import JAX, PyTorch, TensorFlow, OpenCV, or LiteRT. The prediction and
conversion packages are present in the wheel, but their heavier runtimes are
declared as optional extras:

| Extra | Adds | Use for |
| :--- | :--- | :--- |
| `gmr` | `ai-edge-litert`, `opencv-python`, `scipy` | Official GMR/GLR inference path only |
| `predict` | `gmr` deps plus JAX, Optax, Chex, Einops, Pillow, Matplotlib, MediaPy, Pygltflib | Full `gnm.prediction` runtime, including the JAX fitter |
| `predict-all` | `predict` plus Mitsuba/Dr.Jit | Prediction examples with 3D rendering |
| `openxr` | `tensorflow`, `scipy` | `gnm.shape.conversion` OpenXR mapper (upstream currently imports TensorFlow there) |

Prediction checkpoints are **not** embedded in the wheel: GLR, GMR, and the
OpenXR mapper are downloaded and cached on first use by the official loaders.

---

## 2. Getting the wheel

### From a GitHub Release / CI artifact

The `Build core wheel` workflow runs on every push to `main` and on manual
`workflow_dispatch`. It publishes:

* the workflow artifact `gnm-shape-core-wheel`, and
* the GitHub Release `gnm-wheel-v4.0.0` (a pre-release replaced on each run).

For a Blender extension, copy the wheel into the extension's `wheels/`
directory and add it to `blender_manifest.toml`. For standalone Python:

```bash
python -m pip install "gnm_shape-4.0.0+audiorig.3-py3-none-any.whl"
```

To enable the official prediction runtime at the same time, use one of the
extras declared by the wheel:

```bash
# GMR/GLR predictors only (no JAX fitter)
python -m pip install "gnm_shape-4.0.0+audiorig.3-py3-none-any.whl[gmr]"

# Full gnm.prediction runtime (JAX fitter included)
python -m pip install "gnm_shape-4.0.0+audiorig.3-py3-none-any.whl[predict]"
```

### Building it from this checkout

The official `pyproject.toml` now lives at the repository root (upstream
moved it there). The workflow overlays the trimmed fork metadata onto that
file, builds from the root, and restores the upstream file. The same steps
locally on any OS are:

```bash
python -m pip install build
cp ci/wheel/pyproject.toml pyproject.toml   # temporary overlay
python -m build --wheel .
git restore pyproject.toml                  # restore upstream metadata
python -m pip install dist/gnm_shape-4.0.0+audiorig.3-py3-none-any.whl
python ci/wheel/smoke_test.py
```

`ci/wheel/smoke_test.py` verifies that both bundled head models load with no
network, checks the v4.0 checksum, evaluates the template, exercises bind-pose
and pose-corrective helpers, checks the UDIM accessors, and verifies that the
official prediction/conversion packages are present without importing their
heavy optional dependencies.

> Upstream `google-gnm` moved its package metadata to the root and renamed the
> distribution to `google-gnm`. This fork deliberately keeps the distribution
> name `gnm-shape` and the `gnm.shape` import path so existing AudioRig
> manifests and imports do not need to change.

---

## 3. Quick start: GNM v4 geometry

```python
import numpy as np
from gnm.shape import gnm_numpy

# Offline path provided by this fork's wheel: the v4.0 HEAD weights are
# bundled in gnm/shape/data/versions/v4_0/gnm_head.npz.
gnm = gnm_numpy.GNM.from_local(
    version=gnm_numpy.GNMMajorVersion.V4,
    variant=gnm_numpy.GNMVariant.HEAD,
)

print(gnm.version)                 # 4.0  (GNMShapeVersion.V4_0)
print(gnm.major_version)           # GNMMajorVersion.V4
print(gnm.num_vertices, gnm.identity_dim, gnm.expression_dim, gnm.num_joints)
# 17821 253 383 4

identity = np.zeros(gnm.identity_dim)       # (253,)
expression = np.zeros(gnm.expression_dim)   # (383,)
rotations = np.zeros((gnm.num_joints, 3))   # axis-angle, (4, 3)
translation = np.zeros(3)                   # metres, (3,)

vertices = gnm(identity, expression, rotations, translation)
print(vertices.shape)              # (17821, 3), float32
print(gnm.triangles.shape)         # (35324, 3)
print(gnm.quads.shape)             # (17662, 4)
```

Zero parameters reproduce `gnm.template_vertex_positions`.

### Versions, variants, and enums

The canonical names moved in upstream. Both the new names and the legacy
`gnm_numpy` aliases are available:

```python
from gnm import gnm_specs
from gnm.shape import gnm_shape_specs

gnm_specs.GNMMajorVersion.V3, gnm_specs.GNMMajorVersion.V4
gnm_shape_specs.GNMShapeVersion.V3_0, gnm_shape_specs.GNMShapeVersion.V4_0
gnm_shape_specs.GNMShapeVariant.HEAD, gnm_shape_specs.GNMShapeVariant.OPENXR_HEAD
gnm_shape_specs.GNMRemoteSource.HTTP  # also HUGGING_FACE, KAGGLE
```

`gnm_numpy.GNMMajorVersion`, `gnm_numpy.GNMVariant`, `gnm_numpy.GNMVersion`,
and `gnm_numpy.GNMRemoteSource` are aliases of the same enums and continue to
work.

* **Major version** (`V4`) selects the newest maintained minor version. Today
  `V4 -> 4.0`, `V3 -> 3.0`.
* **Full version** (`GNMShapeVersion.V4_0`) is what is stored inside a model
  file.
* **Variant** selects the topology: `HEAD` is the full head; `OPENXR_HEAD` is
  the OpenXR-oriented variant. Both are published for v3 and v4.

---

## 4. Loading models

### Offline, from the wheel

```python
gnm_v4 = gnm_numpy.GNM.from_local(
    version=gnm_numpy.GNMMajorVersion.V4,
    variant=gnm_numpy.GNMVariant.HEAD,
)
gnm_v3 = gnm_numpy.GNM.from_local(
    version=gnm_numpy.GNMMajorVersion.V3,
    variant=gnm_numpy.GNMVariant.HEAD,
)
```

`from_local` is restored by this fork as an **offline** loader: it reads the
`.npz` file shipped under `gnm/shape/data/versions/<minor>/`. It does not
download anything. The wheel bundles exactly the two `HEAD` files above. For
any other published version/variant use `from_remote` or `from_custom_file`.

### Official remote weights (all maintained versions and variants)

```python
gnm = gnm_numpy.GNM.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4,
    variant=gnm_numpy.GNMVariant.HEAD,
    source=gnm_numpy.GNMRemoteSource.HTTP,  # default; no extra SDK needed
)
```

`from_remote` resolves the official Hugging Face repositories
(`google/gnm-v3`, `google/gnm-v4`) and caches downloaded files. Options:

```python
gnm = gnm_numpy.GNM.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4,
    variant=gnm_numpy.GNMVariant.HEAD,
    source=gnm_numpy.GNMRemoteSource.HUGGING_FACE,  # uses huggingface_hub if installed
    cache_dir=r"D:\models\gnm",                     # optional cache root
    force_download=False,
)
```

* Sources: `HTTP` (direct Hugging Face CDN), `HUGGING_FACE`, and `KAGGLE`
  (the last two need `huggingface-hub` / `kagglehub`).
* The default cache is `~/.cache/gnm/models`; set `GNM_CACHE_DIR` or
  `XDG_CACHE_HOME` to change it.
* v4 URLs follow
  `https://huggingface.co/google/gnm-v4/resolve/main/v4_0/gnm_head.npz`
  (`gnm_openxr_head.npz` for `OPENXR_HEAD`).
* `force_download=True` bypasses the cache.

### A model file you already have

```python
gnm = gnm_numpy.GNM.from_custom_file(r"D:\models\gnm_head.npz")
```

The file must contain all standard GNM fields. Its stored `version` and
`variant` are read from the `.npz`; unknown extra fields are reported/warned
by upstream helpers. This is also the underlying route used by
`from_local`.

### Bundled files in this release

| File | Version | Variant | SHA-256 | In wheel |
| :--- | :---: | :---: | :--- | :---: |
| `gnm/shape/data/versions/v4_0/gnm_head.npz` | 4.0 | HEAD | `89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44` | yes |
| `gnm/shape/data/versions/v3_0/gnm_head.npz` | 3.0 | HEAD | checked against the fork's original bundled v3 file | yes |

The v4 checksum is the one published in the
[google/gnm-v4 model card](https://huggingface.co/google/gnm-v4). The
`OPENXR_HEAD` files and the 1.87 GB GMR model are **not** embedded in the
wheel.

---

## 5. Working with the model

### Parameters

| Parameter | Shape | Meaning |
| :--- | :--- | :--- |
| identity | `(253,)` | Subject identity: head (`head_*`), eyes (`eyes_*`), teeth (`teeth_*`) coefficients |
| expression | `(383,)` | Regional blendshapes: `left_eye_region_*`, `right_eye_region_*`, `lower_face_region_*`, `tongue_*`, `pupils_*` |
| rotations | `(4, 3)` | Axis-angle rotations for joints `neck`, `head`, `left_eye`, `right_eye` |
| translation | `(3,)` | Global translation in metres |

All inputs may carry leading batch dimensions, e.g. `identity` shape
`(B, 253)`, returning vertices of shape `(B, 17821, 3)`. The backend accepts
NumPy arrays; the batching rules are the upstream GNM ones.

Inspect the semantic names to edit subsets of a coefficient vector:

```python
print(gnm.identity_names)     # list of 253 names
print(gnm.expression_names)   # list of 383 names
print(gnm.joint_names)        # ['neck', 'head', 'left_eye', 'right_eye']

# Example: distribute a scalar over the "pupils" expression block.
expr = np.zeros(gnm.expression_dim)
pupil_idx = [i for i, n in enumerate(gnm.expression_names)
             if n.startswith("pupils_")]
expr[pupil_idx] = 1.0
```

v3 and v4 have the **same dimensions at 4.0** (17,821 vertices, 253 identity,
383 expression, 4 joints, 17,662 quads, 35,324 triangles, 46 vertex groups)
but their weights and coefficients are not interchangeable. Always match the
model version that produced the coefficients; GMR v4 outputs are relative to
GNM v4.0 HEAD.

### Mesh attributes and textures

```python
gnm.template_vertex_positions   # (V, 3)
gnm.template_joint_positions    # (J, 3)
gnm.triangles, gnm.quads        # face topology
gnm.triangle_uvs, gnm.quad_uvs  # legacy overlapping UVs, same unit square
gnm.triangle_uvs_udim, gnm.quad_uvs_udim  # preferred UDIM coordinates
gnm.quad_udim_tiles, gnm.triangle_udim_tiles  # 1001..1007
gnm.vertex_groups, gnm.vertex_group_names
gnm.mesh_component_names        # skin, eyes, teeth/gums, tongue...
gnm.compute_vertex_normals(vertices)  # NumPy helper
```

Prefer the UDIM accessors for texturing: each anatomical region occupies its
own tile (`1001`–`1007`) so skin, eyes, teeth, tongue, and their interiors do
not overlap in texture space. The UDIM coordinates are computed from stored
vertex groups at runtime and are not extra arrays inside the `.npz`.

### Bind pose, skinning, and AudioRig

For an external armature (the AudioRig/Blender path), evaluate the bind pose
and pose correctives separately so the armature can apply the rigid
rotations itself:

```python
bind = gnm.vertex_positions_bind_pose(identity, expression)  # (V, 3)
correctives = gnm.compute_pose_correctives(rotations)         # (V, 3)
vertices_for_armature = bind + correctives
```

At the rest pose (`rotations = 0`) this equals the template above. The raw
`skinning_weights`, `joint_regressor`, `joint_parent_indices`,
`joint_names`, and (v4) `bone_aligned_template_joint_orientations` arrays are
available for custom rigs. v4.0 adds the expected data fields for the
upstream rig work; always check `gnm.version` when an asset must be version
pinned.

### Serialization and conversion

`gnm.to_numpy_data_dict()` returns a NumPy-array dictionary suitable for
saving/reloading or for building other backends with `GNM.from_gnm(...)` (the
latter only if the corresponding backend dependencies are installed). The
fork's core wheel ships only the NumPy backend; NumPy dictionaries are the
portable interchange format here.

### Semantic sampling

The upstream semantic sampler now uses NumPy `.npz` decoders instead of
TensorFlow/Keras. The weights are included in this wheel
(`gnm/shape/data/semantic_sampler/*.npz`) and can be imported from
`gnm.shape.semantic_sampler`. AudioRig may continue to use its own ONNX
decoders; both paths exist independently.

---

## 6. v4 model release at a glance

Google published GNM v4.0 on Hugging Face in December 2026:

* **GNM v4.0** — <https://huggingface.co/google/gnm-v4>
  * `v4_0/gnm_head.npz` (HEAD, 53.8 MB)
  * `v4_0/gnm_openxr_head.npz` (OpenXR HEAD, 33.6 MB)
  * Same public NumPy API: identity (253), expression (383), 4 joints,
    17,821 vertices; UDIM recommended for textures.
* **GMR v4.0** — <https://huggingface.co/google/gmr-v4>
  * A ViT-L TIPSv2 TFLite network (`~1.87 GB`, fp32, static batch 1) that
    predicts GNM v4.0 parameters from a single **cropped** RGB face image.
* Companion v4 releases:
  [GLR v4](https://huggingface.co/google/glr-v4) (729 dense 2D landmarks with
  uncertainty) and
  [GNM OpenXR Expression Mapper v4](https://huggingface.co/google/gnm-expression-mapper-v4)
  (383 GNM expression PCA coefficients -> 68 OpenXR blendshapes).

The fork's core wheel is version-aware: `GNMMajorVersion.V4`,
`GNMShapeVersion.V4_0`, and the upstream v4 test catalog are all present.
Existing v3 callers keep working offline because the legacy file remains
bundled.

---

## 7. GNM Prediction and GMR v4

On 2026-12-17 upstream released the full **GNM Prediction** suite in commit
`5713f60` (`gnm.prediction`), together with the OpenXR conversion package
(`gnm.shape.conversion`). The fork now ships the official upstream code instead
of the small compatibility wrapper that was documented here before. The
authoritative API guide is
[gnm/prediction/README.md](../gnm/prediction/README.md); this section summarises
the parts that matter for this binding.

The suite contains four composable pieces:

* **GNM Landmarks Regressor (GLR):** `gnm.prediction.predictors.landmarks.LandmarkModel`
  predicts 729 dense 2D facial/tongue landmarks with per-point uncertainty.
  Presets: `vit_large` (~1.6 GB) and `edge_xxs` (~33 MB).
* **GNM Mesh Regressor (GMR):** `gnm.prediction.predictors.gmr.GMRModel`
  predicts identity, expression, per-joint rotations, and camera-space
  translation from a cropped face image. Preset: `vit_large` (~1.9 GB).
* **Fitter:** the JAX-based `gnm.prediction.fitter.first_order_fitter.FirstOrderFitter`
  refines GMR estimates against 2D landmarks, priors, collisions, and temporal
  constraints. It can fit one image, several images of one person, independent
  images, or video.
* **OpenXR Mapper:** `gnm.shape.conversion.openxr.openxr_conversion.OpenXRConversion`
  maps the 383-dimensional GNM v4 expression vector to 68 OpenXR blendshapes
  (63 face + 5 tongue; gaze channels are masked to zero).

### GMR output contract

`GMRModel` returns a `GMRPrediction` object directly (the official decoder
converts the TFLite `ROTMATS` outputs to axis-angle using SciPy):

| Attribute | Shape | Meaning |
| :--- | :--- | :--- |
| `identity` | `(B, 253)` | GNM v4 HEAD identity coefficients |
| `expression` | `(B, 383)` | GNM v4 HEAD expression coefficients |
| `rotations` | `(B, 4, 3)` | Axis-angle joint rotations |
| `translation` | `(B, 3)` | Camera-space root translation in metres |
| `gnm_shape_version` | enum | `GNMShapeVersion.V4_0` for this checkpoint |
| `gnm_shape_variant` | enum | `GNMShapeVariant.HEAD` for this checkpoint |
| `gnm_major_version` | property | `GNMMajorVersion.V4` for this checkpoint |

The returned arrays are NumPy `float32` arrays and keep the leading batch
dimension. The official model is exported with static batch size 1; the
official `ROIInferenceModel` machinery chunks/pads batches for you.

### Install the official prediction runtime

The core wheel does not pull in LiteRT/OpenCV/JAX. Choose the extra you need:

```bash
# GMR/GLR inference only (LiteRT, OpenCV, SciPy)
python -m pip install "gnm_shape-4.0.0+audiorig.3-py3-none-any.whl[gmr]"

# Complete official prediction suite, including the JAX fitter
python -m pip install "gnm_shape-4.0.0+audiorig.3-py3-none-any.whl[predict]"

# Optional rendering for the upstream examples
python -m pip install "gnm_shape-4.0.0+audiorig.3-py3-none-any.whl[predict-all]"

# OpenXR expression mapping (upstream currently imports TensorFlow there)
python -m pip install "gnm_shape-4.0.0+audiorig.3-py3-none-any.whl[openxr]"
```

From the repository root the same environment can be installed with the
upstream extras, e.g. `python -m pip install -e ".[predict]"` (or
`".[predict-all]"`). When installing the local wheel, if extras are not
resolved for a path argument, install the equivalent packages explicitly, for
example `pip install ai-edge-litert opencv-python scipy` for the GMR path.

The GMR checkpoint, GLR checkpoints, and OpenXR mapper are **not** bundled in
the wheel. The official loaders download them on first use and cache them in
`~/.cache/gnm/prediction/` (override with `cache_dir`, the
`GNM_PREDICTION_CACHE_DIR` environment variable, or `GNM_CACHE_DIR` for a
shared cache root). `GMRModel.from_remote(...)` accepts
`source=GNMRemoteSource.HTTP` (default), `HUGGING_FACE`, or `KAGGLE`,
`force_download=True`, `cache_dir=...`, and the backend options documented in
the upstream README.

### GMR quick start (official API)

```python
import numpy as np
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr
from gnm.prediction.predictors.core import rectangle
from gnm.shape import gnm_numpy

# Full-frame uint8 RGB image, shape (H, W, 3).
image = np.zeros((480, 640, 3), dtype=np.uint8)  # replace with a real image
x0, y0, x1, y1 = 200, 60, 420, 360               # face box from your detector

model = gmr.GMRModel.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4,
    variant=gnm_numpy.GNMVariant.HEAD,
    preset=catalog.GMRModelPreset.VIT_LARGE,
)

box = rectangle.Rectangle(top_left=(x0, y0), size=(x1 - x0, y1 - y0))
roi = model.roi_from_box(box)                 # ROI object for this model
prediction = model.predict_from_rois([image], [roi])

print(prediction.identity.shape)    # (1, 253)
print(prediction.expression.shape)  # (1, 383)
print(prediction.rotations.shape)   # (1, 4, 3), axis-angle
print(prediction.translation.shape) # (1, 3), metres, camera space

# Reconstruct the mesh with the bundled offline GNM v4.0 HEAD weights.
gnm = gnm_numpy.GNM.from_local(
    gnm_numpy.GNMMajorVersion.V4,
    gnm_numpy.GNMVariant.HEAD,
)
vertices = gnm(
    identity=prediction.identity[0],
    expression=prediction.expression[0],
    rotations=prediction.rotations[0],
    translation=prediction.translation[0],
)
print(vertices.shape)               # (17821, 3)
```

`rectangle.Rectangle` takes a top-left corner and a `(width, height)` size.
`model.roi_from_box(box)` uses the model's ROI settings and returns an `ROI`
object consumed by `predict_from_rois`. You can also call
`model.predict_from_rois([image], [roi], batch_size=N)` for explicit chunking
(within the model's static-batch constraints).

### Face detection with GLR

GMR itself is not a face detector. For full photographs the official pipeline
uses GLR (`LandmarkModel`) and the iterative detector to find a tight face box:

```python
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.detectors import iterative_detector

landmark_model = landmarks.LandmarkModel.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4,
    variant=gnm_numpy.GNMVariant.HEAD,
    preset=catalog.LandmarkModelPreset.VIT_LARGE,  # or EDGE_XXS (~33 MB)
)
detector = iterative_detector.IterativeDetector(model=landmark_model)
boxes = detector.predict_from_image(image)
if not boxes:
    raise ValueError("No face detected")
roi = model.roi_from_box(boxes[0])
prediction = model.predict_from_rois([image], [roi])
```

`SlidingWindowDetector` is the alternative recommended by upstream for small or
challenging faces (slower). Both detectors are in
`gnm.prediction.predictors.detectors`. `LandmarkModel.predict_from_image`
returns `Dense2DLandmarks` with `image_coordinates` `(B, 729, 2)` and
`image_sigmas` uncertainty estimates. If you already have a reliable external
face detector, pass its box to `roi_from_box` (as in the quick start above) and
skip GLR.

### Camera intrinsics

The second exported GMR signature accepts a pinhole intrinsics matrix in
**ROI-crop pixel space**:

```python
from gnm.prediction.predictors.core import camera

height, width = image.shape[:2]
cam_model = gmr.GMRModel.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4,
    variant=gnm_numpy.GNMVariant.HEAD,
    preset=catalog.GMRModelPreset.VIT_LARGE,
    signature="inference_with_camera_to_image",
)
intrinsics = camera.PinholeIntrinsics.from_image_sizes([(width, height)])
roi = cam_model.roi_from_box(box)
prediction = cam_model.predict_from_rois(
    [image],
    [roi],
    camera_to_image=intrinsics.crop([roi]),
)
```

The upstream helper `intrinsics.crop([roi])` transforms full-image intrinsics
to the crop space; do not pass full-frame intrinsics unchanged. Models loaded
with the default `inference` signature do not accept `camera_to_image`; pass
`signature="inference_with_camera_to_image"` when you have intrinsics.

### Fitting and OpenXR conversion

The JAX fitter and the OpenXR mapper are part of the official release. Their
complete pipelines are documented in
[gnm/prediction/README.md](../gnm/prediction/README.md). At a glance:

```python
# After installing the `predict` extra:
from gnm.prediction.fitter import first_order_fitter
from gnm.prediction.fitter.scenarios import presets
# See the official fit_gnm_to_image.py / fit_gnm_to_video.py examples for the
# full FirstOrderFitter pipeline (GLR + GMR + PnP initialization + losses).

# After installing the `openxr` extra:
from gnm.shape.conversion.openxr import openxr_conversion

conversion = openxr_conversion.OpenXRConversion.from_remote(
    gnm_numpy.GNMMajorVersion.V4
)
openxr_parameters = conversion.pca_to_openxr(prediction.expression[0])
print(openxr_parameters.shape)  # (68,), values in [0, 1]
```

The upstream conversion README also documents optional temporal
postprocessors (`SelectiveSmoothingPostprocessor`, `TonguePostprocessor`,
`EyeWinkPostprocessor`) and the reverse `openxr_to_pca` direction.

### Loading local checkpoints

```python
model = gmr.GMRModel.from_custom_dir(r"D:\models\gmr_head_v4_0")
```

The directory must contain the checkpoint plus its `metadata.json`; the
signature defaults to `metadata.default_signature` and can be overridden with
`signature=...`. The same `from_custom_dir` API exists on `LandmarkModel`.

### Important boundaries

* GMR/GLR are single-face models; they do not include a multi-person detector
  or temporal tracker by themselves. Upstream provides detectors and trackers
  around them.
* The GMR model card lists **biometric surveillance/identification** and
  **medical diagnosis** as out of scope. Respect those limits and the Apache
  2.0 license.
* GMR (~1.9 GB) and GLR vit_large (~1.6 GB) are large downloads; inference is
  heavy compared with the NumPy geometry path. Use GLR `edge_xxs` where a
  lighter landmark model is sufficient. The core geometry wheel remains
  lightweight; only install the prediction extras you need.
* The `gnm` import path for prediction code is `gnm.prediction.*`; the GNM
  shape model remains `gnm.shape.gnm_numpy`. The prediction fitter needs JAX
  and is not available with only the `gmr` extra.

## 8. Possibilities of the new stack

1. **Image -> 3D head.** GMR v4 -> identity / expression / rotations /
   translation -> GNM v4.0 HEAD -> vertices, faces, UVs, vertex groups. A
   single cropped face is enough to reconstruct a GNM-native head for
   inspection, retargeting, or offline annotation.
2. **Batch reconstruction and annotation.** Loop GMR over frames or a folder
   of crops. Outputs are plain NumPy arrays, so they can be stored alongside
   images, passed to the Blender armature path, or used to reconstruct meshes.
   The model card reports 6.00 mm root-aligned MPVE on its evaluation set.
3. **AudioRig / Blender avatars.** Passing `prediction.identity[0]`,
   `prediction.expression[0]`, `prediction.rotations[0]`, and
   `prediction.translation[0]` to `gnm(...)` produces the same vertex layout as
   any v4 GNM evaluation. Bind pose and pose correctives are available for
   driving a Blender armature; GNM's semantic sampler plus expression
   coefficients cover expressive animation. Keep using v4 coefficients with
   the v4 model.
4. **Fitting and landmarks.** The companion [GLR v4](https://huggingface.co/google/glr-v4)
   predicts 729 dense 2D landmarks (663 face + 66 tongue) and per-point
   uncertainties; the official fitter and landmark utilities now included from
   upstream can use them for refinement. The JAX fitter needs the `predict`
   extra and provides single-image, multi-image, and video scenarios.
5. **XR interoperability.** The [OpenXR Expression Mapper v4](https://huggingface.co/google/gnm-expression-mapper-v4)
   maps the full 383-dimensional GNM v4 expression vector to 68 Khronos
   OpenXR blendshapes (63 face + 5 tongue; gaze channels masked to zero) for
   real-time avatar animation. The official conversion code is included in the
   wheel; install the `openxr` extra for its TensorFlow runtime.
6. **Texture and UDIM workflows.** UDIM mapping (`1001`-`1007`) gives skin,
   eyes, teeth, tongue, and interiors independent texture space for rendering
   pipelines.

A compact end-to-end image path is therefore:

```text
face crop (252x252 RGB)
        -> GMR v4 (LiteRT)
        -> identity/expression/rotations/translation
        -> GNM v4.0 HEAD (NumPy)
        -> vertices (17821x3) + topology + UVs + groups
```

---

## 9. Compatibility and regression notes for the fork

* **Upstream layout.** Latest upstream moved the package build to the
  repository root (`pyproject.toml`, package name `google-gnm`) and removed
  `gnm/shape/pyproject.toml`. The fork's build workflow now overlays
  `ci/wheel/pyproject.toml` onto the root file and builds from the root.
* **Imports unchanged.** Existing `from gnm.shape import gnm_numpy` code and
  `gnm_numpy.GNMMajorVersion.V3` calls still work; v3 HEAD weights remain
  bundled for offline use.
* **`from_local` is intentionally fork-specific.** Upstream deprecated it in
  favor of `from_remote`; this fork keeps it as a bundled offline loader and
  adds `gnm_data_loader.get_packaged_model_path()`. The base-class unit test
  is adjusted accordingly (it mocks `from_custom_file`).
* **Packaging dependencies.** `jaxtyping` (plus the typeguard pin) are now
  genuine runtime dependencies of the NumPy path because upstream migrated
  array annotations; they are listed in the fork wheel metadata.
* **New v4 artifacts.** The v4.0 HEAD `.npz` is committed under
  `gnm/shape/data/versions/v4_0/` and shipped via package data. The legacy
  v3.0 file is unchanged.
* **Deformation rig helpers (2026-12-18 sync).** Upstream `1acea7d` adds the
  standalone `gnm.shape.gnm_deformation_rig` module (`DeformationRig`,
  `twist_angles`, `deformation_joint_transforms_world`) and additional
  `gnm_common` conversion/array helpers. The NumPy path imports it without new
  mandatory dependencies; the DeformationRig is not yet attached to the GNM
  class in this sync and can be used directly by rigging code.
* **Official prediction release.** Upstream commit `5713f60` added
  `gnm.prediction` and `gnm.shape.conversion` together with GLR/GMR predictors,
  the JAX fitter, the OpenXR mapper, prediction CI workflows, and catalog /
  checkpoint loaders. The fork merged that release and removed its former
  fork-local GMR compatibility wrapper rather than keeping a duplicate
  `gnm.prediction` API.
* **Wheel packaging for prediction.** The trimmed wheel now packages the
  official prediction and conversion code and their package data (fitter
  vertex groups and sample data). Prediction dependencies are optional extras:
  `gmr` for the minimal GMR/GLR inference path, `predict` for the full suite,
  `predict-all` for rendering, and `openxr` for the TensorFlow-based OpenXR
  conversion. The mandatory dependency set stays NumPy-only.
* **Prediction cache.** Prediction checkpoints use the official cache
  (`~/.cache/gnm/prediction/`, `GNM_PREDICTION_CACHE_DIR`, or `GNM_CACHE_DIR`)
  and are not committed to the fork.
* **Docs.** Upstream's project website files live under `docs/` too; this
  guide is `docs/python-binding.md` and does not modify that site.

After syncing upstream again, run at least:

```bash
python -m pytest -q \
  gnm/shape/gnm_base_test.py \
  gnm/shape/gnm_data_loader_test.py \
  gnm/prediction/models/catalog_test.py
python ci/wheel/smoke_test.py   # after installing the built wheel
```

The upstream prediction test suite requires the `predict`/`dev` dependencies
(including TensorFlow used by its test utilities); run it with
`python -m pytest gnm/prediction` after installing those extras. The full
shape suite (JAX/PyTorch/TensorFlow/visualization) remains outside the scope
of this trimmed wheel.

---

## 10. References

* GNM v4.0 model card: <https://huggingface.co/google/gnm-v4>
* GMR v4.0 model card: <https://huggingface.co/google/gmr-v4>
* GLR v4.0 model card: <https://huggingface.co/google/glr-v4>
* GNM OpenXR Expression Mapper v4:
  <https://huggingface.co/google/gnm-expression-mapper-v4>
* Upstream repository: <https://github.com/google/GNM>
* Upstream prediction guide: [gnm/prediction/README.md](../gnm/prediction/README.md)
* Upstream OpenXR conversion guide: [gnm/shape/conversion/README.md](../gnm/shape/conversion/README.md)
* Technical report: <https://arxiv.org/abs/2607.23687>
* Model licenses: Apache 2.0.
