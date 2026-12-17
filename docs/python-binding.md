# GNM v4 with the AudioRig Python binding

This guide explains how to use **GNM v4** and **GMR v4** through the Python
binding maintained by the `binatheis/GNM` fork (the AudioRig lineage). It
describes the pure-Python, NumPy-only `gnm-shape` wheel, the bundled model
files, the new image-to-parameters path, and the practical possibilities and
limits of the binding.

> **Status (2026-12-17).** The fork is synced with `google/GNM` `main`
> (`029b771`), which added `GNM v4.0` enums and the v4 test catalog. This fork
> adds the v4.0 HEAD weights to its offline wheel and includes a minimal GMR v4
> TFLite wrapper documented below. The upstream public repository did not yet
> publish its `gnm.prediction` package at sync time; see
> [GMR v4: image to GNM parameters](#gmr-v4-image-to-gnm-parameters).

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
| Version | `4.0.0+audiorig.1` |
| Wheel filename | `gnm_shape-4.0.0+audiorig.1-py3-none-any.whl` |
| Import path | `gnm.shape` (kept for compatibility with upstream and AudioRig) |
| Runtime dependencies | `numpy`, `absl-py`, `etils[enp,epath]`, `immutabledict`, `jaxtyping`, `typeguard==2.13.3`, `typing-extensions` |
| Python | 3.12 or newer |
| Model versions | GNM v4.0 (primary) and GNM v3.0 (legacy compatibility) |
| Backend | NumPy only (plus a lazy LiteRT import for the optional GMR path) |

What is **included** in the wheel:

* `gnm.shape.gnm_numpy`, the NumPy GNM backend.
* The GNM v4.0 `HEAD` weights bundled for offline loading.
* The legacy GNM v3.0 `HEAD` weights, also offline.
* Upstream model loading, data-schema, UDIM, landmarks, and semantic-sampler
  helpers that do not require TensorFlow.
* A fork-local `gnm.prediction` GMR v4 wrapper (LiteRT is optional and lazy).

What is **not** included: the JAX/PyTorch/TensorFlow backends, upstream
visualization extras, GLR v4, the OpenXR expression mapper, and GMR weights.
Those remain available from upstream / Hugging Face, but are outside this
NumPy-only wheel.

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
python -m pip install "gnm_shape-4.0.0+audiorig.1-py3-none-any.whl"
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
python -m pip install dist/gnm_shape-4.0.0+audiorig.1-py3-none-any.whl
python ci/wheel/smoke_test.py
```

`ci/wheel/smoke_test.py` verifies that both bundled head models load with no
network, checks the v4.0 checksum, evaluates the template, exercises bind-pose
and pose-corrective helpers, and checks the UDIM accessors.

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

## 7. GMR v4: image to GNM parameters

### What it does

Given a cropped face image of shape `(1, 252, 252, 3)`, uint8 RGB, the GMR
v4 TFLite model returns:

| Output | Shape | This wrapper exposes |
| :--- | :--- | :--- |
| identity coefficients | `(1, 253)` | `prediction.identity` |
| expression coefficients | `(1, 383)` | `prediction.expression` |
| per-joint rotation matrices | `(1, 4, 3, 3)` | `prediction.rotation_matrices` and `prediction.rotations` (axis-angle, `(1, 4, 3)`) |
| camera-space root translation | `(1, 3)` | `prediction.translation` |

`GMRModel.predict` accepts `(B, 252, 252, 3)` (or a single
`(252, 252, 3)` image) and loops over the batch because the exported model
has static batch size 1. All returned arrays are `float32` with the batch
dimension preserved. `prediction.evaluate(gnm)` evaluates the reconstructed
parameters with a GNM v4 HEAD model and returns `(B, 17821, 3)` vertices.

### Install the optional runtime

The core wheel intentionally does not depend on LiteRT. Install it only when
GMR is needed:

```bash
python -m pip install ai-edge-litert
```

From a source checkout the fork also declares the optional extra
`gmr`:

```bash
python -m pip install -e ".[gmr]"
```

In this fork the GMR code is
[`gnm.prediction.predictors.gmr`](../gnm/prediction/predictors/gmr.py) with
its catalog in
[`gnm.prediction.models.catalog`](../gnm/prediction/models/catalog.py). It
follows the public model-card API and imports `ai_edge_litert` only at
inference time, so importing the core wheel still does not pull it in.

### Quick start

```python
import numpy as np
from gnm import gnm_specs
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr
from gnm.shape import gnm_numpy, gnm_shape_specs

model = gmr.GMRModel.from_remote(
    version=gnm_specs.GNMMajorVersion.V4,
    variant=gnm_shape_specs.GNMShapeVariant.HEAD,
    preset=catalog.GMRModelPreset.VIT_LARGE,
)

# Replace with a real cropped face. uint8 RGB, values in [0, 255].
image = np.zeros((1, 252, 252, 3), dtype=np.uint8)
prediction = model.predict(image)

print(prediction.identity.shape)        # (1, 253)
print(prediction.expression.shape)      # (1, 383)
print(prediction.rotations.shape)       # (1, 4, 3) axis-angle
print(prediction.translation.shape)     # (1, 3) metres, camera space

# Turn the prediction into vertices with the v4 model.
gnm = gnm_numpy.GNM.from_local(
    gnm_numpy.GNMMajorVersion.V4, gnm_numpy.GNMVariant.HEAD
)
vertices = prediction.evaluate(gnm)     # (1, 17821, 3)
```

`from_remote` downloads `model.tflite` and `metadata.json` on first use and
caches them under `<gnm cache>/gmr-v4/v4_0/tflite/gmr_head/` (the default GNM
cache is `~/.cache/gnm/models`). Use `force_download=True` to refresh and
`num_threads=N` to control LiteRT CPU threads. Sources `HTTP` and
`HUGGING_FACE` are supported; `KAGGLE` uses the published
`google/gmr-v4/tfLite/gmr_head_v4_0` handle if `kagglehub` is installed.
You can also point the wrapper at a local folder containing `model.tflite`
and `metadata.json`:

```python
model = gmr.GMRModel.from_custom_dir(
    r"D:\models\gmr_head_v4_0",
    num_threads=4,
)
```

`model.roi_info` exposes the metadata ROI settings (252x252,
`expansion_factor=0.2`, replicate padding).

### From a full image: ROI cropping

GMR expects an already cropped face. It is **not** a face detector. The
wrapper includes a small NumPy helper that crops a square region around a
caller-supplied face box:

```python
# box = (x_min, y_min, x_max, y_max) in pixel coordinates of the full image
roi = model.roi_from_box(frame_rgb, (400, 100, 600, 320))  # (252,252,3) uint8
prediction = model.predict(roi)                             # (1, ...)
# or directly:
prediction = model.predict_from_image(frame_rgb, (400, 100, 600, 320))
```

The helper expands the longer box side by `expansion_factor`, samples the
square crop into the 252x252 model input, and replicates border pixels when
the crop extends outside the image. For best results use the face detector /
landmark-based crop recommended by the GMR model card (or GLR v4 for dense
landmarks); `predict_from_rois` accepts a list or batch of pre-cropped ROIs.

### Using camera intrinsics

The second exported signature takes a 3x3 pinhole intrinsics matrix in
**ROI-crop pixel space**:

```python
cam_model = gmr.GMRModel.from_remote(
    version=gnm_specs.GNMMajorVersion.V4,
    variant=gnm_shape_specs.GNMShapeVariant.HEAD,
    preset=catalog.GMRModelPreset.VIT_LARGE,
    signature="inference_with_camera_to_image",
)
# camera_to_image: (3,3) or (B,3,3), float32, in the cropped 252x252 space
prediction = cam_model.predict(images, camera_to_image=K_roi)
```

Passing intrinsics to a model loaded with the plain `inference` signature
raises an error (and vice versa: the camera signature requires intrinsics).
If you have intrinsics for the original image, transform them to the ROI crop
space first (for example with the upstream camera utilities); do not pass
full-frame intrinsics unchanged.

### Important boundaries

* GMR is single-frame and single-face. It has no built-in multi-person
  detector or temporal smoothing; pair it with a detector and temporal
  tracker/smoothing for video.
* The GMR model card lists **biometric surveillance/identification** and
  **medical diagnosis** as out of scope. Respect those limits and the Apache
  2.0 license.
* The download is large (~1.87 GB) and inference is a ViT-L model; budget
  disk, RAM, and CPU time accordingly. It is not embedded in `gnm-shape`.
* This fork wrapper is a minimal compatibility layer written against the
  public GMR v4 model card and validated against the released TFLite files.
  The official upstream `gnm.prediction` package (which also covers the
  upstream fitter and other predictors) may supersede it in a future sync.

---

## 8. Possibilities of the new stack

1. **Image -> 3D head.** GMR v4 -> identity / expression / rotations /
   translation -> GNM v4.0 HEAD -> vertices, faces, UVs, vertex groups. A
   single cropped face is enough to reconstruct a GNM-native head for
   inspection, retargeting, or offline annotation.
2. **Batch reconstruction and annotation.** Loop GMR over frames or a folder
   of crops. Outputs are plain NumPy arrays, so they can be stored alongside
   images, passed to the Blender armature path, or used to reconstruct meshes.
   The model card reports 6.00 mm root-aligned MPVE on its evaluation set.
3. **AudioRig / Blender avatars.** `prediction.evaluate(gnm)` produces the
   same vertex layout as any v4 GNM evaluation. Bind pose and pose correctives
   are available for driving a Blender armature; GNM's semantic sampler plus
   expression coefficients cover expressive animation. Keep using v4
   coefficients with the v4 model.
4. **Fitting and landmarks.** The companion [GLR v4](https://huggingface.co/google/glr-v4)
   predicts 729 dense 2D landmarks (663 face + 66 tongue) and per-point
   uncertainties; the upstream fitter and landmark utilities can use them for
   refinement. GLR is not wrapped in this fork.
5. **XR interoperability.** The [OpenXR Expression Mapper v4](https://huggingface.co/google/gnm-expression-mapper-v4)
   maps the full 383-dimensional GNM v4 expression vector to 68 Khronos
   OpenXR blendshapes (63 face + 5 tongue; gaze channels masked to zero) for
   real-time avatar animation. Also outside this core wheel.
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
* **GMR wrapper.** Added under `gnm/prediction/` with optional
  `ai-edge-litert`; importing `gnm.shape` does not import it.
* **Docs.** Upstream's project website files live under `docs/` too; this
  guide is `docs/python-binding.md` and does not modify that site.

After syncing upstream again, run at least:

```bash
python -m pytest -q \
  gnm/shape/gnm_base_test.py \
  gnm/shape/gnm_data_loader_test.py \
  gnm/prediction/predictors/gmr_test.py
python ci/wheel/smoke_test.py   # after installing the built wheel
```

The full upstream suite (JAX/PyTorch/TensorFlow/visualization) is outside the
scope of this trimmed wheel.

---

## 10. References

* GNM v4.0 model card: <https://huggingface.co/google/gnm-v4>
* GMR v4.0 model card: <https://huggingface.co/google/gmr-v4>
* GLR v4.0 model card: <https://huggingface.co/google/glr-v4>
* GNM OpenXR Expression Mapper v4:
  <https://huggingface.co/google/gnm-expression-mapper-v4>
* Upstream repository: <https://github.com/google/GNM>
* Technical report: <https://arxiv.org/abs/2607.23687>
* Model licenses: Apache 2.0.
