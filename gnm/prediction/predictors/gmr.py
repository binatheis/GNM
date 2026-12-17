# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Minimal NumPy wrapper around the GMR v4 TFLite model.

GMR (GNM Mesh Regressor) v4 predicts GNM v4 HEAD identity and expression
coefficients, per-joint rotations, and camera-space root translation from a
single cropped 252x252 RGB face image. The model and its tensor contract are
published at https://huggingface.co/google/gmr-v4.

This module follows the API shown in that model card:

  model = gmr.GMRModel.from_remote(
      version=gnm_specs.GNMMajorVersion.V4,
      variant=gnm_shape_specs.GNMShapeVariant.HEAD,
      preset=catalog.GMRModelPreset.VIT_LARGE,
  )
  predictions = model.predict(images)  # images: uint8 [B, 252, 252, 3]

`ai-edge-litert` is imported only when inference starts, so importing this
module never makes the NumPy-only core wheel pull in LiteRT.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import json
import os
from pathlib import Path
import threading
from typing import Any

from gnm import gnm_specs
from gnm.prediction.models import catalog
from gnm.shape import gnm_common
from gnm.shape import gnm_data_loader
from gnm.shape import gnm_shape_specs
import numpy as np

_DEFAULT_SIGNATURE = 'inference'
_CAMERA_SIGNATURE = 'inference_with_camera_to_image'
_SUPPORTED_INPUT_SIZE = (252, 252, 3)


@dataclasses.dataclass(frozen=True)
class GMRPrediction:
  """GMR outputs converted to the parameter convention used by GNM.

  Attributes:
    identity: Identity coefficients, shape `(B, 253)`.
    expression: Expression coefficients, shape `(B, 383)`.
    rotations: Axis-angle joint rotations, shape `(B, 4, 3)`, in whichever
      convention the GNM v4 model uses for its `neck`, `head`, `left_eye`, and
      `right_eye` joints.
    translation: Camera-space root translation in meters, shape `(B, 3)`.
    rotation_matrices: The raw orthonormal matrices returned by the model,
      shape `(B, 4, 3, 3)`.
  """

  identity: np.ndarray
  expression: np.ndarray
  rotations: np.ndarray
  translation: np.ndarray
  rotation_matrices: np.ndarray | None = None

  @property
  def batch_size(self) -> int:
    """Number of predictions in the batch."""
    return int(self.identity.shape[0])

  def evaluate(self, gnm: Any) -> np.ndarray:
    """Evaluates these predictions with a GNM v4 HEAD model.

    Args:
      gnm: A GNM instance loaded for version 4.0, variant HEAD.

    Returns:
      Vertices of shape `(B, V, 3)`.
    """
    return gnm(self.identity, self.expression, self.rotations, self.translation)


class GMRModel:
  """Runs the official GMR v4 TFLite model and returns GNM parameters."""

  def __init__(
      self,
      *,
      model_path: str | os.PathLike[str],
      metadata: dict[str, Any],
      metadata_path: str | os.PathLike[str] | None = None,
      spec: catalog.GMRModelSpec,
      signature: str = _DEFAULT_SIGNATURE,
      num_threads: int | None = None,
  ) -> None:
    self.model_path = Path(model_path)
    self.metadata_path = Path(metadata_path) if metadata_path else None
    self.metadata = metadata
    self.spec = spec
    self.version = spec.version
    self.variant = spec.variant
    self.preset = spec.preset
    self.signature = signature
    self.num_threads = num_threads

    self._task = self._select_task(metadata, signature)
    self._lock = threading.RLock()
    self._interpreter = None
    self._runner = None

  @classmethod
  def from_custom_dir(
      cls,
      directory: str | os.PathLike[str],
      *,
      version: gnm_specs.GNMMajorVersion | str = gnm_specs.GNMMajorVersion.V4,
      variant: gnm_shape_specs.GNMShapeVariant | str = (
          gnm_shape_specs.GNMShapeVariant.HEAD
      ),
      preset: catalog.GMRModelPreset | str = catalog.GMRModelPreset.VIT_LARGE,
      signature: str = _DEFAULT_SIGNATURE,
      num_threads: int | None = None,
  ) -> 'GMRModel':
    """Loads `model.tflite` and `metadata.json` from a local directory."""
    spec = catalog.get_gmr_model_spec(version, variant, preset)
    directory = Path(directory)
    model_path = directory / spec.model_filename
    metadata_path = directory / spec.metadata_filename
    if not model_path.is_file():
      raise FileNotFoundError(f'GMR model file not found: {model_path}')
    if not metadata_path.is_file():
      raise FileNotFoundError(f'GMR metadata file not found: {metadata_path}')
    with metadata_path.open('r', encoding='utf-8') as f:
      metadata = json.load(f)
    return cls(
        model_path=model_path,
        metadata=metadata,
        metadata_path=metadata_path,
        spec=spec,
        signature=signature,
        num_threads=num_threads,
    )

  @classmethod
  def from_remote(
      cls,
      version: gnm_specs.GNMMajorVersion | str = gnm_specs.GNMMajorVersion.V4,
      variant: gnm_shape_specs.GNMShapeVariant | str = (
          gnm_shape_specs.GNMShapeVariant.HEAD
      ),
      preset: catalog.GMRModelPreset | str = catalog.GMRModelPreset.VIT_LARGE,
      *,
      source: gnm_shape_specs.GNMRemoteSource | str = (
          gnm_shape_specs.GNMRemoteSource.HTTP
      ),
      cache_dir: str | os.PathLike[str] | None = None,
      force_download: bool = False,
      signature: str = _DEFAULT_SIGNATURE,
      num_threads: int | None = None,
  ) -> 'GMRModel':
    """Downloads the GMR v4 TFLite files on first use and caches them.

    Args:
      version: GNM major version; only V4 is published for GMR.
      variant: GNM shape variant; only HEAD is published for GMR.
      preset: GMR backbone preset.
      source: HTTP (direct Hugging Face CDN), HUGGING_FACE SDK, or KAGGLE.
      cache_dir: Optional cache root. Defaults to the GNM cache directory.
      force_download: Re-download files even when they are already cached.
      signature: TFLite signature. Use `inference_with_camera_to_image` when
        camera intrinsics are available.
      num_threads: Optional CPU thread count for LiteRT.

    Returns:
      A loaded `GMRModel` that lazily creates its LiteRT interpreter.
    """
    spec = catalog.get_gmr_model_spec(version, variant, preset)
    source = gnm_shape_specs.GNMRemoteSource(source)
    cache_root = Path(
        cache_dir
        if cache_dir is not None
        else gnm_data_loader.get_default_gnm_cache_dir()
    )
    destination = cache_root / spec.cache_dirname / spec.release_dir / 'tflite'
    destination = destination / 'gmr_head'
    model_path = destination / spec.model_filename
    metadata_path = destination / spec.metadata_filename

    if source == gnm_shape_specs.GNMRemoteSource.KAGGLE:
      model_path, metadata_path = _download_from_kaggle(
          spec, force_download=force_download
      )
    elif source == gnm_shape_specs.GNMRemoteSource.HUGGING_FACE:
      downloaded = _download_from_huggingface(
          spec,
          cache_root=cache_root,
          force_download=force_download,
      )
      if downloaded is not None:
        model_path, metadata_path = downloaded
      else:
        _download_from_http(
            spec, model_path, metadata_path, force_download=force_download
        )
    elif source == gnm_shape_specs.GNMRemoteSource.HTTP:
      _download_from_http(
          spec, model_path, metadata_path, force_download=force_download
      )
    else:  # pragma: no cover - enum validation above makes this unreachable.
      raise ValueError(f'Unsupported remote source: {source}')

    if not model_path.is_file():
      raise FileNotFoundError(
          f'GMR model file not found after download: {model_path}'
      )
    if not metadata_path.is_file():
      raise FileNotFoundError(
          f'GMR metadata file not found after download: {metadata_path}'
      )
    with metadata_path.open('r', encoding='utf-8') as f:
      metadata = json.load(f)
    return cls(
        model_path=model_path,
        metadata=metadata,
        metadata_path=metadata_path,
        spec=spec,
        signature=signature,
        num_threads=num_threads,
    )

  @property
  def roi_info(self) -> dict[str, Any]:
    """ROI settings advertised by the model metadata."""
    return dict(self.metadata.get('roi_info', {}))

  @property
  def input_size(self) -> tuple[int, int]:
    """Expected `(width, height)` of the cropped input image."""
    roi_size = self.roi_info.get('roi_size', {})
    return (
        int(roi_size.get('width', _SUPPORTED_INPUT_SIZE[1])),
        int(roi_size.get('height', _SUPPORTED_INPUT_SIZE[0])),
    )

  @staticmethod
  def _select_task(metadata: dict[str, Any], signature: str) -> dict[str, Any]:
    """Finds and validates the GMR task descriptor for one signature."""
    for entry in metadata.get('signatures', []):
      if entry.get('signature_name') != signature:
        continue
      for task in entry.get('tasks', []):
        if task.get('name') != 'gmr':
          continue
        gmr = task.get('gmr', {})
        if gmr.get('rotation_representation') != 'ROTMATS':
          raise ValueError(
              'Only ROTMATS GMR checkpoints are supported; got '
              f'{gmr.get("rotation_representation")!r}.'
          )
        if (
            gmr.get('gnm_shape_version') != 'V4_0'
            or gmr.get('gnm_shape_variant') != 'HEAD'
        ):
          raise ValueError(
              'This GMR wrapper expects a V4_0/HEAD checkpoint, got '
              f'{gmr.get("gnm_shape_version")!r}/'
              f'{gmr.get("gnm_shape_variant")!r}.'
          )
        required = (
            'image_key',
            'identity_key',
            'expression_key',
            'rotations_key',
            'translation_key',
        )
        missing = [key for key in required if not gmr.get(key)]
        if missing:
          raise ValueError(f'GMR metadata is missing fields: {missing}.')
        return gmr
    available = [
        entry.get('signature_name') for entry in metadata.get('signatures', [])
    ]
    raise ValueError(
        f'GMR signature {signature!r} not found in metadata; available: '
        f'{available}.'
    )

  def _ensure_runner(self):
    """Creates the LiteRT interpreter and signature runner on first use."""
    if self._runner is not None:
      return self._runner
    try:
      # pylint: disable=import-outside-toplevel
      from ai_edge_litert.interpreter import Interpreter
    except ImportError as exc:
      raise ImportError(
          'GMR inference requires the optional `ai-edge-litert` package. '
          'Install it with `pip install ai-edge-litert`.'
      ) from exc
    kwargs: dict[str, Any] = {'model_path': str(self.model_path)}
    if self.num_threads:
      kwargs['num_threads'] = int(self.num_threads)
    self._interpreter = Interpreter(**kwargs)
    self._runner = self._interpreter.get_signature_runner(self.signature)
    return self._runner

  def predict(
      self,
      images: np.ndarray,
      camera_to_image: np.ndarray | None = None,
  ) -> GMRPrediction:
    """Predicts GNM v4 parameters from cropped RGB face images.

    Args:
      images: `uint8` RGB crops with shape `(B, 252, 252, 3)` or a single
        `(252, 252, 3)` crop. A batch is evaluated one image at a time because
        the exported TFLite model has a static batch size of one.
      camera_to_image: Optional intrinsic matrices in ROI-crop pixel space,
        shape `(B, 3, 3)` or `(3, 3)`. Required when the model was loaded with
        `signature="inference_with_camera_to_image"`.

    Returns:
      A `GMRPrediction` with leading batch dimension `B` and float32 arrays.
    """
    batch = _as_uint8_batch(images, self.input_size)
    if self.signature == _CAMERA_SIGNATURE:
      if camera_to_image is None:
        raise ValueError(
            'camera_to_image is required for signature '
            f'{_CAMERA_SIGNATURE!r}.'
        )
      intrinsics = np.asarray(camera_to_image, dtype=np.float32)
      if intrinsics.shape == (3, 3):
        intrinsics = intrinsics[np.newaxis, ...]
      if intrinsics.shape != (batch.shape[0], 3, 3):
        raise ValueError(
            'camera_to_image must have shape (B, 3, 3) or (3, 3); got '
            f'{intrinsics.shape} for batch size {batch.shape[0]}.'
        )
    else:
      if camera_to_image is not None:
        raise ValueError(
            'camera_to_image was provided, but this model was loaded with the '
            f'{self.signature!r} signature. Load with signature='
            f'{_CAMERA_SIGNATURE!r} to use camera intrinsics.'
        )
      intrinsics = None

    identity_parts = []
    expression_parts = []
    rotation_matrix_parts = []
    translation_parts = []

    with self._lock:
      runner = self._ensure_runner()
      for i in range(batch.shape[0]):
        feed: dict[str, np.ndarray] = {
            self._task['image_key']: batch[i : i + 1],
        }
        if intrinsics is not None:
          feed['camera_to_image'] = intrinsics[i : i + 1]
        outputs = runner(**feed)
        identity_parts.append(np.asarray(outputs[self._task['identity_key']]))
        expression_parts.append(
            np.asarray(outputs[self._task['expression_key']])
        )
        rotation_matrix_parts.append(
            np.asarray(outputs[self._task['rotations_key']])
        )
        translation_parts.append(
            np.asarray(outputs[self._task['translation_key']])
        )

    identity = np.concatenate(identity_parts, axis=0).astype(np.float32)
    expression = np.concatenate(expression_parts, axis=0).astype(np.float32)
    rotation_matrices = np.concatenate(rotation_matrix_parts, axis=0).astype(
        np.float32
    )
    translation = np.concatenate(translation_parts, axis=0).astype(np.float32)
    rotations = np.asarray(
        gnm_common.rotation_matrix_to_axis_angles(rotation_matrices),
        dtype=np.float32,
    )
    return GMRPrediction(
        identity=identity,
        expression=expression,
        rotations=rotations,
        translation=translation,
        rotation_matrices=rotation_matrices,
    )

  def predict_from_rois(
      self,
      rois: np.ndarray | Sequence[np.ndarray],
      camera_to_image: np.ndarray | None = None,
  ) -> GMRPrediction:
    """Convenience wrapper accepting a batch or an iterable of ROI crops."""
    if isinstance(rois, np.ndarray):
      images = rois
    else:
      images = np.stack([np.asarray(roi) for roi in rois], axis=0)
    return self.predict(images, camera_to_image=camera_to_image)

  def roi_from_box(
      self,
      image: np.ndarray,
      box: Sequence[float],
      *,
      expansion_factor: float | None = None,
      output_size: tuple[int, int] | None = None,
  ) -> np.ndarray:
    """Crops a square ROI around a face box, with replicate padding.

    Args:
      image: Full RGB `uint8` image with shape `(H, W, 3)`.
      box: Face box `(x_min, y_min, x_max, y_max)` in source pixels.
      expansion_factor: Fraction of the box side added around the square ROI.
        Defaults to the value in `metadata.json` (0.2).
      output_size: Output `(width, height)`. Defaults to the metadata ROI size.

    Returns:
      A `uint8` RGB crop with shape `(height, width, 3)`.
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
      raise ValueError(f'image must be RGB (H, W, 3); got {image.shape}.')
    if len(box) != 4:
      raise ValueError('box must be (x_min, y_min, x_max, y_max).')
    x_min, y_min, x_max, y_max = (float(v) for v in box)
    if x_max <= x_min or y_max <= y_min:
      raise ValueError(f'Invalid face box: {box}.')
    if expansion_factor is None:
      expansion_factor = float(self.roi_info.get('expansion_factor', 0.2))
    if output_size is None:
      output_size = self.input_size
    out_w, out_h = int(output_size[0]), int(output_size[1])

    center_x = 0.5 * (x_min + x_max)
    center_y = 0.5 * (y_min + y_max)
    side = max(x_max - x_min, y_max - y_min) * (1.0 + expansion_factor)
    left = center_x - 0.5 * side
    top = center_y - 0.5 * side

    src_x = left + (np.arange(out_w) + 0.5) * side / out_w - 0.5
    src_y = top + (np.arange(out_h) + 0.5) * side / out_h - 0.5
    roi = _bilinear_sample(image, src_x, src_y)
    return roi

  def predict_from_image(
      self,
      image: np.ndarray,
      box: Sequence[float],
      *,
      camera_to_image: np.ndarray | None = None,
      expansion_factor: float | None = None,
  ) -> GMRPrediction:
    """Crops a face box from a full image and predicts GNM parameters."""
    roi = self.roi_from_box(
        image, box, expansion_factor=expansion_factor
    )
    return self.predict(roi[np.newaxis, ...], camera_to_image=camera_to_image)


def _as_uint8_batch(
    images: np.ndarray, input_size: tuple[int, int]
) -> np.ndarray:
  images = np.asarray(images)
  if images.ndim == 3:
    images = images[np.newaxis, ...]
  if images.ndim != 4 or images.shape[1:] != (
      input_size[1],
      input_size[0],
      3,
  ):
    raise ValueError(
        f'images must have shape (B, {input_size[1]}, {input_size[0]}, 3) '
        f'or ({input_size[1]}, {input_size[0]}, 3); got {images.shape}.'
    )
  if images.dtype != np.uint8:
    raise TypeError(
        'images must be uint8 RGB values in [0, 255]; got dtype '
        f'{images.dtype}.'
    )
  if images.shape[0] == 0:
    raise ValueError('images must contain at least one crop.')
  return images


def _bilinear_sample(
    image: np.ndarray, src_x: np.ndarray, src_y: np.ndarray
) -> np.ndarray:
  """Samples an RGB `uint8` image at floating-point pixel coordinates."""
  height, width = image.shape[:2]
  src_x = np.clip(src_x, 0.0, max(width - 1, 0))
  src_y = np.clip(src_y, 0.0, max(height - 1, 0))
  x0 = np.floor(src_x).astype(np.int64)
  y0 = np.floor(src_y).astype(np.int64)
  x1 = np.minimum(x0 + 1, width - 1)
  y1 = np.minimum(y0 + 1, height - 1)
  wx = (src_x - x0).astype(np.float32)[np.newaxis, :, np.newaxis]
  wy = (src_y - y0).astype(np.float32)[:, np.newaxis, np.newaxis]
  top_left = image[np.ix_(y0, x0)].astype(np.float32)
  top_right = image[np.ix_(y0, x1)].astype(np.float32)
  bottom_left = image[np.ix_(y1, x0)].astype(np.float32)
  bottom_right = image[np.ix_(y1, x1)].astype(np.float32)
  top = top_left * (1.0 - wx) + top_right * wx
  bottom = bottom_left * (1.0 - wx) + bottom_right * wx
  sampled = top * (1.0 - wy) + bottom * wy
  return np.clip(np.rint(sampled), 0, 255).astype(np.uint8)


def _hf_url(spec: catalog.GMRModelSpec, filename: str) -> str:
  return (
      f'https://huggingface.co/{spec.repo_id}/resolve/main/'
      f'{spec.remote_dir}/{filename}'
  )


def _download_from_http(
    spec: catalog.GMRModelSpec,
    model_path: Path,
    metadata_path: Path,
    *,
    force_download: bool,
) -> None:
  """Downloads both files from the public Hugging Face CDN."""
  from gnm.shape.oss_data_loaders import oss_data_loaders  # pylint: disable=import-outside-toplevel

  for filename, destination in (
      (spec.model_filename, model_path),
      (spec.metadata_filename, metadata_path),
  ):
    if destination.exists() and not force_download:
      continue
    url = _hf_url(spec, filename)
    try:
      oss_data_loaders._download_file(  # pylint: disable=protected-access
          url, destination, timeout=600
      )
    except Exception as exc:
      raise FileNotFoundError(
          f'Could not download GMR {filename} from {url}: {exc}'
      ) from exc


def _download_from_huggingface(
    spec: catalog.GMRModelSpec,
    *,
    cache_root: Path,
    force_download: bool,
) -> tuple[Path, Path] | None:
  """Downloads through huggingface_hub when available, else returns None."""
  try:
    import huggingface_hub  # pylint: disable=import-outside-toplevel
  except ImportError:
    return None

  try:
    model_path = Path(
        huggingface_hub.hf_hub_download(
            repo_id=spec.repo_id,
            filename=f'{spec.remote_dir}/{spec.model_filename}',
            revision='main',
            cache_dir=str(cache_root / spec.cache_dirname),
            force_download=force_download,
        )
    )
    metadata_path = Path(
        huggingface_hub.hf_hub_download(
            repo_id=spec.repo_id,
            filename=f'{spec.remote_dir}/{spec.metadata_filename}',
            revision='main',
            cache_dir=str(cache_root / spec.cache_dirname),
            force_download=force_download,
        )
    )
    return model_path, metadata_path
  except Exception as exc:
    raise FileNotFoundError(
        f'Could not download GMR v4 from Hugging Face ({spec.repo_id}): {exc}'
    ) from exc


def _download_from_kaggle(
    spec: catalog.GMRModelSpec,
    *,
    force_download: bool,
) -> tuple[Path, Path]:
  """Resolves the published Kaggle model files via kagglehub."""
  try:
    import kagglehub  # pylint: disable=import-outside-toplevel
  except ImportError as exc:
    raise ImportError(
        'Loading GMR from Kaggle requires kagglehub. Run: '
        'pip install kagglehub'
    ) from exc

  handle = 'google/gmr-v4/tfLite/gmr_head_v4_0'
  try:
    downloaded = Path(
        kagglehub.model_download(handle, force_download=force_download)
    )
  except Exception as exc:
    raise FileNotFoundError(
        f'Could not download GMR v4 from Kaggle ({handle}): {exc}'
    ) from exc

  def _find(filename: str) -> Path:
    direct = downloaded / filename
    if direct.is_file():
      return direct
    matches = sorted(downloaded.rglob(filename))
    if not matches:
      raise FileNotFoundError(
          f'Downloaded Kaggle model is missing {filename}: {downloaded}'
      )
    return matches[0]

  return _find(spec.model_filename), _find(spec.metadata_filename)
