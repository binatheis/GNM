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

"""Catalog of the published GNM v4 perception models."""

from __future__ import annotations

import dataclasses
import enum

from gnm import gnm_specs
from gnm.shape import gnm_shape_specs


class GMRModelPreset(enum.StrEnum):
  """Supported GMR backbone presets."""

  VIT_LARGE = 'vit_large'


@dataclasses.dataclass(frozen=True)
class GMRModelSpec:
  """Location and filenames of one GMR release on Hugging Face."""

  version: gnm_specs.GNMMajorVersion
  variant: gnm_shape_specs.GNMShapeVariant
  preset: GMRModelPreset
  repo_id: str
  release_dir: str
  model_filename: str = 'model.tflite'
  metadata_filename: str = 'metadata.json'

  @property
  def remote_dir(self) -> str:
    """Directory inside the Hugging Face repository holding the TFLite files."""
    return f'{self.release_dir}/tflite/gmr_head'

  @property
  def cache_dirname(self) -> str:
    """Directory name used below the GNM cache root."""
    return f'gmr-v{self.release_dir.split("_", maxsplit=1)[0][1:]}'


_GMR_SPECS = {
    (
        gnm_specs.GNMMajorVersion.V4,
        gnm_shape_specs.GNMShapeVariant.HEAD,
        GMRModelPreset.VIT_LARGE,
    ): GMRModelSpec(
        version=gnm_specs.GNMMajorVersion.V4,
        variant=gnm_shape_specs.GNMShapeVariant.HEAD,
        preset=GMRModelPreset.VIT_LARGE,
        repo_id='google/gmr-v4',
        release_dir='v4_0',
    ),
}


def get_gmr_model_spec(
    version: gnm_specs.GNMMajorVersion | str,
    variant: gnm_shape_specs.GNMShapeVariant | str,
    preset: GMRModelPreset | str = GMRModelPreset.VIT_LARGE,
) -> GMRModelSpec:
  """Returns the published GMR release matching the requested configuration."""
  version = gnm_specs.GNMMajorVersion(version)
  variant = gnm_shape_specs.GNMShapeVariant(variant)
  preset = GMRModelPreset(preset)
  try:
    return _GMR_SPECS[(version, variant, preset)]
  except KeyError as exc:
    raise ValueError(
        f'Unsupported GMR model configuration: version={version}, '
        f'variant={variant}, preset={preset}. Published releases: '
        f'{list(_GMR_SPECS)}.'
    ) from exc
