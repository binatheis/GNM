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

"""Unit tests for the lightweight GMR v4 wrapper (no LiteRT required)."""

from __future__ import annotations

import json
import os
import tempfile
from unittest import mock

from absl.testing import absltest
from gnm import gnm_specs
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr
from gnm.shape import gnm_shape_specs
import numpy as np


def _gmr_metadata() -> dict:
  task = {
      'name': 'gmr',
      'gmr': {
          'head_name': 'face',
          'image_key': 'color_image',
          'rotation_representation': 'ROTMATS',
          'identity_key': 'identity.coefficients',
          'rotations_key': 'rotations.rotmats',
          'translation_key': 'translation.camera',
          'expression_key': 'expression.coefficients',
          'gnm_shape_version': 'V4_0',
          'gnm_shape_variant': 'HEAD',
      },
  }
  return {
      'roi_info': {
          'roi_size': {'width': 252, 'height': 252},
          'expansion_factor': 0.2,
      },
      'signatures': [
          {
              'signature_name': 'inference',
              'required_arguments': ['color_image'],
              'tasks': [task],
          },
          {
              'signature_name': 'inference_with_camera_to_image',
              'required_arguments': ['color_image', 'camera_to_image'],
              'tasks': [task],
          },
      ],
      'default_signature': 'inference',
  }


class _FakeRunner:
  """Deterministic stand-in for a LiteRT signature runner."""

  def __init__(self):
    self.calls = []

  def __call__(self, **inputs):
    self.calls.append(inputs)
    image = inputs['color_image']
    batch = image.shape[0]
    identity = np.zeros((batch, 253), dtype=np.float32)
    identity[:, 0] = image[:, 0, 0, 0].astype(np.float32)
    rotation_matrices = np.broadcast_to(
        np.eye(3, dtype=np.float32), (batch, 4, 3, 3)
    ).copy()
    return {
        'expression.coefficients': np.zeros((batch, 383), dtype=np.float32),
        'identity.coefficients': identity,
        'rotations.rotmats': rotation_matrices,
        'translation.camera': np.zeros((batch, 3), dtype=np.float32),
    }


class GMRModelTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.temp_dir = tempfile.TemporaryDirectory()
    self.addCleanup(self.temp_dir.cleanup)
    with open(
        os.path.join(self.temp_dir.name, 'model.tflite'), 'wb'
    ) as f:
      f.write(b'fake-tflite-model')
    with open(
        os.path.join(self.temp_dir.name, 'metadata.json'),
        'w',
        encoding='utf-8',
    ) as f:
      json.dump(_gmr_metadata(), f)

  def _make_model(self, **kwargs):
    model = gmr.GMRModel.from_custom_dir(self.temp_dir.name, **kwargs)
    runner = _FakeRunner()
    model._runner = runner  # pylint: disable=protected-access
    return model, runner

  def test_catalog_has_published_v4_release(self):
    spec = catalog.get_gmr_model_spec(
        gnm_specs.GNMMajorVersion.V4,
        gnm_shape_specs.GNMShapeVariant.HEAD,
        catalog.GMRModelPreset.VIT_LARGE,
    )
    self.assertEqual(spec.repo_id, 'google/gmr-v4')
    self.assertEqual(spec.remote_dir, 'v4_0/tflite/gmr_head')
    with self.assertRaises(ValueError):
      catalog.get_gmr_model_spec(
          gnm_specs.GNMMajorVersion.V3,
          gnm_shape_specs.GNMShapeVariant.HEAD,
      )

  def test_predict_returns_gnm_ready_arrays(self):
    model, runner = self._make_model()
    images = np.zeros((2, 252, 252, 3), dtype=np.uint8)
    images[0, 0, 0, 0] = 5
    images[1, 0, 0, 0] = 9
    prediction = model.predict(images)
    self.assertLen(runner.calls, 2)
    self.assertEqual(prediction.identity.shape, (2, 253))
    self.assertEqual(prediction.expression.shape, (2, 383))
    self.assertEqual(prediction.rotations.shape, (2, 4, 3))
    self.assertEqual(prediction.translation.shape, (2, 3))
    self.assertEqual(prediction.identity.dtype, np.float32)
    np.testing.assert_array_equal(prediction.identity[:, 0], [5.0, 9.0])
    np.testing.assert_allclose(prediction.rotations, 0.0)
    np.testing.assert_allclose(
        prediction.rotation_matrices,
        np.broadcast_to(np.eye(3), (2, 4, 3, 3)),
    )

  def test_predict_accepts_single_image(self):
    model, runner = self._make_model()
    prediction = model.predict(np.zeros((252, 252, 3), dtype=np.uint8))
    self.assertLen(runner.calls, 1)
    self.assertEqual(prediction.identity.shape, (1, 253))

  def test_predict_validates_image_contract(self):
    model, _ = self._make_model()
    with self.assertRaises(TypeError):
      model.predict(np.zeros((1, 252, 252, 3), dtype=np.float32))
    with self.assertRaises(ValueError):
      model.predict(np.zeros((1, 224, 224, 3), dtype=np.uint8))

  def test_camera_signature_requires_and_passes_intrinsics(self):
    model, runner = self._make_model(
        signature='inference_with_camera_to_image'
    )
    image = np.zeros((1, 252, 252, 3), dtype=np.uint8)
    with self.assertRaises(ValueError):
      model.predict(image)
    intrinsics = np.eye(3, dtype=np.float32)[np.newaxis]
    model.predict(image, camera_to_image=intrinsics)
    np.testing.assert_array_equal(
        runner.calls[0]['camera_to_image'], intrinsics
    )

  def test_camera_intrinsics_are_rejected_for_plain_signature(self):
    model, _ = self._make_model()
    with self.assertRaises(ValueError):
      model.predict(
          np.zeros((1, 252, 252, 3), dtype=np.uint8),
          camera_to_image=np.eye(3, dtype=np.float32),
      )

  def test_predict_from_rois_accepts_a_list(self):
    model, _ = self._make_model()
    rois = [np.zeros((252, 252, 3), dtype=np.uint8) for _ in range(2)]
    self.assertEqual(model.predict_from_rois(rois).batch_size, 2)

  def test_roi_from_box_returns_expected_crop(self):
    model, _ = self._make_model()
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    roi = model.roi_from_box(image, (400, 100, 600, 320))
    self.assertEqual(roi.shape, (252, 252, 3))
    self.assertEqual(roi.dtype, np.uint8)

  def test_evaluate_delegates_to_gnm(self):
    prediction = gmr.GMRPrediction(
        identity=np.zeros((1, 253), dtype=np.float32),
        expression=np.zeros((1, 383), dtype=np.float32),
        rotations=np.zeros((1, 4, 3), dtype=np.float32),
        translation=np.zeros((1, 3), dtype=np.float32),
    )
    gnm = mock.Mock(return_value='vertices')
    self.assertEqual(prediction.evaluate(gnm), 'vertices')
    gnm.assert_called_once_with(
        prediction.identity,
        prediction.expression,
        prediction.rotations,
        prediction.translation,
    )

  def test_missing_litert_error_is_actionable(self):
    model, _ = self._make_model()
    model._runner = None  # pylint: disable=protected-access
    with mock.patch.dict('sys.modules', {'ai_edge_litert': None}):
      with self.assertRaisesRegex(ImportError, 'pip install ai-edge-litert'):
        model.predict(np.zeros((1, 252, 252, 3), dtype=np.uint8))


if __name__ == '__main__':
  absltest.main()
