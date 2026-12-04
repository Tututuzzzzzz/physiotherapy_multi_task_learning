"""Kiểm thử bộ đặc trưng motion (góc + vận tốc góc + độ cao cổ tay)."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from rehab_mtl.features.angles import NUM_ANGLES, transform_kinect_sequence_to_angles
from rehab_mtl.features.motion_features import (
    MOTION_FEATURE_DIM,
    smooth_xyz,
    transform_kinect_sequence_to_motion_features,
)
from rehab_mtl.training.engine import augment_skeleton_batch


def _sequence(t: int = 120) -> np.ndarray:
    rng = np.random.default_rng(0)
    base = rng.normal(size=(1, 25, 3)).astype(np.float32)
    return base + 0.01 * rng.normal(size=(t, 25, 3)).astype(np.float32)


class MotionFeaturesTest(unittest.TestCase):
    def test_shape_and_angle_columns(self) -> None:
        xyz = _sequence()
        feats = transform_kinect_sequence_to_motion_features(xyz, target_length=90)
        self.assertEqual(feats.shape, (90, MOTION_FEATURE_DIM))
        self.assertEqual(MOTION_FEATURE_DIM, 2 * NUM_ANGLES + 2)
        self.assertTrue(np.isfinite(feats).all())
        # NUM_ANGLES cột đầu = góc tính trên khung xương đã làm mượt
        expected = transform_kinect_sequence_to_angles(smooth_xyz(xyz).astype(np.float32), target_length=90)
        np.testing.assert_allclose(feats[:, :NUM_ANGLES], expected, atol=1e-5)

    def test_short_sequence(self) -> None:
        feats = transform_kinect_sequence_to_motion_features(_sequence(4), target_length=90)
        self.assertEqual(feats.shape, (90, MOTION_FEATURE_DIM))

    def test_augment_keeps_negative_motion_columns(self) -> None:
        x = torch.zeros(2, 90, MOTION_FEATURE_DIM)
        x[..., NUM_ANGLES:] = -1.0
        out = augment_skeleton_batch(x, torch.tensor([90, 90]))
        self.assertTrue((out[..., :NUM_ANGLES] >= 0).all())
        self.assertTrue((out[..., NUM_ANGLES:] < -0.5).all())


if __name__ == "__main__":
    unittest.main()
