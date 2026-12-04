"""Bộ đặc trưng "motion": NUM_ANGLES góc + NUM_ANGLES vận tốc góc + 2 độ cao cổ tay so với đầu.

Khung xương được làm mượt Savitzky-Golay trước khi tính. NUM_ANGLES cột đầu giống
transform_kinect_sequence_to_angles nên augmentation góc vẫn áp dụng cho [:NUM_ANGLES].
"""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from rehab_mtl.features import angles as A

MOTION_FEATURE_DIM = 2 * A.NUM_ANGLES + 2  # 14 góc -> 30
VELOCITY_SCALE = 10.0  # đưa vận tốc góc (rad/frame) về cùng cỡ với góc


def smooth_xyz(xyz: np.ndarray, window: int = 7, polyorder: int = 2) -> np.ndarray:
    """Làm mượt theo thời gian; chuỗi quá ngắn thì giữ nguyên."""
    t = len(xyz)
    w = min(window, t if t % 2 else t - 1)
    return savgol_filter(xyz, w, polyorder, axis=0) if w > polyorder + 2 else xyz


def wrist_height(xyz: np.ndarray) -> np.ndarray:
    """Độ cao cổ tay trái/phải so với đầu, chia chiều dài thân trung bình -> [T, 2]."""
    torso = np.linalg.norm(xyz[:, A.SPINE_SHOULDER] - xyz[:, A.SPINE_BASE], axis=1).mean() + 1e-6
    head = xyz[:, A.HEAD, 1]
    return np.stack(
        [(xyz[:, A.WRIST_LEFT, 1] - head) / torso, (xyz[:, A.WRIST_RIGHT, 1] - head) / torso], axis=1
    )


def transform_kinect_sequence_to_motion_features(xyz: np.ndarray, target_length: int = 90) -> np.ndarray:
    """[T, 25, 3] -> [target_length, MOTION_FEATURE_DIM]."""
    xyz = smooth_xyz(np.asarray(xyz, dtype=np.float32).reshape(len(xyz), 25, 3)).astype(np.float32)
    ang = A.transform_kinect_sequence_to_angles(xyz, target_length=target_length)
    vel = np.diff(ang, axis=0, prepend=ang[:1]) * VELOCITY_SCALE
    wrist = A.resample_sequence_to_fixed_length(wrist_height(xyz), target_length)
    return np.concatenate([ang, vel, wrist], axis=1).astype(np.float32)
