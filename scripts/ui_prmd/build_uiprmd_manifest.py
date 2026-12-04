"""Tạo manifest / targets / split cho UI-PRMD theo schema của IntelliRehabDS.

- Chỉ lấy 4 bài vai m07-m10 (tác giả ghi chú forward kinematics phần chân chưa đúng).
- File positions lưu offset so với khớp cha -> forward kinematics bằng file angles
  (theo Animation.m của tác giả), đổi sang 25 khớp Kinect v2 rồi ghi file dạng
  "Simplified" (75 số / dòng) vào <root>/kinect25/, để IntelliRehabMTLDataset đọc trực tiếp.
- Người s07, s10 làm bằng tay trái -> lật về bên phải.
- Chỉ có nhãn thật: exercise + global_evaluation (Correct/Incorrect); các head khác bị mask.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT_ROOT / "data" / "raw" / "ui_prmd"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "ui_prmd"

MOVEMENT_TO_EXERCISE = {
    7: "SAR",   # Standing shoulder abduction -> gộp với SAR của IntelliRehabDS
    8: "SER",   # Standing shoulder extension
    9: "SIR",   # Standing shoulder internal-external rotation
    10: "SCR",  # Standing shoulder scaption
}
LEFT_SIDE_SUBJECTS = {7, 10}
FOLDERS = {
    "Correct": ("Segmented Movements", ""),
    "Incorrect": ("Incorrect Segmented Movements", "_inc"),
}
FILE_RE = re.compile(r"^m(?P<m>\d+)_s(?P<s>\d+)_e(?P<e>\d+)_positions(?:_inc)?\.txt$")
TASKS = ("exercise", "exercise_error_class", "global_evaluation", "error_type", "severity", "body_part")

# (khớp, khớp cha, khớp lấy góc quay, có nhân dồn chuỗi quay của khớp cha) - index 0-based.
# Giữ nguyên cách tác giả làm: nhánh tay/chân chỉ dùng góc của ngực/hông, không dồn từ gốc.
_FK_CHAIN = (
    (1, 0, 0, False), (2, 1, 1, True), (3, 2, 2, True), (4, 3, 3, True), (5, 4, 4, True),
    (6, 2, 2, False), (7, 6, 6, True), (8, 7, 7, True), (9, 8, 8, True),
    (10, 2, 2, False), (11, 10, 10, True), (12, 11, 11, True), (13, 12, 12, True),
    (14, 0, 0, False), (15, 14, 14, True), (16, 15, 15, True), (17, 16, 16, True),
    (18, 0, 0, False), (19, 18, 18, True), (20, 19, 19, True), (21, 20, 20, True),
)
# Kinect v2 (25) <- Brekel (22). Không có bàn tay/ngón: dùng cổ tay.
_KINECT25_FROM_BREKEL = (
    0, 1, 3, 4,              # SpineBase, SpineMid, Neck, Head
    7, 8, 9, 9,              # ShoulderL, ElbowL, WristL, HandL
    11, 12, 13, 13,          # ShoulderR, ElbowR, WristR, HandR
    14, 15, 16, 17,          # HipL, KneeL, AnkleL, FootL
    18, 19, 20, 21,          # HipR, KneeR, AnkleR, FootR
    2,                       # SpineShoulder <- Chest
    9, 9, 13, 13,            # HandTip/Thumb L, R
)
# Cặp khớp trái <-> phải trong thứ tự Kinect v2
_MIRROR_ORDER = np.array([0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 16, 17, 18, 19, 12, 13, 14, 15, 20, 23, 24, 21, 22])


def _euler_zyx(angles_deg: np.ndarray) -> np.ndarray:
    """[T, 3] độ (x, y, z) -> [T, 3, 3], R = Rz @ Ry @ Rx."""
    x, y, z = np.deg2rad(angles_deg).T
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    one, zero = np.ones_like(x), np.zeros_like(x)
    rx = np.stack([one, zero, zero, zero, cx, -sx, zero, sx, cx], -1).reshape(-1, 3, 3)
    ry = np.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], -1).reshape(-1, 3, 3)
    rz = np.stack([cz, -sz, zero, sz, cz, zero, zero, zero, one], -1).reshape(-1, 3, 3)
    return rz @ ry @ rx


def load_skeleton(positions_path: Path, angles_path: Path) -> np.ndarray:
    """Đọc cặp file positions/angles -> [T, 25, 3] (mét, Y hướng lên)."""
    pos = np.loadtxt(positions_path, delimiter=",", dtype=np.float64, ndmin=2).reshape(-1, 22, 3)
    ang = np.loadtxt(angles_path, delimiter=",", dtype=np.float64, ndmin=2).reshape(-1, 22, 3)
    frames = min(len(pos), len(ang))
    pos, ang = pos[:frames], ang[:frames]
    local = [_euler_zyx(ang[:, j]) for j in range(22)]
    rot: dict[int, np.ndarray] = {}
    joints = pos.copy()
    for joint, parent, angle_joint, chained in _FK_CHAIN:
        r = rot[parent] @ local[angle_joint] if chained else local[angle_joint]
        rot[joint] = r
        joints[:, joint] = np.einsum("tij,tj->ti", r, pos[:, joint]) + joints[:, parent]
    return (joints[:, _KINECT25_FROM_BREKEL] / 100.0).astype(np.float32)  # Brekel tính bằng cm


def mirror_left_right(xyz: np.ndarray) -> np.ndarray:
    """Lật trái/phải: đổi chỗ khớp hai bên và đảo dấu trục X."""
    out = xyz[:, _MIRROR_ORDER].copy()
    out[..., 0] *= -1
    return out


def scan_and_convert(root: Path) -> list[dict[str, object]]:
    out_dir = root / "kinect25"
    out_dir.mkdir(exist_ok=True)
    samples = []
    for label, (folder, suffix) in FOLDERS.items():
        pos_dir = root / folder / "Kinect" / "Positions"
        if not pos_dir.is_dir():
            raise FileNotFoundError(f"Không thấy {pos_dir} - hãy giải nén dữ liệu Kinect trước")
        for path in sorted(pos_dir.glob("*.txt")):
            match = FILE_RE.match(path.name)
            if not match:
                continue
            movement, subject, episode = (int(match[k]) for k in ("m", "s", "e"))
            if movement not in MOVEMENT_TO_EXERCISE:
                continue
            angles = root / folder / "Kinect" / "Angles" / path.name.replace("_positions", "_angles")
            if not angles.exists():
                continue
            xyz = load_skeleton(path, angles)
            if subject in LEFT_SIDE_SUBJECTS:
                xyz = mirror_left_right(xyz)
            sample_id = f"UIPRMD-m{movement:02d}_s{subject:02d}_e{episode:02d}{suffix}"
            out_path = out_dir / f"{sample_id}.txt"
            np.savetxt(out_path, xyz.reshape(len(xyz), -1), delimiter=",", fmt="%.6f")
            samples.append({
                "sample_id": sample_id,
                "dataset": "ui_prmd",
                "group": "UIPRMD",
                "subject_id": f"ui_prmd:{subject:02d}",
                "subject_token": f"{subject:02d}",
                "gesture_code": f"m{movement:02d}",
                "exercise_code": MOVEMENT_TO_EXERCISE[movement],
                "repetition_num": episode,
                "correct_label": label,
                "position": "stand",
                "mirror": "true" if subject in LEFT_SIDE_SUBJECTS else "false",
                "kinect_path": out_path.relative_to(root).as_posix(),
                "kinect_frame_count": len(xyz),
                "status": "ok",
            })
    return samples


def split_subjects(subjects: list[str], seed: int, val_count: int, test_count: int) -> dict[str, str]:
    order = sorted(subjects)
    random.Random(seed).shuffle(order)
    result = {s: "test" for s in order[:test_count]}
    result.update({s: "validation" for s in order[test_count:test_count + val_count]})
    result.update({s: "train" for s in order[test_count + val_count:]})
    return result


def target_row(sample: dict[str, object]) -> dict[str, object]:
    row: dict[str, object] = {k: sample[k] for k in ("sample_id", "dataset", "group", "subject_token",
                                                      "gesture_code", "exercise_code", "kinect_frame_count")}
    row.update(quality_target="", quality_mask="false", quality_resolution="not_applicable")
    for task in TASKS:
        row.update({f"{task}_target": "", f"{task}_mask": "false", f"{task}_resolution": "not_applicable"})
    row.update(exercise_target=sample["exercise_code"], exercise_mask="true", exercise_resolution="movement_number")
    row.update(global_evaluation_target=sample["correct_label"], global_evaluation_mask="true",
               global_evaluation_resolution="folder")
    return row


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uiprmd-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-subjects", type=int, default=2)
    parser.add_argument("--test-subjects", type=int, default=1)
    args = parser.parse_args()

    samples = scan_and_convert(args.uiprmd_root)
    if not samples:
        print("Không tìm thấy mẫu nào", file=sys.stderr)
        return 1
    splits = split_subjects(
        sorted({str(s["subject_id"]) for s in samples}), args.seed, args.val_subjects, args.test_subjects
    )

    write_csv(args.output_dir / "uiprmd_manifest.csv", samples)
    write_csv(args.output_dir / "uiprmd_targets_preview.csv", [target_row(s) for s in samples])
    write_csv(
        args.output_dir / "uiprmd_subject_split_preview.csv",
        [{k: s[k] for k in ("sample_id", "subject_id", "group", "subject_token", "exercise_code")}
         | {"split": splits[str(s["subject_id"])]} for s in samples],
    )

    print(f"UI-PRMD: {len(samples)} mẫu -> {args.output_dir}")
    for name in ("train", "validation", "test"):
        subs = sorted(s for s, v in splits.items() if v == name)
        count = sum(1 for s in samples if splits[str(s["subject_id"])] == name)
        print(f"  {name:10}: {len(subs)} người {subs} - {count} clip")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
