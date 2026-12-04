#!/usr/bin/env python3
"""Train joint multi-task learning model combining KERAAL and KiMoRe datasets."""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
from collections import Counter
from collections.abc import Sized
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rehab_mtl.datasets.intelli_rehab_dataset import IntelliRehabMTLDataset  # noqa: E402
from rehab_mtl.datasets.keraal_dataset import KeraalMTLDataset, collate_keraal_mtl  # noqa: E402
from rehab_mtl.datasets.kimore_dataset import KimoreMTLDataset  # noqa: E402
from rehab_mtl.datasets.label_maps import TASK_MAPPINGS  # noqa: E402
from rehab_mtl.features.angles import NUM_ANGLES  # noqa: E402
from rehab_mtl.features.motion_features import (  # noqa: E402
    MOTION_FEATURE_DIM,
    transform_kinect_sequence_to_motion_features,
)
from rehab_mtl.models.shared_backbone import KeraalSharedBackbone  # noqa: E402
from rehab_mtl.training.engine import evaluate, fit  # noqa: E402

if sys.platform == "win32" and isinstance(sys.stdout, io.TextIOWrapper):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Default weights balancing classification tasks (KERAAL) and quality regression (KiMoRe)
# [CHỈNH SỬA / BỔ SUNG]: Tăng trọng số các task phát hiện lỗi và giảm nhẹ các task dễ (đã >94%)
DEFAULT_TASK_WEIGHTS: dict[str, float] = {
    "exercise": 1.5,              
    "exercise_error_class": 1.2,  
    "global_evaluation": 1.2,     # Đánh giá tổng quát
    "error_type": 1.2,            
    "severity": 0.8,              # Mức độ nghiêm trọng
    "body_part": 0.5,             # Bộ phận cơ thể (đã đạt 96.8%)
    "quality": 1.0,               # Hồi quy chất lượng vận động KiMoRe
}

DEFAULT_CLASS_WEIGHTS: dict[str, torch.Tensor] = {
    "global_evaluation": torch.tensor([0.70, 0.50, 1.80, 8.00], dtype=torch.float32),
    "error_type": torch.tensor([0.65, 0.95, 0.70, 1.05, 8.00], dtype=torch.float32),
    "body_part": torch.tensor([0.60, 0.80, 2.50, 5.00], dtype=torch.float32),
    "severity": torch.tensor([0.80, 1.25], dtype=torch.float32),
    "exercise_error_class": torch.tensor([0.85, 1.10, 0.90, 1.20], dtype=torch.float32),
}


def _parse_task_weights(arg_string: str | None) -> dict[str, float]:
    if not arg_string:
        return dict(DEFAULT_TASK_WEIGHTS)
    weights = dict(DEFAULT_TASK_WEIGHTS)
    for pair in arg_string.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            raise ValueError(f"invalid task weight pair {pair!r}; expected task=weight")
        task, val_str = pair.split("=", 1)
        task = task.strip()
        try:
            val = float(val_str.strip())
        except ValueError as exc:
            raise ValueError(f"invalid weight {val_str!r} for task {task!r}") from exc
        weights[task] = val
    return weights


def compute_keraal_class_weights(
    train_datasets: KeraalMTLDataset | list[Any] | tuple[Any, ...],
    max_weight: float = 2.5,
) -> dict[str, torch.Tensor]:
    """Compute balanced class weights for classification tasks across KERAAL and IntelliRehabDS train splits."""
    datasets = (
        list(train_datasets)
        if isinstance(train_datasets, (list, tuple))
        else [train_datasets]
    )
    task_mappings = getattr(datasets[0], "task_mappings", TASK_MAPPINGS)

    computed: dict[str, torch.Tensor] = {}
    for task_name, mapping in task_mappings.items():
        if task_name == "quality":
            continue
        num_classes = len(mapping)
        counts: Counter[int] = Counter()
        for ds in datasets:
            target_rows = getattr(ds, "target_rows", {})
            sample_ids = getattr(ds, "sample_ids", [])
            for sid in sample_ids:
                row = target_rows.get(sid, {})
                if row.get(f"{task_name}_mask") == "true":
                    raw_val = row.get(f"{task_name}_target")
                    if raw_val in mapping:
                        counts[mapping[raw_val]] += 1
        total_samples = sum(counts.values())
        if total_samples == 0:
            continue
        active_classes = sum(1 for c in range(num_classes) if counts.get(c, 0) > 0)
        weights = []
        for c in range(num_classes):
            cnt = counts.get(c, 0)
            if cnt > 0:
                raw_w = (total_samples / (max(1, active_classes) * cnt)) ** 0.35
                if c == 0 and task_name in ("global_evaluation", "exercise_error_class", "error_type"):
                    raw_w *= 1.25
                w = min(raw_w, max_weight)
            else:
                w = 0.0
            weights.append(w)
        tensor_w = torch.tensor(weights, dtype=torch.float32)
        nonzero_mask = tensor_w > 0
        if nonzero_mask.any():
            mean_w = tensor_w[nonzero_mask].mean()
            if mean_w > 0:
                tensor_w[nonzero_mask] = tensor_w[nonzero_mask] / mean_w
        computed[task_name] = tensor_w
    return computed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Joint multi-task training on KERAAL, KiMoRe, and IntelliRehabDS."
    )
    # KERAAL paths
    parser.add_argument(
        "--keraal-root",
        type=Path,
        default=Path.home() / "Documents" / "KERAAL",
        help="Root directory of KERAAL dataset",
    )
    parser.add_argument(
        "--keraal-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "keraal" / "keraal_manifest.csv",
        help="Path to keraal_manifest.csv",
    )
    parser.add_argument(
        "--keraal-targets",
        type=Path,
        default=PROJECT_ROOT / "data" / "keraal" / "keraal_targets_preview.csv",
        help="Path to keraal_targets_preview.csv",
    )
    parser.add_argument(
        "--keraal-splits",
        type=Path,
        default=PROJECT_ROOT / "data" / "keraal" / "keraal_subject_split_preview.csv",
        help="Path to keraal_subject_split_preview.csv",
    )
    parser.add_argument(
        "--keraal-skeleton-source",
        type=str,
        choices=["kinect", "blazepose", "both"],
        default="kinect",
        help="KERAAL skeleton source: 'kinect' (default), 'blazepose', or 'both'",
    )
    parser.add_argument(
        "--keraal-exercises",
        nargs="+",
        default=["CTK", "ELK", "RTK"],
        choices=["CTK", "ELK", "RTK"],
        help="KERAAL exercise codes to keep (default: CTK ELK RTK)",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Optional checkpoint (.pt) to initialize weights for fine-tuning",
    )

    # KiMoRe paths
    parser.add_argument(
        "--kimore-root",
        type=Path,
        default=Path(r"D:\DATN\KIMORE"),
        help="Root directory of KiMoRe dataset",
    )
    parser.add_argument(
        "--kimore-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "kimore" / "kimore_manifest.csv",
        help="Path to kimore_manifest.csv",
    )
    parser.add_argument(
        "--kimore-targets",
        type=Path,
        default=PROJECT_ROOT / "data" / "kimore" / "kimore_targets_preview.csv",
        help="Path to kimore_targets_preview.csv",
    )
    parser.add_argument(
        "--kimore-splits",
        type=Path,
        default=PROJECT_ROOT / "data" / "kimore" / "kimore_subject_split_preview.csv",
        help="Path to kimore_subject_split_preview.csv",
    )

    # IntelliRehabDS paths
    parser.add_argument(
        "--irds-root",
        type=Path,
        default=Path(r"D:\DATN\IntelliRehabDS"),
        help="Root directory of IntelliRehabDS dataset",
    )
    parser.add_argument(
        "--irds-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "IntelliRehabDS" / "intelli_rehab_manifest.csv",
        help="Path to intelli_rehab_manifest.csv",
    )
    parser.add_argument(
        "--irds-targets",
        type=Path,
        default=PROJECT_ROOT / "data" / "IntelliRehabDS" / "intelli_rehab_targets_preview.csv",
        help="Path to intelli_rehab_targets_preview.csv",
    )
    parser.add_argument(
        "--irds-splits",
        type=Path,
        default=PROJECT_ROOT / "data" / "IntelliRehabDS" / "intelli_rehab_subject_split_preview.csv",
        help="Path to intelli_rehab_subject_split_preview.csv",
    )
    parser.add_argument(
        "--irds-exercises",
        nargs="+",
        default=["SFL", "SFR", "SAL", "SAR", "SFE"],
        choices=["SFL", "SFR", "SAL", "SAR", "SFE"],
        help="IntelliRehabDS exercise codes to keep (default: SFL SFR SAL SAR SFE)",
    )
    parser.add_argument(
        "--no-irds",
        action="store_true",
        help="Disable IntelliRehabDS dataset and train only on KERAAL + KiMoRe",
    )

    # Training parameters
    parser.add_argument(
        "--epochs",
        type=int,
        default=45,  # [CHỈNH SỬA]: Rút ngắn từ 70 về 45 vì mô hình đạt đỉnh sớm quanh Epoch 20-25
        help="Number of epochs (default: 45)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size (default: 16)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate (default: 0.001)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=5e-4,  # [CHỈNH SỬA]: Tăng từ 1e-4 lên 5e-4 để tăng Regularization, giảm Overfitting
        help="AdamW weight decay (default: 5e-4)",
    )
    parser.add_argument(
        "--early-stopping",
        type=int,
        default=10,  # [BỔ SUNG MỚI]: Tự động dừng nếu val loss không cải thiện sau 10 epochs
        help="Early stopping patience in epochs (default: 10, set 0 to disable)",
    )
    parser.add_argument(
        "--lr-scheduler",
        choices=["plateau", "cosine", "none"],
        default="plateau",
        help="LR scheduler type (default: plateau)",
    )
    parser.add_argument(
        "--lr-patience",
        type=int,
        default=6,
        help="Patience epochs for plateau scheduler (default: 6)",
    )
    parser.add_argument(
        "--lr-factor",
        type=float,
        default=0.5,
        help="Decay factor for plateau scheduler (default: 0.5)",
    )
    parser.add_argument(
        "--min-lr",
        type=float,
        default=5e-5,
        help="Minimum LR limit (default: 5e-5)",
    )
    parser.add_argument(
        "--task-weights",
        type=str,
        default=None,
        help="Comma-separated task weights (defaults to DEFAULT_TASK_WEIGHTS)",
    )
    parser.add_argument(
        "--use-class-weights",
        action="store_true",
        default=True,
        help="Apply balanced class weights for KERAAL classification tasks (default: True)",
    )
    parser.add_argument(
        "--pooling",
        choices=["mean", "last"],
        default="mean",
        help="Temporal pooling: 'mean' (Masked GAP) or 'last' (default: mean)",
    )
    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply 3D skeleton augmentation on train batches (default: True)",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to train on ('cuda' or 'cpu')",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "combined_mtl_v1",
        help="Directory to save model checkpoints and logs",
    )
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Preload datasets into memory for maximum training speed",
    )
    # [BỔ SUNG MỚI]: Cấu hình góc lâm sàng và cố định 90 frames cho Joint MTL
    parser.add_argument(
        "--input-dim",
        type=int,
        default=NUM_ANGLES,
        help=f"Input feature dimension per frame (default: {NUM_ANGLES} joint angles)",
    )
    parser.add_argument(
        "--target-length",
        type=int,
        default=90,
        help="Fixed sequence length in frames (default: 90 frames, ~3s at 30 FPS)",
    )
    parser.add_argument(
        "--no-angles",
        action="store_true",
        help="Disable 12-angle conversion and use raw 3D coordinates (25x3=75)",
    )
    parser.add_argument(
        "--feature-set",
        choices=("angles", "motion"),
        default="angles",
        help=f"angles: {NUM_ANGLES} góc (mặc định) | motion: làm mượt + góc + vận tốc góc + 2 độ cao cổ tay "
        f"= {MOTION_FEATURE_DIM}",
    )
    parser.add_argument("--seed", type=int, default=None, help="Seed cố định để so sánh các lần chạy")
    parser.add_argument(
        "--min-epochs",
        type=int,
        default=0,
        help="Chỉ chọn best checkpoint / đếm early stopping từ epoch này (mặc định 0 = như cũ)",
    )
    # UI-PRMD (tùy chọn): 4 bài vai, chỉ có nhãn exercise + global_evaluation
    parser.add_argument("--no-uiprmd", action="store_true", help="Không dùng UI-PRMD")
    parser.add_argument("--uiprmd-root", type=Path, default=PROJECT_ROOT / "data" / "raw" / "ui_prmd")
    parser.add_argument("--uiprmd-dir", type=Path, default=PROJECT_ROOT / "data" / "ui_prmd",
                        help="Thư mục chứa 3 CSV của UI-PRMD")
    return parser


class MotionFeatureDataset(Dataset):
    """Bọc dataset trả về xyz thô [T, 25, 3] -> đặc trưng motion [target_length, MOTION_FEATURE_DIM] (có cache)."""

    def __init__(self, base: Any, target_length: int) -> None:
        self.base = base
        self.target_length = target_length
        self._cache: dict[int, dict[str, Any]] = {}

    def __getattr__(self, name: str) -> Any:  # sample_ids, target_rows... lấy từ dataset gốc
        if name == "base":
            raise AttributeError(name)
        return getattr(self.base, name)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index not in self._cache:
            item = dict(self.base[index])
            feats = transform_kinect_sequence_to_motion_features(item["xyz"].numpy(), self.target_length)
            item["xyz"] = torch.from_numpy(feats)
            item["length"] = self.target_length
            self._cache[index] = item
        return self._cache[index]


def main() -> int:
    args = build_arg_parser().parse_args()
    device = torch.device(args.device)
    task_weights = _parse_task_weights(args.task_weights)

    print("=" * 70)
    print("  JOINT MULTI-TASK LEARNING: KERAAL + KIMORE + INTELLIREHABDS")
    # Auto-detect nested folder structures (common when unzipping on Colab/Linux)
    keraal_root = args.keraal_root
    if not (keraal_root / "group1A").is_dir() and not (keraal_root / "group3").is_dir():
        for candidate in [keraal_root / keraal_root.name, keraal_root / "KERAAL", keraal_root / "keraal"]:
            if (candidate / "group1A").is_dir() or (candidate / "group3").is_dir():
                print(f"[INFO] Auto-detected nested KERAAL root: {candidate}")
                keraal_root = candidate
                break

    kimore_root = args.kimore_root
    if not (kimore_root / "CG").is_dir() and not (kimore_root / "cg").is_dir():
        for candidate in [kimore_root / kimore_root.name, kimore_root / "KIMORE", kimore_root / "kimore"]:
            if (candidate / "CG").is_dir() or (candidate / "cg").is_dir():
                print(f"[INFO] Auto-detected nested KiMoRe root: {candidate}")
                kimore_root = candidate
                break

    irds_root = args.irds_root
    if not (irds_root / "SkeletonData").is_dir() and not (irds_root / "Simplified").is_dir():
        for candidate in [irds_root / irds_root.name, irds_root / "IntelliRehabDS", irds_root / "intellirehabds"]:
            if (candidate / "SkeletonData").is_dir() or (candidate / "Simplified").is_dir():
                print(f"[INFO] Auto-detected nested IntelliRehabDS root: {candidate}")
                irds_root = candidate
                break

    use_irds = (
        not args.no_irds
        and irds_root.is_dir()
        and args.irds_manifest.is_file()
        and args.irds_targets.is_file()
        and args.irds_splits.is_file()
    )

    print("=" * 70)
    print(f"Device:           {device}")
    print(f"KERAAL Root:      {keraal_root}")
    print(f"KERAAL Exercises: {', '.join(args.keraal_exercises)} (Source: {args.keraal_skeleton_source})")
    print(f"KiMoRe Root:      {kimore_root}")
    if use_irds:
        print(f"IRDS Root:        {irds_root} (Exercises: {', '.join(args.irds_exercises)})")
    else:
        print("IRDS Dataset:     DISABLED or not found")
    print(f"Epochs:           {args.epochs} | Batch size: {args.batch_size} | Initial LR: {args.lr}")
    print(f"Pooling Strategy: {args.pooling.upper()} (Masked Global Average Pooling)")
    print(f"Augmentation:     {'ENABLED' if args.augment else 'DISABLED'}")
    print(f"Task Weights:     {task_weights}")
    print(f"Output Directory: {args.output_dir}")
    print("=" * 70)

    # 1. Initialize Datasets
    if args.seed is not None:
        torch.manual_seed(args.seed)
    motion = args.feature_set == "motion"
    # motion: dataset trả xyz thô, MotionFeatureDataset tính đặc trưng
    use_angles = not args.no_angles and not motion
    target_length = args.target_length
    effective_input_dim = MOTION_FEATURE_DIM if motion else (75 if args.no_angles else args.input_dim)

    print("\n--> Loading KERAAL Datasets...")
    keraal_train = KeraalMTLDataset(
        keraal_root,
        split="train",
        manifest_path=args.keraal_manifest,
        targets_path=args.keraal_targets,
        split_path=args.keraal_splits,
        preload=args.preload,
        use_angles=use_angles,
        target_length=target_length,
        skeleton_source=args.keraal_skeleton_source,
        allowed_exercises=args.keraal_exercises,
    )
    keraal_val = KeraalMTLDataset(
        keraal_root,
        split="validation",
        manifest_path=args.keraal_manifest,
        targets_path=args.keraal_targets,
        split_path=args.keraal_splits,
        preload=args.preload,
        use_angles=use_angles,
        target_length=target_length,
        skeleton_source=args.keraal_skeleton_source,
        allowed_exercises=args.keraal_exercises,
    )
    keraal_test = KeraalMTLDataset(
        keraal_root,
        split="test",
        manifest_path=args.keraal_manifest,
        targets_path=args.keraal_targets,
        split_path=args.keraal_splits,
        preload=args.preload,
        use_angles=use_angles,
        target_length=target_length,
        skeleton_source=args.keraal_skeleton_source,
        allowed_exercises=args.keraal_exercises,
    )

    print("--> Loading KiMoRe Datasets...")
    kimore_train = KimoreMTLDataset(
        kimore_root,
        split="train",
        manifest_path=args.kimore_manifest,
        targets_path=args.kimore_targets,
        split_path=args.kimore_splits,
        preload=args.preload,
        use_angles=use_angles,
        target_length=target_length,
    )
    kimore_val = KimoreMTLDataset(
        kimore_root,
        split="validation",
        manifest_path=args.kimore_manifest,
        targets_path=args.kimore_targets,
        split_path=args.kimore_splits,
        preload=args.preload,
        use_angles=use_angles,
        target_length=target_length,
    )
    kimore_test = KimoreMTLDataset(
        kimore_root,
        split="test",
        manifest_path=args.kimore_manifest,
        targets_path=args.kimore_targets,
        split_path=args.kimore_splits,
        preload=args.preload,
        use_angles=use_angles,
        target_length=target_length,
    )

    train_parts: list[Any] = [keraal_train, kimore_train]
    val_parts: list[Any] = [keraal_val, kimore_val]
    test_parts: list[Any] = [keraal_test, kimore_test]
    cls_train_datasets: list[Any] = [keraal_train]

    irds_counts = (0, 0, 0)
    if use_irds:
        print("--> Loading IntelliRehabDS Datasets (Method 2)...")
        irds_train = IntelliRehabMTLDataset(
            irds_root,
            split="train",
            manifest_path=args.irds_manifest,
            targets_path=args.irds_targets,
            split_path=args.irds_splits,
            preload=args.preload,
            use_angles=use_angles,
            target_length=target_length,
            allowed_exercises=args.irds_exercises,
        )
        irds_val = IntelliRehabMTLDataset(
            irds_root,
            split="validation",
            manifest_path=args.irds_manifest,
            targets_path=args.irds_targets,
            split_path=args.irds_splits,
            preload=args.preload,
            use_angles=use_angles,
            target_length=target_length,
            allowed_exercises=args.irds_exercises,
        )
        irds_test = IntelliRehabMTLDataset(
            irds_root,
            split="test",
            manifest_path=args.irds_manifest,
            targets_path=args.irds_targets,
            split_path=args.irds_splits,
            preload=args.preload,
            use_angles=use_angles,
            target_length=target_length,
            allowed_exercises=args.irds_exercises,
        )
        train_parts.append(irds_train)
        val_parts.append(irds_val)
        test_parts.append(irds_test)
        cls_train_datasets.append(irds_train)
        irds_counts = (len(irds_train), len(irds_val), len(irds_test))

    # UI-PRMD: CSV cùng schema IntelliRehabDS, khung xương đã đổi sang 25 khớp Kinect
    uiprmd: dict[str, Any] = {}
    # Tự tắt nếu chưa có dữ liệu (cần chạy scripts/ui_prmd/build_uiprmd_manifest.py trước)
    use_uiprmd = (
        not args.no_uiprmd
        and (args.uiprmd_root / "kinect25").is_dir()
        and all((args.uiprmd_dir / f).is_file() for f in (
            "uiprmd_manifest.csv", "uiprmd_targets_preview.csv", "uiprmd_subject_split_preview.csv"))
    )
    if not use_uiprmd:
        print("--> UI-PRMD:        DISABLED or not found")
    else:
        print("--> Loading UI-PRMD Datasets...")
        uiprmd = {
            split: IntelliRehabMTLDataset(
                args.uiprmd_root,
                split=split,
                manifest_path=args.uiprmd_dir / "uiprmd_manifest.csv",
                targets_path=args.uiprmd_dir / "uiprmd_targets_preview.csv",
                split_path=args.uiprmd_dir / "uiprmd_subject_split_preview.csv",
                preload=args.preload,
                use_angles=use_angles,
                target_length=target_length,
            )
            for split in ("train", "validation", "test")
        }

    per_dataset_tests: dict[str, Any] = {"KERAAL": keraal_test, "KiMoRe": kimore_test}
    if use_irds:
        per_dataset_tests["IRDS"] = irds_test
    if motion:
        def _wrap(ds: Any) -> Any:
            return MotionFeatureDataset(ds, target_length)

        train_parts, val_parts, test_parts = ([_wrap(d) for d in p] for p in (train_parts, val_parts, test_parts))
        cls_train_datasets = [_wrap(d) for d in cls_train_datasets]
        uiprmd = {s: _wrap(d) for s, d in uiprmd.items()}
        per_dataset_tests = {k: _wrap(d) for k, d in per_dataset_tests.items()}
    if uiprmd:
        train_parts.append(uiprmd["train"])
        val_parts.append(uiprmd["validation"])
        test_parts.append(uiprmd["test"])
        cls_train_datasets.append(uiprmd["train"])
        per_dataset_tests["UI-PRMD"] = uiprmd["test"]
        print(f"    * UI-PRMD: train={len(uiprmd['train'])} val={len(uiprmd['validation'])} "
              f"test={len(uiprmd['test'])}")

    # 2. Concatenate Datasets
    combined_train = ConcatDataset(train_parts)
    combined_val = ConcatDataset(val_parts)
    combined_test = ConcatDataset(test_parts)

    print("\n--> Dataset Inventory (Subject-Disjoint):")
    print(
        f"    * TRAIN : KERAAL={len(keraal_train):3} + KiMoRe={len(kimore_train):3} + "
        f"IRDS={irds_counts[0]:4} => Total={len(combined_train):4} clips"
    )
    print(
        f"    * VAL   : KERAAL={len(keraal_val):3} + KiMoRe={len(kimore_val):3} + "
        f"IRDS={irds_counts[1]:4} => Total={len(combined_val):4} clips"
    )
    print(
        f"    * TEST  : KERAAL={len(keraal_test):3} + KiMoRe={len(kimore_test):3} + "
        f"IRDS={irds_counts[2]:4} => Total={len(combined_test):4} clips"
    )
    print(f"    * Features: {effective_input_dim} dims | Length: {target_length} frames")

    train_loader = DataLoader(
        combined_train,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_keraal_mtl,
    )
    val_loader = DataLoader(
        combined_val,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_keraal_mtl,
    )
    test_loader = DataLoader(
        combined_test,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_keraal_mtl,
    )

    # Class weights for KERAAL + IntelliRehabDS classification tasks
    class_weights = None
    if args.use_class_weights:
        class_weights = compute_keraal_class_weights(cls_train_datasets)

    # 3. Model & Optimizer
    # [CHỈNH SỬA / BỔ SUNG]: Khởi tạo model với input_dim=12 cho 12 góc lâm sàng
    model = KeraalSharedBackbone(
        input_dim=effective_input_dim,
        pooling=args.pooling,
    ).to(device)
    if args.init_checkpoint is not None:
        ckpt = torch.load(args.init_checkpoint, map_location=device, weights_only=True)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        current_state = model.state_dict()
        for k, v in state_dict.items():
            if k in current_state:
                if current_state[k].shape == v.shape:
                    current_state[k] = v
                elif k.startswith("heads.") and v.shape[0] < current_state[k].shape[0]:
                    # Copy overlapping classes (e.g. CTK, ELK, RTK from a 3-class checkpoint into an 8-class head)
                    current_state[k][: v.shape[0]] = v
        model.load_state_dict(current_state)
        print(f"[INFO] Loaded initial weights from: {args.init_checkpoint}")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = None
    if args.lr_scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=args.lr_factor,
            patience=args.lr_patience,
            min_lr=args.min_lr,
        )
    elif args.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
            eta_min=args.min_lr,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 4. Fit Model
    print("\n--> Starting Joint Training...\n")
    history = fit(
        model=model,
        train_batches=train_loader,
        validation_batches=val_loader,
        optimizer=optimizer,
        epochs=args.epochs,
        device=device,
        task_weights=task_weights,
        class_weights=class_weights,
        scheduler=scheduler,
        checkpoint_dir=args.output_dir,
        augment=args.augment,
        early_stopping_patience=args.early_stopping if args.early_stopping > 0 else None,
        min_epochs=args.min_epochs,
        verbose=True,
    )

    history_path = args.output_dir / "training_history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"\n[OK] Training history saved to: {history_path}")

    # 5. Evaluate on Unseen Test Sets
    best_model_path = args.output_dir / "best_model.pt"
    if best_model_path.is_file():
        print(f"\n--> Loading best model checkpoint: {best_model_path}")
        model.load_state_dict(torch.load(best_model_path, map_location=device))

    print("\n--> Evaluating on Combined TEST Set...")
    combined_test_results = evaluate(
        model=model,
        batches=test_loader,
        device=device,
        task_weights=task_weights,
    )

    print("\n" + "=" * 65)
    print("           COMBINED TEST SET EVALUATION RESULTS")
    print("=" * 65)
    print(f"Overall Test Loss: {combined_test_results['loss']:.4f}")
    print("\nClassification Tasks (KERAAL):")
    for t_name, acc in combined_test_results.get("task_accuracies", {}).items():
        f1 = combined_test_results.get("task_macro_f1", {}).get(t_name, 0.0)
        cnt = combined_test_results.get("task_sample_counts", {}).get(t_name, 0)
        print(f"  * {t_name:22}: Accuracy={acc * 100:5.1f}% | Macro F1={f1:.4f} (N={cnt})")

    if "quality" in combined_test_results.get("task_mae", {}):
        mae = combined_test_results["task_mae"]["quality"]
        rmse = combined_test_results["task_rmse"]["quality"]
        cnt = combined_test_results.get("task_sample_counts", {}).get("quality", 0)
        print("\nMovement Quality Scoring Task (KiMoRe):")
        print(f"  * Normalized Quality MAE:  {mae:.4f}  (Scale 0.0 - 1.0)")
        print(f"  * Normalized Quality RMSE: {rmse:.4f}  (Scale 0.0 - 1.0)")
        print(f"  * Raw EAAQ Score MAE:      {mae * 50.0:.2f} / 50 clinical score")
        print(f"  * Raw EAAQ Score RMSE:     {rmse * 50.0:.2f} / 50 clinical score (N={cnt})")
    print("=" * 65)

    # Đánh giá riêng từng bộ dữ liệu để so sánh giữa các lần train
    combined_test_results["per_dataset"] = {}
    print("\nPer-dataset TEST (Macro F1 / Accuracy):")
    for name, ds in per_dataset_tests.items():
        if len(ds) == 0:
            continue
        res = evaluate(
            model=model,
            batches=DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_keraal_mtl),
            device=device,
            task_weights=task_weights,
        )
        combined_test_results["per_dataset"][name] = res
        parts = [
            f"{t}={res['task_macro_f1'].get(t, 0.0):.3f}/{acc * 100:.1f}%"
            for t, acc in res.get("task_accuracies", {}).items()
            if res.get("task_sample_counts", {}).get(t, 0) > 0
        ]
        if res.get("task_sample_counts", {}).get("quality", 0) > 0:
            parts.append(f"quality_MAE={res['task_mae']['quality']:.4f}")
        print(f"  * {name:8}: " + " | ".join(parts))

    test_eval_path = args.output_dir / "test_evaluation.json"
    with test_eval_path.open("w", encoding="utf-8") as f:
        json.dump(combined_test_results, f, indent=2)
    print(f"[OK] Test evaluation report saved to: {test_eval_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
