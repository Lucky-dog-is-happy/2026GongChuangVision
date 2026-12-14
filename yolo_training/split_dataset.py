#!/usr/bin/env python3
"""Validate YOLO labels and split raw images/labels into dataset/{train,val}."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import random
import shutil
import sys

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VALID_CLASS_IDS = set(range(6))  # 0..5 -> 1..6 (red, yellow, blue, green, black, sky-blue)
DEFAULT_SRC = Path(__file__).resolve().parent / "raw_capture"
DEFAULT_DATASET_DIR = Path(__file__).resolve().parent / "dataset"


@dataclass
class SplitSummary:
    total_images: int
    train_count: int
    val_count: int
    positive_images: int
    negative_images: int
    total_boxes: int
    class_counts: dict[int, int]


def validate_label_file(label_path: Path) -> tuple[int, dict[int, int]]:
    """Validate one YOLO label file and return (box_count, per_class_counts)."""
    counts = {c: 0 for c in VALID_CLASS_IDS}
    if not label_path.exists():
        return 0, counts

    box_count = 0
    lines = label_path.read_text(encoding="utf-8").splitlines()
    for lineno, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(
                f"{label_path}:{lineno}: expected 5 fields (cls xc yc w h), got {len(parts)}: {line!r}"
            )
        try:
            cls_id = int(parts[0])
            xc, yc, w, h = (float(v) for v in parts[1:])
        except ValueError as exc:
            raise ValueError(f"{label_path}:{lineno}: invalid numeric value: {line!r}") from exc

        if cls_id not in VALID_CLASS_IDS:
            raise ValueError(
                f"{label_path}:{lineno}: class id {cls_id} out of range 0..5 (1..6 colors)"
            )
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            raise ValueError(
                f"{label_path}:{lineno}: normalized bbox out of range (0..1): {line!r}"
            )
        counts[cls_id] += 1
        box_count += 1

    return box_count, counts


def collect_samples(src_dir: Path) -> list[tuple[Path, Path | None]]:
    """Collect (image_path, label_path_or_None) pairs from flat or images/labels tree."""
    if not src_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {src_dir}")

    images_sub = src_dir / "images"
    labels_sub = src_dir / "labels"
    search_root = images_sub if images_sub.is_dir() else src_dir

    samples: list[tuple[Path, Path | None]] = []
    for path in sorted(search_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        if images_sub.is_dir() and labels_sub.is_dir():
            rel = path.relative_to(images_sub)
            candidate_label = (labels_sub / rel).with_suffix(".txt")
        else:
            candidate_label = path.with_suffix(".txt")
        samples.append((path, candidate_label if candidate_label.exists() else None))
    return samples


def _clear_split_dirs(dataset_dir: Path) -> None:
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        target = dataset_dir / sub
        if not target.exists():
            continue
        for item in target.iterdir():
            if item.name == ".gitkeep":
                continue
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()


def split_dataset(
    src_dir: Path,
    dataset_dir: Path,
    val_ratio: float = 0.15,
    seed: int = 42,
    clear: bool = False,
    require_labels: bool = False,
) -> SplitSummary:
    """Validate labels and split collected samples into dataset/{images,labels}/{train,val}."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    samples = collect_samples(src_dir)
    if len(samples) < 2:
        raise ValueError(f"Need at least 2 images in {src_dir} to split train/val, found {len(samples)}")

    positive_images = 0
    negative_images = 0
    total_boxes = 0
    class_counts = {c: 0 for c in VALID_CLASS_IDS}

    for img_path, lbl_path in samples:
        if lbl_path is None:
            if require_labels:
                raise ValueError(f"Missing label file for image (--require-labels): {img_path}")
            negative_images += 1
            continue
        boxes, cls_map = validate_label_file(lbl_path)
        if boxes == 0:
            negative_images += 1
        else:
            positive_images += 1
            total_boxes += boxes
            for cid, cnt in cls_map.items():
                class_counts[cid] += cnt

    if clear:
        _clear_split_dirs(dataset_dir)

    for split in ("train", "val"):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * val_ratio)))
    if val_count >= len(shuffled):
        val_count = len(shuffled) - 1

    val_samples = shuffled[:val_count]
    train_samples = shuffled[val_count:]

    def _copy_split(items: list[tuple[Path, Path | None]], split: str) -> None:
        used_stems: set[str] = set()
        for img_path, lbl_path in items:
            stem = img_path.stem
            if stem in used_stems:
                idx = 1
                while f"{stem}_{idx}" in used_stems:
                    idx += 1
                stem = f"{stem}_{idx}"
            used_stems.add(stem)

            dst_img = dataset_dir / "images" / split / f"{stem}{img_path.suffix.lower()}"
            dst_lbl = dataset_dir / "labels" / split / f"{stem}.txt"
            shutil.copy2(img_path, dst_img)
            if lbl_path is not None and lbl_path.exists():
                shutil.copy2(lbl_path, dst_lbl)
            else:
                dst_lbl.write_text("", encoding="utf-8")

    _copy_split(train_samples, "train")
    _copy_split(val_samples, "val")

    return SplitSummary(
        total_images=len(samples),
        train_count=len(train_samples),
        val_count=len(val_samples),
        positive_images=positive_images,
        negative_images=negative_images,
        total_boxes=total_boxes,
        class_counts=class_counts,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate and split YOLO block dataset.")
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC,
                        help="Source dir with images & .txt labels (or images/ + labels/)")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR,
                        help="Output YOLO dataset directory (default: yolo_training/dataset)")
    parser.add_argument("--val-ratio", type=float, default=0.15,
                        help="Validation split ratio in (0, 1), default 0.15")
    parser.add_argument("--seed", type=int, default=42, help="Random shuffle seed")
    parser.add_argument("--clear", action="store_true",
                        help="Clear existing train/val files before copying")
    parser.add_argument("--require-labels", action="store_true",
                        help="Error if any image is missing a .txt label file")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = split_dataset(
            src_dir=args.src,
            dataset_dir=args.dataset_dir,
            val_ratio=args.val_ratio,
            seed=args.seed,
            clear=args.clear,
            require_labels=args.require_labels,
        )
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    color_labels = {0: "1(red)", 1: "2(yellow)", 2: "3(blue)", 3: "4(green)", 4: "5(black)", 5: "6(sky-blue)"}
    print(f"Dataset split complete -> {args.dataset_dir}")
    print(f"  Total images : {summary.total_images} (train={summary.train_count}, val={summary.val_count})")
    print(f"  Pos / Neg    : {summary.positive_images} labeled / {summary.negative_images} background")
    print(f"  Total boxes  : {summary.total_boxes}")
    for cid, cnt in summary.class_counts.items():
        print(f"    class {cid} [{color_labels[cid]:11s}]: {cnt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
