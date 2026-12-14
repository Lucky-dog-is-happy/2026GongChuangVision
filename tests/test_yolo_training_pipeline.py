#!/usr/bin/env python3
"""Tests for yolo_training dataset validation, splitting, config consistency, and ONNX verification."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from upper_machine.config import YOLO_MODEL_PATH
from yolo_training.split_dataset import split_dataset, validate_label_file
from yolo_training.train_and_export import resolve_dataset_yaml, verify_onnx_opencv


class TestYoloTrainingPipeline(unittest.TestCase):
    def test_classes_txt_and_dataset_yaml(self):
        classes_path = ROOT_DIR / "yolo_training" / "classes.txt"
        yaml_path = ROOT_DIR / "yolo_training" / "dataset.yaml"
        lines = [ln.strip() for ln in classes_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(lines, ["1", "2", "3", "4", "5", "6"])

        yaml_text = yaml_path.read_text(encoding="utf-8")
        for idx in range(6):
            self.assertIn(f'{idx}: "{idx + 1}"', yaml_text)

    def test_validate_label_file_rejects_invalid_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            valid = tmp_path / "ok.txt"
            valid.write_text("0 0.5 0.5 0.2 0.2\n5 0.25 0.75 0.1 0.1\n", encoding="utf-8")
            boxes, counts = validate_label_file(valid)
            self.assertEqual(boxes, 2)
            self.assertEqual(counts[0], 1)
            self.assertEqual(counts[5], 1)

            bad_cls = tmp_path / "bad_cls.txt"
            bad_cls.write_text("6 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_label_file(bad_cls)

            bad_box = tmp_path / "bad_box.txt"
            bad_box.write_text("1 0.5 0.5 1.5 0.2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_label_file(bad_box)

    def test_split_dataset_positive_and_negative_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "raw"
            ds = root / "dataset"
            src.mkdir()

            img = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
            for i in range(8):
                img.save(src / f"img_{i}.jpg")
                if i < 6:
                    (src / f"img_{i}.txt").write_text(f"{i % 6} 0.5 0.5 0.3 0.3\n", encoding="utf-8")
                # i == 6, 7 intentionally have no .txt (background negative samples)

            summary = split_dataset(src_dir=src, dataset_dir=ds, val_ratio=0.25, seed=7, clear=True)
            self.assertEqual(summary.total_images, 8)
            self.assertEqual(summary.train_count, 6)
            self.assertEqual(summary.val_count, 2)
            self.assertEqual(summary.positive_images, 6)
            self.assertEqual(summary.negative_images, 2)
            self.assertEqual(summary.total_boxes, 6)

            train_imgs = list((ds / "images" / "train").glob("*.jpg"))
            val_imgs = list((ds / "images" / "val").glob("*.jpg"))
            self.assertEqual(len(train_imgs), 6)
            self.assertEqual(len(val_imgs), 2)
            for p in train_imgs + val_imgs:
                split = p.parent.name
                self.assertTrue((ds / "labels" / split / f"{p.stem}.txt").exists())

    def test_verify_onnx_opencv_on_shipped_model(self):
        shape, latency_ms = verify_onnx_opencv(YOLO_MODEL_PATH, imgsz=320)
        self.assertEqual(shape, (1, 10, 2100))
        self.assertGreater(latency_ms, 0.0)

    def test_resolve_dataset_yaml_turns_relative_path_absolute(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / "dataset"
            ds.mkdir()
            yaml_file = root / "dataset.yaml"
            yaml_file.write_text("path: ./dataset\ntrain: images/train\nval: images/val\n", encoding="utf-8")
            runs_dir = root / "runs"

            resolved = resolve_dataset_yaml(yaml_file, runs_dir)
            self.assertEqual(resolved, runs_dir / "_resolved_dataset.yaml")
            content = resolved.read_text(encoding="utf-8")
            self.assertIn(f'path: "{ds.resolve()}"', content)


if __name__ == "__main__":
    unittest.main()
