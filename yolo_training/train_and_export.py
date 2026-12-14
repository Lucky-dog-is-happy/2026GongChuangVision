#!/usr/bin/env python3
"""Train a 6-class block YOLO model, export ONNX, verify with OpenCV 5.0 DNN, and optionally deploy."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_YAML = TRAIN_DIR / "dataset.yaml"
DEFAULT_RUNS_DIR = TRAIN_DIR / "runs"
DEPLOY_MODEL_PATH = ROOT_DIR / "upper_machine" / "models" / "best.onnx"


def verify_onnx_opencv(onnx_path: Path, imgsz: int) -> tuple[tuple[int, ...], float]:
    """Load ONNX via OpenCV DNN and verify output shape (1, 10, N) and latency."""
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")

    cv_major = int(cv2.__version__.split(".")[0])
    if cv_major < 5:
        venv_python = ROOT_DIR / ".venv" / "bin" / "python"
        if venv_python.exists() and Path(sys.executable).resolve() != venv_python.resolve():
            code = (
                "import sys, time, cv2, numpy as np; "
                "net=cv2.dnn.readNetFromONNX(sys.argv[1]); "
                "s=int(sys.argv[2]); "
                "net.setInput(np.zeros((1,3,s,s),dtype=np.float32)); "
                "t0=time.perf_counter(); out=net.forward(); "
                "dt=(time.perf_counter()-t0)*1000.0; "
                "assert out.ndim==3 and out.shape[0]==1 and out.shape[1]==10, f'Bad shape {out.shape}'; "
                "print(','.join(map(str,out.shape)), f'{dt:.2f}')"
            )
            res = subprocess.run(
                [str(venv_python), "-c", code, str(onnx_path), str(imgsz)],
                capture_output=True, text=True, check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(f"OpenCV 5.0 verification in .venv failed: {res.stderr.strip()}")
            shape_str, dt_str = res.stdout.strip().splitlines()[-1].split()
            return tuple(int(x) for x in shape_str.split(",")), float(dt_str)
        raise RuntimeError(f"OpenCV >= 5.0 is required to verify ONNX, got {cv2.__version__}")

    net = cv2.dnn.readNetFromONNX(str(onnx_path))
    dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    net.setInput(dummy)
    t0 = time.perf_counter()
    out = net.forward()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    if out.ndim != 3 or out.shape[0] != 1 or out.shape[1] != 10:
        raise RuntimeError(
            f"Incompatible ONNX output shape {out.shape}; expected (1, 10, N) for 4 box coords + 6 color classes. "
            "If exporting YOLO26, make sure end2end NMS head is disabled (end2end=False)."
        )
    return tuple(out.shape), latency_ms


def resolve_dataset_yaml(data_yaml: Path, runs_dir: Path) -> Path:
    """Resolve relative `path:` entries in dataset.yaml against data_yaml.parent.

    Ultralytics resolves relative `path:` values against its global `datasets_dir`
    setting (e.g. ~/Projects/datasets) rather than the YAML file's directory.
    """
    text = data_yaml.read_text(encoding="utf-8")
    lines = text.splitlines()
    changed = False
    new_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("path:") and not stripped.startswith("#"):
            raw_val = stripped.split(":", 1)[1].split("#", 1)[0].strip().strip("\"'")
            p = Path(raw_val)
            if not p.is_absolute():
                candidate = (data_yaml.parent / p).resolve()
                if candidate.exists():
                    new_lines.append(f'path: "{candidate}"')
                    changed = True
                    continue
        new_lines.append(line)

    if not changed:
        return data_yaml

    runs_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = runs_dir / "_resolved_dataset.yaml"
    resolved_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return resolved_path


def deploy_onnx(onnx_path: Path, target_path: Path = DEPLOY_MODEL_PATH) -> Path | None:
    """Back up existing model (to .bak) and copy newly exported ONNX into upper_machine/models/."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path: Path | None = None
    if target_path.exists():
        backup_path = target_path.with_suffix(".onnx.bak")
        shutil.copy2(target_path, backup_path)
    shutil.copy2(onnx_path, target_path)
    return backup_path


def _export_onnx(weights_path: Path, imgsz: int, opset: int) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    export_kwargs = dict(format="onnx", imgsz=imgsz, simplify=True, opset=opset)
    # Ultralytics YOLO26 defaults to end2end=True (outputs (1, 300, 6)); request raw head (1, 10, N) if supported.
    if getattr(model.model, "end2end", False):
        export_kwargs["end2end"] = False
    exported = Path(model.export(**export_kwargs))
    return exported


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train 6-class block detector, export ONNX, verify OpenCV 5.0 DNN compatibility, and deploy."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML,
                        help="Path to dataset.yaml (default: yolo_training/dataset.yaml)")
    parser.add_argument("--model", type=str, default="yolo11n.pt",
                        help="Pretrained weights or previous best.pt for fine-tuning (default: yolo11n.pt)")
    parser.add_argument("--imgsz", type=int, default=320, help="Training & export square size (default: 320)")
    parser.add_argument("--epochs", type=int, default=120, help="Training epochs (default: 120)")
    parser.add_argument("--batch", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--device", type=str, default="",
                        help="Training device (''=auto GPU/CPU, '0'=CUDA GPU 0, 'cpu'=CPU)")
    parser.add_argument("--hsv-h", type=float, default=0.0,
                        help="Hue augmentation fraction (keep 0.0 to avoid blue/sky-blue label drift!)")
    parser.add_argument("--hsv-s", type=float, default=0.4, help="Saturation augmentation (default: 0.4)")
    parser.add_argument("--hsv-v", type=float, default=0.4, help="Brightness augmentation (default: 0.4)")
    parser.add_argument("--mosaic", type=float, default=0.5, help="Mosaic probability (default: 0.5)")
    parser.add_argument("--close-mosaic", type=int, default=15,
                        help="Disable mosaic in final N epochs (default: 15)")
    parser.add_argument("--lr0", type=float, default=None,
                        help="Optional initial learning rate (e.g. 0.002 for fine-tuning)")
    parser.add_argument("--project", type=Path, default=DEFAULT_RUNS_DIR,
                        help="Runs output directory (default: yolo_training/runs)")
    parser.add_argument("--name", type=str, default="block_train", help="Run experiment name")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    parser.add_argument("--export-only", action="store_true",
                        help="Skip training and directly export --model (.pt) to ONNX")
    parser.add_argument("--deploy", action="store_true",
                        help="Backup old best.onnx and copy verified ONNX into upper_machine/models/best.onnx")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        from ultralytics import YOLO
    except ImportError:
        print(
            "[ERROR] 'ultralytics' is not installed in this Python environment.\n"
            "  Create an isolated training venv and install training dependencies:\n"
            "    uv venv .venv-train && uv pip install -p .venv-train/bin/python -r yolo_training/requirements-train.txt\n"
            "  Then run:\n"
            "    .venv-train/bin/python yolo_training/train_and_export.py --deploy",
            file=sys.stderr,
        )
        return 1

    if args.export_only:
        best_pt = Path(args.model)
        if not best_pt.exists():
            print(f"[ERROR] Model checkpoint not found for --export-only: {best_pt}", file=sys.stderr)
            return 1
    else:
        if not args.data.exists():
            print(f"[ERROR] dataset.yaml not found: {args.data}", file=sys.stderr)
            return 1

        resolved_data = resolve_dataset_yaml(args.data.resolve(), args.project)
        train_kwargs = dict(
            data=str(resolved_data),
            imgsz=args.imgsz,
            epochs=args.epochs,
            batch=args.batch,
            hsv_h=args.hsv_h,
            hsv_s=args.hsv_s,
            hsv_v=args.hsv_v,
            mosaic=args.mosaic,
            close_mosaic=args.close_mosaic,
            project=str(args.project),
            name=args.name,
        )
        if args.device:
            train_kwargs["device"] = args.device
        if args.lr0 is not None:
            train_kwargs["lr0"] = args.lr0

        model = YOLO(args.model)
        results = model.train(**train_kwargs)
        best_pt = Path(results.save_dir) / "weights" / "best.pt"
        if not best_pt.exists():
            print(f"[ERROR] Training finished but best.pt not found at {best_pt}", file=sys.stderr)
            return 1

    print(f"\n[Export] Exporting {best_pt} -> ONNX (imgsz={args.imgsz}, opset={args.opset})...")
    onnx_path = _export_onnx(best_pt, imgsz=args.imgsz, opset=args.opset)

    print(f"[Verify] Testing {onnx_path} with OpenCV {cv2.__version__} DNN...")
    out_shape, latency_ms = verify_onnx_opencv(onnx_path, imgsz=args.imgsz)
    print(f"  OK! Output shape={out_shape}, forward latency={latency_ms:.1f} ms")

    if args.deploy:
        backup = deploy_onnx(onnx_path, DEPLOY_MODEL_PATH)
        if backup:
            print(f"[Deploy] Backed up previous model -> {backup}")
        print(f"[Deploy] Updated production model -> {DEPLOY_MODEL_PATH}")
    else:
        print(
            f"\n[Next] Run with --deploy or copy manually:\n"
            f"  cp {onnx_path} {DEPLOY_MODEL_PATH}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
