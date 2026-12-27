#!/usr/bin/env python3
"""Export YOLOv8 (detection or pose) to dynamic-batch ONNX, simplify with
onnxsim, validate shapes & numerics via onnxruntime, and generate an INT8
calibration image list.

Examples:
  python3 scripts/export_yolov8_onnx.py --model yolov8s.pt --imgsz 640
  python3 scripts/export_yolov8_onnx.py --model yolov8n-pose.pt --imgsz 640 \
      --calib-dir ./data/coco_val --calib-list ./calib_images.txt
  python3 scripts/export_yolov8_onnx.py --model yolov8s.pt \
      --generate-synth-calib 64 --calib-dir ./data/synth_calib \
      --calib-list ./calib_images.txt
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import List

import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".webp"}


def export_onnx(model_path: str, imgsz: int, opset: int, dynamic: bool,
                output_path: Path | None) -> Path:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency 'ultralytics'. Install with: "
            "pip install ultralytics onnx onnxsim onnxruntime"
        ) from exc

    print(f"[1/4] Loading model '{model_path}' and exporting to ONNX "
          f"(imgsz={imgsz}, opset={opset}, dynamic={dynamic})...")
    model = YOLO(model_path)
    exported = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        dynamic=dynamic,
        simplify=False,
    )
    exported_path = Path(str(exported)).resolve()
    if not exported_path.is_file():
        raise FileNotFoundError(f"Expected exported ONNX file not found: {exported_path}")

    if output_path is not None:
        target = output_path.resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        if exported_path != target:
            shutil.move(str(exported_path), str(target))
            exported_path = target

    print(f"      Exported raw ONNX: {exported_path} "
          f"({exported_path.stat().st_size / (1024 * 1024):.2f} MiB)")
    return exported_path


def simplify_onnx(onnx_path: Path) -> None:
    try:
        import onnx
        import onnxsim
    except ImportError:
        print("[2/4] Skipping onnxsim (install 'onnx' and 'onnxsim' to enable simplification).")
        return

    print(f"[2/4] Simplifying ONNX graph with onnxsim: {onnx_path.name}...")
    model = onnx.load(str(onnx_path))
    model_simp, check_ok = onnxsim.simplify(model)
    if not check_ok:
        raise RuntimeError("onnxsim numerical equivalence check failed!")
    onnx.save(model_simp, str(onnx_path))
    onnx.checker.check_model(str(onnx_path))
    print(f"      Simplified & verified ONNX size: "
          f"{onnx_path.stat().st_size / (1024 * 1024):.2f} MiB")


def verify_with_onnxruntime(onnx_path: Path, imgsz: int, dynamic: bool) -> None:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency 'onnxruntime'. Install with: pip install onnxruntime"
        ) from exc

    print(f"[3/4] Verifying ONNX model with ONNX Runtime ({ort.__version__})...")
    providers = ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)

    inputs = sess.get_inputs()
    outputs = sess.get_outputs()
    if len(inputs) != 1:
        raise RuntimeError(f"Expected 1 input tensor, got {len(inputs)}")

    inp = inputs[0]
    print(f"      Input : name={inp.name}, shape={inp.shape}, type={inp.type}")
    for out in outputs:
        print(f"      Output: name={out.name}, shape={out.shape}, type={out.type}")

    test_batches = [1, 2] if dynamic else [1]
    rng = np.random.default_rng(42)
    for batch in test_batches:
        dummy = rng.random((batch, 3, imgsz, imgsz), dtype=np.float32)
        out_tensors = sess.run(None, {inp.name: dummy})
        y0 = out_tensors[0]
        if not np.all(np.isfinite(y0)):
            raise RuntimeError(f"Non-finite values detected in output for batch={batch}")
        print(f"      Batch={batch} forward OK -> output[0] shape={y0.shape}, "
              f"dtype={y0.dtype}, min={y0.min():.4f}, max={y0.max():.4f}")
        if y0.ndim != 3 or y0.shape[0] != batch:
            raise RuntimeError(
                f"Unexpected YOLOv8 output shape {y0.shape}; expected [{batch}, C, N]"
            )
        channels = y0.shape[1]
        if channels == 84:
            task_hint = "YOLOv8-det (80 COCO classes, channels_first=true)"
        elif channels == 56:
            task_hint = "YOLOv8-pose (1 class + 17 keypoints, channels_first=true)"
        else:
            task_hint = f"Custom YOLOv8 head (C={channels}, N={y0.shape[2]})"
        print(f"      Detected head layout: {task_hint}")


def write_ppm(path: Path, rgb: np.ndarray) -> None:
    h, w, c = rgb.shape
    assert c == 3 and rgb.dtype == np.uint8
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    with open(path, "wb") as f:
        f.write(header)
        f.write(rgb.tobytes())


def generate_synthetic_calib_images(calib_dir: Path, count: int, imgsz: int) -> List[Path]:
    calib_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12345)
    paths: List[Path] = []

    use_cv2 = False
    try:
        import cv2  # type: ignore
        use_cv2 = True
    except ImportError:
        use_cv2 = False

    for i in range(count):
        # Smooth structured gradient + geometric patches for realistic activation ranges
        y = np.linspace(0, 255, imgsz, dtype=np.float32)[:, None]
        x = np.linspace(0, 255, imgsz, dtype=np.float32)[None, :]
        img = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        img[:, :, 0] = np.clip((x + i * 7) % 256, 0, 255).astype(np.uint8)
        img[:, :, 1] = np.clip((y + i * 11) % 256, 0, 255).astype(np.uint8)
        img[:, :, 2] = np.clip(((x + y) * 0.5 + i * 5) % 256, 0, 255).astype(np.uint8)

        # Inject random high-contrast boxes
        for _ in range(4):
            x1 = int(rng.integers(0, imgsz // 2))
            y1 = int(rng.integers(0, imgsz // 2))
            x2 = int(rng.integers(x1 + 16, imgsz))
            y2 = int(rng.integers(y1 + 16, imgsz))
            color = rng.integers(0, 256, size=3, dtype=np.uint8)
            img[y1:y2, x1:x2] = color

        if use_cv2:
            out_file = calib_dir / f"calib_{i:04d}.jpg"
            cv2.imwrite(str(out_file), img)
        else:
            out_file = calib_dir / f"calib_{i:04d}.ppm"
            write_ppm(out_file, img)
        paths.append(out_file.resolve())

    return paths


def collect_calib_images(calib_dir: Path) -> List[Path]:
    if not calib_dir.is_dir():
        raise FileNotFoundError(f"Calibration directory does not exist: {calib_dir}")
    imgs = sorted(
        p.resolve()
        for p in calib_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    return imgs


def write_calib_list(image_paths: List[Path], list_path: Path) -> None:
    list_path.parent.mkdir(parents=True, exist_ok=True)
    with open(list_path, "w", encoding="utf-8") as f:
        for p in image_paths:
            f.write(f"{p}\n")
    print(f"[4/4] Wrote calibration image list ({len(image_paths)} images) -> {list_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export YOLOv8/YOLOv8-pose to dynamic-batch ONNX, simplify, verify, and build INT8 calib list."
    )
    parser.add_argument("--model", default="yolov8s.pt",
                        help="Ultralytics model name or .pt path (e.g. yolov8s.pt, yolov8n-pose.pt)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Square network input resolution (default: 640)")
    parser.add_argument("--opset", type=int, default=17,
                        help="ONNX opset version (default: 17)")
    parser.add_argument("--no-dynamic", action="store_true",
                        help="Disable dynamic batch export (default exports dynamic batch)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Optional output path for the exported .onnx file")
    parser.add_argument("--skip-sim", action="store_true",
                        help="Skip onnxsim simplification")
    parser.add_argument("--calib-dir", type=Path, default=None,
                        help="Directory containing calibration images (or target dir for synthetic images)")
    parser.add_argument("--generate-synth-calib", type=int, default=0,
                        help="If > 0, generate N synthetic calibration images into --calib-dir")
    parser.add_argument("--calib-list", type=Path, default=Path("calib_images.txt"),
                        help="Output calibration image list file (default: calib_images.txt)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dynamic = not args.no_dynamic

    onnx_path = export_onnx(args.model, args.imgsz, args.opset, dynamic, args.output)
    if not args.skip_sim:
        simplify_onnx(onnx_path)
    else:
        print("[2/4] Skipping onnxsim (--skip-sim specified).")

    verify_with_onnxruntime(onnx_path, args.imgsz, dynamic)

    if args.generate_synth_calib > 0:
        target_dir = args.calib_dir if args.calib_dir is not None else Path("calib_data")
        imgs = generate_synthetic_calib_images(target_dir, args.generate_synth_calib, args.imgsz)
        write_calib_list(imgs, args.calib_list.resolve())
    elif args.calib_dir is not None:
        imgs = collect_calib_images(args.calib_dir)
        if not imgs:
            print(f"[WARN] No images with extensions {sorted(IMAGE_EXTS)} found in {args.calib_dir}",
                  file=sys.stderr)
        write_calib_list(imgs, args.calib_list.resolve())
    else:
        print("[4/4] Calibration list skipped (pass --calib-dir or --generate-synth-calib N to generate).")

    print(f"Done. Ready for TensorRT / ORT deployment: {onnx_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
