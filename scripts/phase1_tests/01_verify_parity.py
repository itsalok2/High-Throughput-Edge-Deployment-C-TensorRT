#!/usr/bin/env python3

"""
Important detail handled in this script: By default, Ultralytics YOLO("yolov8n.pt").predict(img, imgsz=640) 
uses auto=True rectangular padding (384×640 instead of square 640×640) on .pt models, 
whereas ONNX/TensorRT uses square 640×640 gray-114 letterboxing. 
To make the parity check 100% apples-to-apples, run_pytorch_square_640() 
letterboxes the image to 640×640 (pad=114) first so PyTorch FP32 and 
your C++ CUDA kernel evaluate the exact same 640×640 geometry.
"""

"""
Test 1: Numerical & Visual Parity Checker (PyTorch FP32 vs. C++ TensorRT)
Compares class IDs, bounding-box IoU, and confidence scores across images,
and saves Green (PyTorch) vs. Cyan (C++ TRT) visual overlay PNGs.
"""

import argparse
import json 
import subprocess
import tempfile
from pathlib import Path 

import cv2 
import numpy as np 
from ultralytics import YOLO

def compute_iou(a: dict, b: dict) -> float:
    ix1 = max(a["x1"], b["x1"])
    iy1 = max(a["y1"], b["y1"])
    ix2 = min(a["x2"], b["x2"])
    iy2 = min(a["y2"], b["y2"])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"])
    area_b = max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0

def run_pytorch_square_640(model: YOLO, image_bgr: np.ndarray, conf: float, iou: float) -> list[dict]:
    """Runs PyTorch FP32 on an exact 640x640 gray-114 letterboxed canvas (matching ONNX/TRT)."""
    h,w = image_bgr.shape[:2]
    scale = min(640.0 / w, 640.0 / h)
    new_h, new_w = int(round(h * scale)), int(round(w * scale)) 
    ox = (640.0 - scale * w) * 0.5
    oy = (640.0 - scale * h) * 0.5
    pad_l, pad_t = int(round(ox)), int(round(oy))

    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[pad_t : pad_t + new_h, pad_l : pad_l + new_w] = resized

    res = model.predict(canvas, imgsz=640, conf=conf, iou=iou, max_det=300, verbose=False)[0]
    dets = []
    for box in res.boxes:
        bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy().tolist()
        dets.append({
            "x1": (bx1 - ox) / scale,
            "y1": (by1 - oy) / scale,
            "x2": (bx2 - ox) / scale,
            "y2": (by2 - oy) / scale,
            "score": float(box.conf[0].cpu().item()),
            "class_id": int(box.cls[0].cpu().item()),
        })
    
    return dets 

def run_cpp_trt(runner: Path, engine: Path, img_bgr: np.ndarray, temp_dir: Path) -> list[dict]:
    h,w = img_bgr.shape[:2]
    raw_path = temp_dir / "frame.bgr"
    json_path = temp_dir / "trt.json"
    np.ascontiguousarray(img_bgr).tofile(raw_path)

    cmd = [
        str(runner),
        "--engine", str(engine),
        "--image-bgr", str(raw_path),
        "--width", str(w),
        "--height", str(h),
        "--dump-json", str(json_path),
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True) 
    if proc.returncode != 0:
        raise RuntimeError(f"c++ runner failed:\n{proc.stdout}\n{proc.stderr}")
    print("  ", proc.stdout.strip())
    return json.loads(json_path.read_text()) 

def match_detections(pt_dets: list[dict], trt_dets: list[dict], match_iou_min: float = 0.50):
    """Greedy best-IoU matching within identical class_id."""
    used_trt = set()
    matches = []
    unmatches_pt = []

    for pt in sorted(pt_dets, key = lambda d: d["score"], reverse=True):
        best_idx, best_iou = -1,0.0
        for j, trt in enumerate(trt_dets):
            if j in used_trt or trt["class_id"] != pt["class_id"]:
                continue
            ov = compute_iou(pt,trt)
            if ov > best_iou:
                best_iou, best_idx = ov,j 
        
        if best_idx >= 0 and best_iou >= match_iou_min:
            used_trt.add(best_idx)
            matches.append((pt,trt_dets[best_idx],best_iou))
        else:
            unmatches_pt.append(pt) 
    
    unmatches_trt = [t for j,t in enumerate(trt_dets) if j not in used_trt]
    return matches, unmatches_pt,unmatches_trt

def save_overlay(img_bgr: np.ndarray, pt_dets: list[dict], trt_dets: list[dict], names: dict, banner: str, out_path: Path):
    vis = img_bgr.copy()
    # Green = PyTorch FP32 (thicker), Red-Orange/Cyan = C++ TRT (inner dashed/thin)
    for d in pt_dets:
        p1, p2 = (int(round(d["x1"])), int(round(d["y1"]))), (int(round(d["x2"])), int(round(d["y2"])))
        cv2.rectangle(vis, p1, p2, (0, 220, 0), 2)
        cv2.putText(vis, f"PT {names[d['class_id']]} {d['score']:.2f}", (p1[0], max(18, p1[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1, cv2.LINE_AA)

    for d in trt_dets:
        p1, p2 = (int(round(d["x1"])), int(round(d["y1"]))), (int(round(d["x2"])), int(round(d["y2"])))
        cv2.rectangle(vis, p1, p2, (255, 255, 0), 1)
        cv2.putText(vis, f"TRT {d['score']:.2f}", (p1[0], min(vis.shape[0] - 8, p2[1] + 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)

    cv2.rectangle(vis, (0, 0), (vis.shape[1], 36), (15, 23, 42), -1)
    cv2.putText(vis, banner, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True, help="Image files or directory")
    ap.add_argument("--pt-model", default="yolov8n.pt")
    ap.add_argument("--runner", default="./build/tensorrt_engine_runner")
    ap.add_argument("--engine", default="artifacts/yolov8n_efficient_nms.engine")
    ap.add_argument("--out-dir", default="artifacts/test_outputs")
    ap.add_argument("--min-iou", type=float, default=0.95)
    ap.add_argument("--max-score-delta", type=float, default=0.02)
    ap.add_argument("--core-score-min", type=float, default=0.30,
                    help="Enforce strict recall away from the 0.25 NMS cutoff boundary")
    ap.add_argument("--stress-only", action="store_true",
                    help="Report stats without failing thresholds (use for scripts/frame_17.png)")
    args = ap.parse_args()

    img_paths = []
    for p in args.images:
        path = Path(p)
        if path.is_dir():
            img_paths.extend(sorted([f for f in path.iterdir() if f.suffix.lower() in {".jpg",".jpeg",".png"}]))
        else:
            img_paths.append(path)
    
    model = YOLO(args.pt_model)
    names = model.names
    runner,engine,out_dir = Path(args.runner), Path(args.engine), Path(args.out_dir) 

    all_passed = True
    with tempfile.TemporaryDirectory() as tmp:
        temp_dir = Path(tmp)
        for img_path in img_paths:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[!] Could not read {img_path}")
                all_passed = False 
                continue

            h, w = img.shape[:2]
            aspect = "PORTRAIT (ox>0)" if h > w else "LANDSCAPE (oy>0)"
            print(f"\n=== {img_path.name} ({w}x{h}, {aspect}) ===")

            pt_dets = run_pytorch_square_640(model,img, conf=0.25, iou=0.45)
            trt_dets = run_cpp_trt(runner, engine, img, temp_dir)
            matches, un_pt, un_trt = match_detections(pt_dets, trt_dets)

            # Filter core detections well above the 0.25 cutoff boundary
            core_matches = [(p,t,ov) for (p,t,ov) in matches if p["score"] >= args.core_score_min]
            missed_core_pt = [p for p in un_pt if p["score"] >= args.core_score_min]
            extra_core_trt = [t for t in un_trt if t["score"] >= args.core_score_min]

            print(f"  {'Class':<12} | {'PT Score':>8} | {'TRT Score':>9} | {'|dScore|':>8} | {'IoU':>7}")
            print("  " + "-" * 56)
            for p,t,ov in matches:
                ds = abs(p["score"] - t["score"])
                tag = "" if p["score"] >= args.core_score_min else " (boundary)"
                print(f"  {names[p['class_id']]:<12} | {p['score']:>8.4f} | {t['score']:>9.4f} | {ds:>8.4f} | {ov:>7.4f}{tag}")

            mean_iou = float(np.mean([ov for _,_, ov in core_matches])) if core_matches else 1.0
            min_iou = float(np.min([ov for _,_, ov in core_matches])) if core_matches else 1.0
            max_ds = float(np.max([abs(p["score"] - t["score"]) for p,t,_ in core_matches])) if core_matches else 0.0
            
            passed = (
                len(missed_core_pt) ==0 
                and len(extra_core_trt) == 0
                and mean_iou >= args.min_iou
                and max_ds <= args.max_score_delta
            )

            status = "STRESS" if args.stress_only else ("PASS" if passed else "FAIL")
            if not passed and not args.stress_only:
                all_passed = False 
            
            banner = (
                f"{status} | {img_path.name} ({w}x{h}) | Matched: {len(matches)} "
                f"(missed_core={len(missed_core_pt)}, extra_core={len(extra_core_trt)}) | "
                f"Mean IoU={mean_iou:.4f} (min={min_iou:.4f}) | Max |dScore|={max_ds:.4f}"
            )
            print(f"  --> {banner}")
            save_overlay(img, pt_dets, trt_dets, names, banner, out_dir / f"parity_{img_path.stem}.png")

    raise SystemExit(0 if all_passed else 1)

if __name__ == "__main__":
    main() 