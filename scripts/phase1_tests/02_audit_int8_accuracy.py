#!/usr/bin/env python3
"""
Test 2 Audit:

This runs both artifacts/yolov8n_efficient_nms.engine (FP16 reference) and 
artifacts/yolov8n_int8.engine (real-calibrated INT8) across every unseen image in 
data/test_suite/val_images/, measures all 4 §4.4 audit gates, and 
saves visual overlays (Green = FP16, Magenta = INT8) for the 3 lowest-IoU frames 
so you can inspect the hardest quantization edge cases.
"""

import argparse 
import json 
import subprocess
import tempfile 
from pathlib import Path 

import cv2 
import numpy as np 

def compute_iou(a, b):
    ix1, iy1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
    ix2, iy2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"])
    area_b = max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0

def run_engine(runner, engine, raw_path,w, h, json_path):
    cmd = [
        str(runner), "--engine", str(engine),
        "--image-bgr", str(raw_path), "--width", str(w), "--height", str(h),
        "--dump-json", str(json_path)
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Runner failed for {engine}:\n{proc.stdout}\n{proc.stderr}")
    return json.loads(json_path.read_text())

def match_boxes(ref_dets, test_dets, min_iou = 0.50):
    used = set()
    matches, missed = [], []
    for r in sorted(ref_dets, key = lambda d: d["score"], reverse=True):
        best_j, best_ov = -1, 0.0
        for j, t in enumerate(test_dets):
            if j in used or t["class_id"] != r["class_id"]:
                continue
            ov = compute_iou(r,t)
            if ov > best_ov:
                best_ov, best_j = ov, j 

        if best_j >= 0 and best_ov >= min_iou:
            used.add(best_j)
            matches.append((r, test_dets[best_j], best_ov))
        else:
            missed.append(r)

    extras = [t for j,t in enumerate(test_dets) if j not in used]
    return matches, missed, extras

def save_diff_overlay(img: np.ndarray, fp16_dets: list[dict], int8_dets: list[dict], title: str, out_path: Path):
    vis = img.copy()
    for d in fp16_dets:
        cv2.rectangle(vis, (int(d["x1"]), int(d["y1"])), (int(d["x2"]), int(d["y2"])), (0, 220, 0), 2)
    for d in int8_dets:
        cv2.rectangle(vis, (int(d["x1"]), int(d["y1"])), (int(d["x2"]), int(d["y2"])), (255, 0, 255), 1)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 36), (15, 23, 42), -1)
    cv2.putText(vis, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis) 


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-dir", default="data/test_suite/val_images")
    ap.add_argument("--runner", default="./build/tensorrt_engine_runner")
    ap.add_argument("--fp16-engine", default="artifacts/yolov8n_efficient_nms.engine")
    ap.add_argument("--int8-engine", default="artifacts/yolov8n_int8.engine")
    ap.add_argument("--out-dir", default="artifacts/test_outputs")
    ap.add_argument("--core-score-min", type=float, default=0.30)
    args = ap.parse_args()

    val_imgs = sorted([p for p in Path(args.val_dir).iterdir() if p.suffix.lower() in {".jpg", ".jpeg",".png"}])
    if not val_imgs:
        raise SystemExit(f"[!] No validation images found in {args.val_dir}")

    runner = Path(args.runner)
    fp16_eng, int8_eng = Path(args.fp16_engine), Path(args.int8_engine)
    out_dir = Path(args.out_dir)

    total_core_fp16 = 0
    matched_core = 0
    extra_core_int8 = 0
    all_ious, all_dscores = [], []
    per_frame_records = []

    print(f"[*] Auditing INT8 vs FP16 on {len(val_imgs)} held-out validation frames...")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        raw_path = tmp_dir / "frame.bgr"
        fp16_json = tmp_dir / "fp16.json"
        int8_json = tmp_dir / "int8.json"

        for idx, img_path in enumerate(val_imgs, 1):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            np.ascontiguousarray(img).tofile(raw_path)

            fp16_dets = run_engine(runner, fp16_eng, raw_path, w, h, fp16_json)
            int8_dets = run_engine(runner, int8_eng, raw_path, w, h, int8_json)

            matches, missed, extras = match_boxes(fp16_dets, int8_dets)

            core_m = [(r, t, ov) for (r, t, ov) in matches if r["score"] >= args.core_score_min]
            core_missed = [r for r in missed if r["score"] >= args.core_score_min]
            core_extra = [t for t in extras if t["score"] >= args.core_score_min]

            total_core_fp16 += len(core_m) + len(core_missed)
            matched_core += len(core_m)
            extra_core_int8 += len(core_extra)

            frame_ious = [ov for _, _, ov in core_m]
            all_ious.extend(frame_ious)
            all_dscores.extend([abs(r["score"] - t["score"]) for r, t, _ in core_m])

            if frame_ious:
                # Student matched at least 1 box -> average their IoU scores
                mean_f_iou = float(np.mean(frame_ious))
            elif core_missed:
                # 0 matches, AND there were real boxes on the page -> total failure
                mean_f_iou = 0.0
            else:
                # 0 matches, AND there were 0 boxes on the page -> blank frame, nothing failed
                mean_f_iou = 1.0

            per_frame_records.append((mean_f_iou, len(core_missed), img_path, fp16_dets, int8_dets))
            if idx % 15 == 0 or idx == len(val_imgs):
                print(f"    [{idx:3d}/{len(val_imgs)}] running matched={matched_core}/{total_core_fp16}")

    # If FP16 found zero reference boxes across the entire validation set
    # (total_core_fp16 == 0), we cannot measure how many boxes INT8 kept and
    # dividing by zero would crash. We return 0.0 instead of 100.0 so an empty
    # or broken test set never looks like a 100% passing recall score.
    recall = (100.0 * matched_core / total_core_fp16) if total_core_fp16 else 0.0
    fp_rate = (100.0 * extra_core_int8 / total_core_fp16) if total_core_fp16 else 0.0

    has_matches = len(all_ious) > 0
    mean_iou = float(np.mean(all_ious)) if has_matches else 0.0
    mean_ds = float(np.mean(all_dscores)) if has_matches else float("nan")

    iou_str = f"{mean_iou:6.4f}" if has_matches else "   N/A"
    ds_str = f"{mean_ds:6.4f}" if has_matches else "   N/A"

    print("\n================ TEST 2: INT8 vs FP16 HELD-OUT AUDIT ================")
    print(f"  Held-out frames evaluated : {len(val_imgs)}")
    print(f"  Core FP16 boxes (>=0.30)  : {total_core_fp16}")
    print(f"  INT8 Recall Retention     : {recall:6.2f}%   (Target >= 97.00%)")
    print(f"  INT8 Extra False Pos Rate : {fp_rate:6.2f}%   (Target <=  2.00%)")
    print(f"  Mean Matched Box IoU      : {iou_str}   (Target >= 0.9200)")
    print(f"  Mean |dScore|             : {ds_str}   (Target <= 0.0500)")
    print("=====================================================================")

    # Save visual overlays for the 3 worst frames (Green = FP16, Magenta = INT8)
    per_frame_records.sort(key=lambda x: (x[0], -x[1]))
    for rank, (f_iou, n_miss, p, f16, i8) in enumerate(per_frame_records[:3], 1):
        img = cv2.imread(str(p))
        title = f"Worst #{rank}: {p.name} | Mean IoU={f_iou:.3f} | Missed={n_miss} | Green=FP16 Magenta=INT8"
        save_diff_overlay(img, f16, i8, title, out_dir / f"int8_audit_worst_{rank}_{p.stem}.png")
    print(f"[+] Saved top-3 worst-case diff overlays to {out_dir}/int8_audit_worst_*.png")

    passed = (has_matches and recall >= 97.0) and (fp_rate <= 2.0) and (mean_iou >= 0.92) and (mean_ds <= 0.05)
    print(f"\n--> TEST 2 RESULT: {'PASS' if passed else 'NEEDS MIXED-PRECISION HEAD TUNING (see §4.3)'}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()






