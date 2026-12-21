#!/usr/bin/env python3
"""
Test 2 Prep: Builds a diverse INT8 calibration set (.cbgr) and a temporally
held-out validation set (.jpg) from local videos (+ optional COCO val2017 dir).
"""

import argparse
import random
import struct 
from pathlib import Path 

import cv2
import numpy as np 

DEFAULT_SOURCES = [
    ("data/highway_some_car.mp4", 90),
    ("data/highway_alot_car.mp4", 60),
    ("data/highway_car.mp4", 60),
    ("data/bird.mp4", 60),
    ("data/32471-392669575_60fps.mp4", 40),
]

def resize_max_dim(img,max_dim):
    """Preserves exact aspect ratio while capping large 4K frames to save disk I/O."""
    if max_dim <= 0:
        return img 
    
    h,w = img.shape[:2]
    longest = max(h,w)
    if longest <= max_dim:
        return img 
    
    scale = max_dim / float(longest)
    return cv2.resize(img, (int(round(w * scale)), int(round(h * scale))),interpolation=cv2.INTER_AREA)

def write_cbgr(img_bgr, out_path):
    img = np.ascontiguousarray(img_bgr, dtype=np.uint8)
    h,w = img.shape[:2]
    with open(out_path, "wb") as f:
        f.write(struct.pack("<ii", w, h))
        f.write(img.tobytes())

def sample_video(video_path, total_samples, calib_dir, val_dir, max_dim):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[!] Skipping missing/unreadable video: {video_path}")
        return 0,0 
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return 0, 0
    
    # Sample evenly across the whole timeline (never consecutive duplicate frames)
    n = min(total_samples, total_frames)
    indices = np.linspace(0, total_frames - 1, n, dtype=int).tolist()
    split_idx = int(len(indices) * 0.75) # Temporal split: first 75% calib, last 25% unseen val

    calib_cnt, val_cnt = 0, 0
    stem = video_path.stem 

    for i, frame_idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        if i < split_idx:
            write_cbgr(resize_max_dim(frame, max_dim), calib_dir / f"{stem}_f{frame_idx:05d}.cbgr")
            calib_cnt += 1            
        else:
            cv2.imwrite(str(val_dir / f"{stem}_f{frame_idx:05d}.jpg"), frame,[cv2.IMWRITE_JPEG_QUALITY,95])
            val_cnt += 1
    
    cap.release()
    print(f"  {video_path.name:<34} -> calib: {calib_cnt:3d} (.cbgr) | held-out val: {val_cnt:3d} (.jpg)")
    return calib_cnt, val_cnt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib-dir", default="data/test_suite/calib_bgr")
    ap.add_argument("--val-dir", default="data/test_suite/val_images")
    ap.add_argument("--max-dim", type=int, default=1280,
                    help="Cap longest calibration edge to save disk space (0 = native resolution)")
    ap.add_argument("--extra-coco-dir", default="",
                    help="Optional folder of COCO val2017 .jpg images for 80-class diversity")
    ap.add_argument("--max-extra", type=int, default=200)
    args = ap.parse_args()

    calib_dir = Path(args.calib_dir)
    val_dir = Path(args.val_dir)
    calib_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    # Clear previous runs so counts stay exact
    for f in calib_dir.glob("*.cbgr"):
        f.unlink()
    for f in val_dir.glob("*.jpg"):
        f.unlink()
    
    tot_c, tot_v = 0, 0
    print("[*] Sampling local videos (75% calib / 25% held-out val):")

    for rel_path, count in DEFAULT_SOURCES:
        c,v = sample_video(Path(rel_path), count, calib_dir, val_dir, args.max_dim)
        tot_c += c
        tot_v += v 
    
    if args.extra_coco_dir:
        extra = sorted([p for p in Path(args.extra_coco_dir).iterdir() if p.suffix.lower() in {".jpg",".png",".jpeg"}])
        random.Random(42).shuffle(extra)
        added = 0 
        for p in extra[: args.max_extra]:
            img = cv2.imread(str(p))
            if img is None:
                continue
            write_cbgr(resize_max_dim(img, args.max_dim), calib_dir / f"coco_{p.stem}.cbgr")
            added += 1
        tot_c += added
        print(f"  COCO extra ({args.extra_coco_dir}) -> calib: {added:3d} (.cbgr)")

    print(f"\n[+] Ready: {tot_c} calibration files in {calib_dir}/ | {tot_v} held-out val images in {val_dir}/")


if __name__ == "__main__":
    main()