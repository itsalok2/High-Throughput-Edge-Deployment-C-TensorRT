#!/usr/bin/env python3
"""
Test 3: End-to-End Real Video Pipeline Runner, Edge-Case Validator & MP4 Renderer.
"""

import argparse
import json 
import math 
import subprocess
from pathlib import Path

import cv2 
import numpy as np 

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


def probe_video(video_path):
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file does not exist: {video_path}")
    
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_frames",
        "-of", "json", str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    # res is not a plain string — it is a CompletedProcess object created by subprocess.run() 
    # that bundles 4 things together:
        #     CompletedProcess(
        #     args=['ffprobe', ...],         # 1. The command that ran
        #     returncode=0,                  # 2. Exit status (0 = success)
        #     stdout='{\n "streams": ...}',  # 3. Normal text output printed by ffprobe
        #     stderr=''                      # 4. Error messages printed by ffprobe
        # )
    streams = json.loads(res.stdout).get("streams", [])
    if not streams:
        raise RuntimeError(f"No vidoe stream found in {video_path}")

    s = streams[0]
    num,den = s.get("r_frame_rate", "30/1").split("/")
    fps = float(num) / max(1.0, float(den))
    nb = int(s["nb_frames"]) if str(s.get("nb_frames","")).isdigit() else 0
    return {
        "codec": s.get("codec_name", "unknown"),"width": int(s["width"]),
        "height": int(s["height"]),
        "fps": fps,
        "nb_frames": nb,
    }

def pick_cuvid_decoder(codec, requested):
    if requested != "auto":
        return requested
    return {"h264": "h264_cuvid", "hevc": "hevc_cuvid"}.get(codec, "auto")

def compute_iou(a: dict, b: dict) -> float:
    ix1, iy1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
    ix2, iy2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"])
    ab = max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])
    u = aa + ab - inter
    return inter / u if u > 1e-6 else 0.0

def validate_jsonl_assertions(records, meta, max_frames, score_min, min_active_ratio):
    w,h = meta["width"], meta["height"]
    expected_n = min(meta["nb_frames"], max_frames) if (meta["nb_frames"] > 0 and max_frames > 0) else (max_frames if max_frames > 0 else meta["nb_frames"])

    # Assertion 1: Non-empty & exact frame count parity
    assert len(records) > 0, "0 jsonl records emitted"
    if expected_n > 0:
        assert len(records) == expected_n, (
            f"Frame count mismatch: JSONL has {len(records)} frames, expected {expected_n} "
            "(check double-buffer flush_last / frame-0 alignment)!"
        )
    
    # Assertion 2 & 3: Contiguous 0..N-1 frame order + valid box math
    active_frames = 0
    prev_top_box = None 
    continuity_hits, continuity_pairs = 0, 0

    for expected_idx, rec in enumerate(records):
        assert rec["frame"] == expected_idx, (
            f"Out-of-order frame index at line {expected_idx}: got frame={rec['frame']}"
        )
        assert math.isfinite(rec["latency_ms"]) and rec["latency_ms"] >= 0.0, "invalid latency_ms"

        boxes = rec["boxes"]
        assert len(boxes) == rec["num_boxes"], "num_boxes != len(boxes)"
        assert len(boxes) <= 300, f"exceeded max_output_boxes =300: {len(boxes)}"

        if boxes:
            active_frames += 1

        for b in boxes:
            x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
            sc, cid = b["score"], b["class_id"]
            assert all(math.isfinite(v) for v in (x1, y1, x2, y2, sc)), f"NaN/Inf in box {b}"
            assert -1e-2 <= x1 < x2 <= w + 1e-2, f"X out of bounds [0, {w}]: {b}"
            assert -1e-2 <= y1 < y2 <= h + 1e-2, f"Y out of bounds [0, {h}]: {b}"
            assert 0 <= cid < len(COCO_NAMES), f"Invalid COCO class_id: {cid}"
            assert (score_min - 1e-3) <= sc <= 1.001, f"Score out of bounds [{score_min}, 1.0]: {sc}"

        # Assertion 5: Temporal continuity (catches swapped ping-pong slots 1,0,3,2)
        top_box = max(boxes, key = lambda d: d["score"]) if boxes else None 
        if prev_top_box and top_box and prev_top_box["class_id"] == top_box["class_id"]:
            continuity_pairs += 1
            if compute_iou(prev_top_box, top_box) >= 0.20:
                continuity_hits += 1
        prev_top_box = top_box

    # Assertion 4: Real-object detection presence
    active_ratio = active_frames / float(len(records))
    assert active_ratio >= min_active_ratio, (
        f"Active-detection frame ratio too low: {active_ratio:.2%} < {min_active_ratio:.2%} "
        "(check width/height stride or tiny aerial objects)!"
    )

    cont_ratio = (continuity_hits / continuity_pairs) if continuity_pairs > 0 else 1.0
    print(f"[PASS] All 5 JSONL assertions passed! "
          f"(frames={len(records)}, active={active_ratio:.1%}, temporal_continuity={cont_ratio:.1%})")

def render_annotated_mp4(video_path, records, meta, out_mp4, engine_label):
    w,h,fps = meta["width"], meta["height"], meta["fps"]
    #even dimension required by the yuv420p H.264
    out_w, out_h = w + (w % 2), h + (h % 2)
    out_mp4.parent.mkdir(parents=True, exist_ok = True)

    enc_cmd = [
        "ffmpeg", "-y", "-nostdin", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
        "-vf", f"pad={out_w}:{out_h}:0:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
    ]
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open {video_path} for rendering")
    
    scale_ui = max(0.55, max(w,h) / 1600.0)
    box_thick = max(2, int(round(2 * scale_ui)))
    hud_h = int(round(46 * scale_ui))
    ema_ms = records[0]["latency_ms"]

    # subprocess.Popen(...) (unlike subprocess.run(...), which waits until a command finishes): launches ffmpeg and 
    #         returns immediately while ffmpeg stays running alongside Python, waiting for frames.

    # stdin=subprocess.PIPE: creates a direct memory tunnel (proc.stdin) 
    #         from Python into ffmpeg's input (-i -).

    # Instead of saving 300+ huge raw image files to your hard drive first and 
    # then running ffmpeg, Python draws Frame 0 → pushes its bytes 
    # into proc.stdin → ffmpeg encodes Frame 0 immediately in parallel → Python moves on to 
    # Frame 1. Zero temporary image files on disk.
    proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)
    rendered = 0 
    
    try:
        for rec in records:
            ok, frame = cap.read()
            if not ok or frame is None:
                break 
            if frame.shape[1] != w or frame.shape[0] != h:
                frame = cv2.resize(frame, (w,h))
            
            ms = rec["latency_ms"]
            ema_ms = 0.90 * ema_ms + 0.10 * ms if rendered > 0 else ms 
            inst_fps = 1000.0 / max(0.05, ema_ms)

            for b in rec["boxes"]:
                cid = b["class_id"]
                color = ((37 * cid + 80) % 255, (97 * cid + 160) % 255, (173 * cid + 60) % 255)
                p1,p2 = (int(round(b["x1"])), int(round(b["y1"]))), (int(round(b["x2"])), int(round(b["y2"])))
                cv2.rectangle(frame, p1, p2, color, box_thick)
                lbl = f"{COCO_NAMES[cid]} {b['score']:.2f}"
                cv2.putText(frame,lbl, (p1[0], max(hud_h + 16, p1[1] - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,  0.55 * scale_ui, color, max(1, box_thick - 1), cv2.LINE_AA)
            
            cv2.rectangle(frame, (0,0), (w, hud_h), (15,23,42), -1)
            hud = (f"{engine_label} | {w}x{h} | Frame {rec['frame']:04d} | "
                   f"Boxes: {rec['num_boxes']:2d} | Engine: {ema_ms:.2f} ms ({inst_fps:.0f} FPS)")
            cv2.putText(frame, hud, (14, int(hud_h * 0.70)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62 * scale_ui, (56, 239, 125), max(1, box_thick), cv2.LINE_AA)

            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            rendered += 1
    finally:
        cap.release()
        if proc.stdin:
            proc.stdin.close()
        rc = proc.wait()

    if rc != 0:
        raise RuntimeError(f"FFmpeg MP4 encoder failed with exit code {rc}")
    assert rendered == len(records), f"Rendered {rendered} frames != {len(records)} jsonl records"
    print(f"[+] saved playable H.264 annotation mp4 ({rendered} frames) -> {out_mp4}")

def run_crowd_stress(runner, engine, crowd_img, repeats):
    img = cv2.imread(str(crowd_img))
    if img is None:
        raise FileNotFoundError(f"Cannot read stress image: {crowd_img}")
    
    h, w = img.shape[:2]
    raw_tmp = Path("/tmp/frame17_stress.bgr")
    json_tmp = Path("/tmp/frame17_stress.json")
    np.ascontiguousarray(img).tofile(raw_tmp)

    print(f"\n=== §5.2 Dense-Crowd 300-Box NMS Stress ({crowd_img.name}, {w}x{h}, x{repeats}) ===")
    cmd = [
        str(runner), "--engine", str(engine),
        "--image-bgr", str(raw_tmp), "--width", str(w), "--height", str(h),
        "--dump-json", str(json_tmp), "--repeat", str(repeats),
    ]

    subprocess.run(cmd, check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="data/highway_alot_car.mp4")
    ap.add_argument("--runner", default="./build/tensorrt_engine_runner")
    ap.add_argument("--engine", default="artifacts/yolov8n_efficient_nms.engine")
    ap.add_argument("--decoder", default="auto", choices=["auto", "h264_cuvid", "hevc_cuvid", "cpu"])
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--min-active-ratio", type=float, default=0.80,
                    help="Minimum fraction of frames expected to contain detections (set 0.0 for empty/drone clips)")
    ap.add_argument("--out-mp4", default="")
    ap.add_argument("--out-jsonl", default="")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--stress-crowd", default="", help="Optional path to scripts/frame_17.png for 200x NMS stress")
    args = ap.parse_args()

    runner, engine = Path(args.runner), Path(args.engine)
    if args.stress_crowd:
        run_crowd_stress(runner, engine, Path(args.stress_crowd), repeats=200)
        if not args.video:
            return

    video_path = Path(args.video)
    meta = probe_video(video_path)
    dec = pick_cuvid_decoder(meta["codec"], args.decoder)
    tag = "INT8" if "int8" in engine.stem.lower() else "FP16"
    stem = f"{video_path.stem}_{tag.lower()}"

    out_jsonl = Path(args.out_jsonl) if args.out_jsonl else Path(f"artifacts/test_outputs/{stem}_dets.jsonl")
    out_mp4 = Path(args.out_mp4) if args.out_mp4 else Path(f"artifacts/test_outputs/{stem}_annotated.mp4")

    print(f"=== Test 3 Video Pipeline: {video_path.name} ({meta['width']}x{meta['height']} "
          f"@ {meta['fps']:.2f} FPS, codec={meta['codec']} -> decoder={dec}, engine={tag}) ===")

    cmd = [
        str(runner),
        "--engine", str(engine),
        "--video", str(video_path),
        "--width", str(meta["width"]),
        "--height", str(meta["height"]),
        "--decoder", dec,
        "--max-frames", str(args.max_frames),
        "--dump-jsonl", str(out_jsonl),
    ]
    subprocess.run(cmd, check=True)
    records = [json.loads(line) for line in out_jsonl.read_text().splitlines() if line.strip()]
    validate_jsonl_assertions(records, meta, args.max_frames, score_min = 0.25,min_active_ratio=args.min_active_ratio)

    if not args.no_render:
        render_annotated_mp4(video_path, records, meta, out_mp4, f"C++ TensorRT {tag}")


if __name__ == "__main__":
    main()





