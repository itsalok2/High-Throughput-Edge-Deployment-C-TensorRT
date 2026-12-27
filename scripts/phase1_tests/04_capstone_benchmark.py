#!/usr/bin/env python3
"""
Test 4: Phase 1 Capstone 4-Way Head-to-Head Benchmark
Compares:
  1. Python PyTorch FP32 (ultralytics yolov8n.pt)
  2. Python ONNX Runtime (CUDAExecutionProvider on yolov8n_raw.onnx)
  3. C++20 TensorRT FP16 (DoubleBufferedPipeline + EfficientNMS_TRT)
  4. C++20 TensorRT INT8 (Real-Calibrated + EfficientNMS_TRT)

Each runtime executes in an isolated subprocess for clean Peak GPU VRAM tracking.
"""

import argparse
import json 
import subprocess
import sys 
import tempfile
import threading
import time
from pathlib import Path 

import cv2 
import numpy as np 

#=====================shared helpers
def compute_iou(a, b):
  ix1, iy1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
  ix2, iy2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
  inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
  aa = max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"])
  ab = max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])
  u = aa + ab - inter
  return inter / u if u > 1e-6 else 0.0

def letterbox_640(img_bgr):
  h,w = img_bgr.shape[:2]
  scale = min(640.0 / w, 640.0 / h)
  nw, nh = int(round(w * scale)), int(round(h * scale))
  ox, oy = (640.0 - scale * w) * 0.5, (640.0 - scale * h) * 0.5
  pad_l, pad_t = int(round(ox)), int(round(oy))
  resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
  canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
  canvas[pad_t : pad_t + nh, pad_l : pad_l + nw] = resized
  return canvas, scale, ox, oy

def summarize_latencies(lat_ms: list[float]) -> dict:
  arr = np.sort(np.asarray(lat_ms, dtype=np.float64))
  n = len(arr)
  avg = float(np.mean(arr))
  return {
    "avg_ms": avg,
    "p50_ms": float(arr[min(n - 1, int(n * 0.50))]),
    "p99_ms": float(arr[min(n - 1, int(n * 0.99))]),
    "fps": 1000.0 / max(1e-6, avg)
  }

def write_jsonl(path: Path, frame_boxes: list[list[dict]]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  with open(path, "w") as f:
      for idx, boxes in enumerate(frame_boxes):
          f.write(json.dumps({"frame": idx, "boxes": boxes}) + "\n")

def load_jsonl(path: Path) -> list[list[dict]]:
  return [json.loads(line)["boxes"] for line in path.read_text().splitlines() if line.strip()]

def mean_iou_vs_ref(ref_frames: list[list[dict]], test_frames: list[list[dict]],
                    core_min: float = 0.30) -> float:
  ious = []
  for ref_b, test_b in zip(ref_frames, test_frames):
    used = set()
    for r in sorted(ref_b, key = lambda d: d["score"], reverse=True):
      if r["score"] < core_min:
        continue
      best_j, best_ov = -1, 0.0
      for j, t in enumerate(test_b):
        if j in used or t["class_id"] != r["class_id"]:
          continue
        
        ov = compute_iou(r,t)
        if ov > best_ov:
          best_ov, best_j = ov, j
      if best_j >= 0 and best_ov >= 0.50:
        used.add(best_j)
        ious.append(best_ov)
  
  return float(np.mean(ious)) if ious else 0.0

def load_frame_pool(raw_path: Path, w: int, h: int) -> list[np.ndarray]:
  data = np.fromfile(raw_path, dtype = np.uint8)
  frame_elems = w * h * 3
  k = len(data) // frame_elems
  return [data[i * frame_elems : (i + 1) * frame_elems].reshape(h, w, 3) for i in range(k)]

def worker_pytorch(args) -> None:
  import torch
  from ultralytics import YOLO

  frames = load_frame_pool(Path(args.pool), args.width, args.height)
  k = len(frames)
  model = YOLO(args.pt_model)
  model.to("cuda")

  ref_boxes = []
  for img in frames:
    canvas, scale, ox, oy = letterbox_640(img)
    res = model.predict(canvas, imgsz = 640, conf = 0.25, iou = 0.45,
                        max_det = 300,device = 0, half = False, verbose = False)[0]

    b_list = []
    for box in res.boxes:
      x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
      b_list.append({
        "x1": max(0.0, (x1 - ox) / scale), "y1": max(0.0, (y1 - oy) / scale),
        "x2": min(float(args.width), (x2 - ox) / scale),
        "y2": min(float(args.height), (y2 - oy) / scale),
        "score": float(box.conf[0].item()), "class_id": int(box.cls[0].item())
      })
    ref_boxes.append(b_list)
  write_jsonl(Path(args.dump_jsonl), ref_boxes)

  # 2. Warmup standard Ultralytics FP32 end-to-end (1080p -> 640 -> boxes)
  for i in range(args.warmup):
    model.predict(frames[i % k], imgsz = 640, conf = 0.25, iou = 0.45, max_det = 300,
                  device = 0, half = False,verbose = False)
  torch.cuda.synchronize()
  torch.cuda.reset_peak_memory_stats()

  # 3 timed 500-frame benchmark
  lat_ms = []
  for i in range(args.num_frames):
    img = frames[i % k]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = model.predict(img, imgsz=640, conf=0.25, iou=0.45, max_det=300,
                      device=0, half=False, verbose=False)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    lat_ms.append((t1 - t0) * 1000.0)
  
  stats = summarize_latencies(lat_ms)
  stats["fallback_vram_mib"] = torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)
  stats["precision"] = "FP32"
  print("BENCH_JSON=" + json.dumps(stats))

def ort_infer_ones(sess, in_name: str, img_bgr: np.ndarray, w: int, h: int) -> list[dict]:
  canvas, scale, ox, oy = letterbox_640(img_bgr)
  rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
  inp = np.transpose(rgb, (2,0,1)).astype(np.float32) * (1.0/255.0)
  inp = np.ascontiguousarray(inp[None, ...])

  out = sess.run(None, {in_name: inp})[0][0] # [84, 8400]
  preds = out.T  # [8400, 84]
  scores_all = preds[:, 4:]
  cls_ids = np.argmax(scores_all, axis=1)
  scores = scores_all[np.arange(len(preds)), cls_ids]

  keep = scores >= 0.25
  if not np.any(keep):
    return []
  
  boxes_xywh = preds[keep, :4]
  scores_k = scores[keep]
  cls_k = cls_ids[keep]

  # Convert center-xywh -> top-left xywh for cv2.dnn.NMSBoxes
  tlwh = np.empty_like(boxes_xywh)
  tlwh[:, 0] = boxes_xywh[:, 0] - 0.5 * boxes_xywh[:, 2]
  tlwh[:, 1] = boxes_xywh[:, 1] - 0.5 * boxes_xywh[:, 3]
  tlwh[:, 2] = boxes_xywh[:, 2]
  tlwh[:, 3] = boxes_xywh[:, 3]

  idxs = cv2.dnn.NMSBoxes(tlwh.tolist(), scores_k.tolist(), 0.25, 0.45, top_k=300)
  if len(idxs) == 0:
    return []
  
  idxs = np.asarray(idxs).reshape(-1)

  dets = []
  for idx in idxs:
    bx1, by1, bw, bh = tlwh[idx]
    bx2, by2 = bx1 + bw, by1 + bh
    dets.append({
        "x1": max(0.0, float((bx1 - ox) / scale)),
        "y1": max(0.0, float((by1 - oy) / scale)),
        "x2": min(float(w), float((bx2 - ox) / scale)),
        "y2": min(float(h), float((by2 - oy) / scale)),
        "score": float(scores_k[idx]),
        "class_id": int(cls_k[idx]),
    })

  return dets

def worker_ort(args) -> None:
  try:
    import onnxruntime as ort 
  except ImportError:
    print("BENCH_JSON=" + json.dumps({"skipped": True, "reason": "onnxruntime not installed"}))
    return 
  
  avail = ort.get_available_providers()
  if "CUDAExecutionProvider" in avail:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
  else:
      providers = ["CPUExecutionProvider"]
    
  sess = ort.InferenceSession(args.onnx_raw, providers = providers)
  active_ep = sess.get_providers()[0]
  in_name = sess.get_inputs()[0].name
  frames = load_frame_pool(Path(args.pool), args.width, args.height)
  k = len(frames)

  # 1. Untimed accuracy dump over K unique frames
  all_dets = [ort_infer_ones(sess, in_name, img, args.width, args.height) for img in frames]
  write_jsonl(Path(args.dump_jsonl), all_dets)

  #warmup
  for i in range(args.warmup):
    _ = ort_infer_ones(sess, in_name, frames[i % k], args.width, args.height)
  
  # 3. Timed frames (cap CPU fallback to 100 frames if no CUDA EP so it doesn't hang)
  n_run = args.num_frames if active_ep == "CUDAExecutionProvider" else min(args.num_frames, 100)
  lat_ms = []
  for i in range(n_run):
    t0 = time.perf_counter()
    _ = ort_infer_ones(sess, in_name, frames[i % k], args.width, args.height)
    t1 = time.perf_counter()
    lat_ms.append((t1 - t0)* 1000.0)

  stats = summarize_latencies(lat_ms)
  stats["provider"] = active_ep
  stats["precision"] = "FP32 (CUDA)" if active_ep == "CUDAExecutionProvider" else "FP32 (CPU)"
  print("BENCH_JSON=" + json.dumps(stats))

# ------------------------- Orchestrator -------------------------
def run_with_vram_monitor(cmd: list[str]) -> tuple[dict, float]:
  """Launches cmd in an isolated subprocess and samples exact per-PID Peak GPU VRAM via nvidia-smi."""
  proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
  peak_mib = 0.0 
  stop_evt = threading.Event()

  def poll_vram():
    nonlocal peak_mib
    while not stop_evt.is_set():
      try:
        out = subprocess.check_output(
          ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
          stderr=subprocess.DEVNULL, text=True, timeout=1.0
        )
        for line in out.splitlines():
          parts = [p.strip() for p in line.split(",")]
          if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == proc.pid:
            if parts[1].replace(".", "", 1).isdigit():
              peak_mib = max(peak_mib, float(parts[1]))
      except Exception:
        pass
      stop_evt.wait(0.04)
  
  t = threading.Thread(target=poll_vram, daemon=True)
  t.start()
  stdout, stderr = proc.communicate()
  stop_evt.set()
  t.join(timeout=1.0)

  if proc.returncode != 0:
    raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{stdout}\n{stderr}")
  
  parsed = None
  for line in stdout.splitlines():
      if line.startswith("BENCH_JSON="):
          parsed = json.loads(line.split("BENCH_JSON=", 1)[1])
      elif line.startswith("[TRT INFO]") and "now:" in line and "GPU" in line:
          # Parse fallback TRT context VRAM if nvidia-smi missed a super-fast process
          try:
              after_now = line.split("now:")[1]
              gpu_tok = after_now.split("GPU")[1].strip().split()[0]
              if peak_mib == 0.0 and gpu_tok.isdigit():
                  peak_mib = float(gpu_tok)
          except Exception:
              pass

  if parsed is None:
      raise RuntimeError(f"Missing BENCH_JSON in output:\n{stdout}\n{stderr}")
  if peak_mib == 0.0 and "fallback_vram_mib" in parsed:
      peak_mib = float(parsed["fallback_vram_mib"])
  return parsed, peak_mib

def prepare_frame_pool(video_path: Path, num_unique: int, out_bgr: Path) -> tuple[int, int, int]:
  cap = cv2.VideoCapture(str(video_path))
  if not cap.isOpened():
    raise FileNotFoundError(f"cannot open video: {video_path}")
  
  total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
  h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
  k = min(num_unique, total) if total > 0 else num_unique
  idxs = np.linspace(0, max(0, total - 1), k, dtype=int)

  written = 0
  with open(out_bgr, "wb") as f:
    for idx in idxs:
      cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
      ok, frame = cap.read()
      if ok and frame is not None:
        f.write(np.ascontiguousarray(frame).tobytes())
        written += 1
  
  cap.release()
  if written == 0:
    raise RuntimeError(f"Decoded 0 frames from {video_path}")
  return w, h, written

def get_gpu_name() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        return "Unknown GPU"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["pytorch", "ort"], default="")
    ap.add_argument("--pool", default="")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--dump-jsonl", default="")

    ap.add_argument("--video", default="data/highway_alot_car.mp4")
    ap.add_argument("--unique-frames", type=int, default=50)
    ap.add_argument("--num-frames", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--pt-model", default="yolov8n.pt")
    ap.add_argument("--onnx-raw", default="artifacts/onnx_files/yolov8n_raw.onnx")
    ap.add_argument("--runner", default="./build/tensorrt_engine_runner")
    ap.add_argument("--fp16-engine", default="artifacts/yolov8n_efficient_nms.engine")
    ap.add_argument("--int8-engine", default="artifacts/yolov8n_int8.engine")
    ap.add_argument("--report-md", default="artifacts/test_outputs/phase1_capstone_benchmark_report.md")
    args = ap.parse_args()

    if args.worker == "pytorch":
      worker_pytorch(args)
      return 
    if args.worker == "ort":
      worker_ort(args)
      return 
    
    video_path = Path(args.video)
    gpu_info = get_gpu_name()
    print(f"[*] GPU: {gpu_info}")
    print(f"[*] Pre-decoding {args.unique_frames} unique real frames from {video_path}...")

    with tempfile.TemporaryDirectory() as tmp:
      tmp_dir = Path(tmp)
      pool_path = tmp_dir / "capstone_frame.bgr"
      w, h, k = prepare_frame_pool(video_path, args.unique_frames, pool_path)
      res_label = f"{w}x{h} -> 640"
      print(f"[+] Frame pool ready: {k} unique {w}x{h} frames ({pool_path.stat().st_size / 1e6:.1f} MB)")

      pt_jsonl = tmp_dir / "pt.jsonl"
      ort_jsonl = tmp_dir / "ort.jsonl"
      fp16_jsonl = tmp_dir / "fp16.jsonl"
      int8_jsonl = tmp_dir / "int8.jsonl"

      # 1. PyTorch FP32
      print("\n[1/4] Benchmarking Python PyTorch FP32 (ultralytics)...")
      pt_stats, pt_vram = run_with_vram_monitor([
          sys.executable, __file__, "--worker", "pytorch",
          "--pool", str(pool_path), "--width", str(w), "--height", str(h),
          "--num-frames", str(args.num_frames), "--warmup", str(args.warmup),
          "--pt-model", args.pt_model, "--dump-jsonl", str(pt_jsonl),
      ])
      ref_frames = load_jsonl(pt_jsonl)

      # 2. ONNX Runtime
      print("[2/4] Benchmarking Python ONNX Runtime...")
      ort_stats, ort_vram = run_with_vram_monitor([
          sys.executable, __file__, "--worker", "ort",
          "--pool", str(pool_path), "--width", str(w), "--height", str(h),
          "--num-frames", str(args.num_frames), "--warmup", str(args.warmup),
          "--onnx-raw", args.onnx_raw, "--dump-jsonl", str(ort_jsonl),
      ])
      ort_iou = mean_iou_vs_ref(ref_frames, load_jsonl(ort_jsonl)) if not ort_stats.get("skipped") else 0.0

      # 3. C++ TensorRT FP16
      print("[3/4] Benchmarking C++20 TensorRT FP16 (DoubleBufferedPipeline)...")
      fp16_stats, fp16_vram = run_with_vram_monitor([
          args.runner, "--engine", args.fp16_engine,
          "--bench-real-bgr", str(pool_path), "--width", str(w), "--height", str(h),
          "--num-frames", str(args.num_frames), "--warmup", str(args.warmup),
          "--dump-jsonl", str(fp16_jsonl),
      ])
      fp16_iou = mean_iou_vs_ref(ref_frames, load_jsonl(fp16_jsonl))

      # 4. C++ TensorRT INT8 (Real-Calibrated)
      print("[4/4] Benchmarking C++20 TensorRT INT8 (Real-Calibrated)...")
      int8_stats, int8_vram = run_with_vram_monitor([
          args.runner, "--engine", args.int8_engine,
          "--bench-real-bgr", str(pool_path), "--width", str(w), "--height", str(h),
          "--num-frames", str(args.num_frames), "--warmup", str(args.warmup),
          "--dump-jsonl", str(int8_jsonl),
      ])
      int8_iou = mean_iou_vs_ref(ref_frames, load_jsonl(int8_jsonl))

    base_fps = pt_stats["fps"]
    rows = [
        ("**1. Python PyTorch (`ultralytics`)**", "FP32", pt_stats, pt_vram, "1.000 (ref)"),
    ]
    if ort_stats.get("skipped"):
        rows.append(("**2. Python ONNX Runtime**", "N/A", None, 0.0, "skipped"))
    else:
        rows.append((f"**2. Python ONNX Runtime (`{ort_stats.get('provider', 'EP')}`)**",
                     ort_stats["precision"], ort_stats, ort_vram, f"{ort_iou:.4f}"))
    rows.append(("**3. C++20 TensorRT (`DoubleBufferedPipeline`)**", "FP16", fp16_stats, fp16_vram, f"{fp16_iou:.4f}"))
    rows.append(("**4. C++20 TensorRT (Real-Calibrated)**", "INT8", int8_stats, int8_vram, f"{int8_iou:.4f}"))

    lines = [
        "# Phase 1 Capstone 4-Way Real-Video Benchmark Report",
        "",
        f"- **GPU / Driver:** `{gpu_info}`",
        f"- **Real Input Clip:** `{video_path}` (`{w}×{h}`, `{k}` unique frames cycled across `{args.num_frames}` timed frames after `{args.warmup}` warmup frames)",
        "- **Thresholds:** `imgsz=640`, `conf=0.25`, `iou=0.45`, `max_det=300`",
        "",
        "| Runtime Stack | Precision | Input → Model | Avg (ms) | p50 (ms) | p99 (ms) | Throughput (FPS) | Speedup vs. PyTorch | Peak VRAM (MiB) | Mean IoU vs. FP32 |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, prec, st, vram, iou_str in rows:
        if st is None:
            lines.append(f"| {name} | {prec} | `{res_label}` | — | — | — | — | — | — | {iou_str} |")
        else:
            spd = st["fps"] / base_fps
            lines.append(
                f"| {name} | {prec} | `{res_label}` | {st['avg_ms']:.2f} | {st['p50_ms']:.2f} | "
                f"{st['p99_ms']:.2f} | **{st['fps']:.1f}** | **{spd:.2f}×** | {vram:.0f} | {iou_str} |"
            )

    report = "\n".join(lines) + "\n"
    out_md = Path(args.report_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(report)

    print("\n" + report)
    print(f"[+] Saved Markdown capstone report to: {out_md}")


if __name__ == "__main__":
    main()





