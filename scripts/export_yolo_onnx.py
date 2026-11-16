#!/usr/bin/env python3
"""
High-Throughput Edge AI: YOLOv8 / YOLOv11 ONNX Exporter
Part of Week 1 Track B: Clean Model Export for TensorRT Optimization
"""

import argparse
import sys
import os

def export_yolo(model_name: str, output_path: str, imgsz: int = 640, dynamic_batch: bool = False, half: bool = False):
    print(f"[*] Loading Ultralytics model: {model_name}...")
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[!] Ultralytics not installed. Install via: pip install ultralytics onnx onnxsim")
        sys.exit(1)

    model = YOLO(model_name)

    print(f"[*] Exporting to ONNX:")
    print(f"    - Input Resolution: {imgsz}x{imgsz}")
    print(f"    - Dynamic Batch:    {dynamic_batch}")
    print(f"    - FP16 (Half):       {half}")
    print(f"    - Destination:      {output_path}")

    # Export without built-in NMS so that onnx_graphsurgeon can graft the high-performance EfficientNMS_TRT plugin
    exported_file = model.export(
        format="onnx",
        imgsz=imgsz,
        dynamic=dynamic_batch,
        half=half,
        simplify=True,
        opset=17
    )
    
    if output_path and exported_file != output_path:
        os.replace(exported_file, output_path)
        print(f"[+] Successfully exported clean ONNX model to: {output_path}")
    else:
        print(f"[+] Successfully exported clean ONNX model to: {exported_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export YOLO model to ONNX for TensorRT Graph Surgery")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Path or name of YOLO model (e.g. yolov8n.pt, yolov11n.pt)")
    parser.add_argument("--output", type=str, default="yolov8n_raw.onnx", help="Output ONNX filename")
    parser.add_argument("--imgsz", type=int, default=640, help="Square input image dimension")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic batch size")
    parser.add_argument("--half", action="store_true", help="Export in FP16 precision")

    args = parser.parse_args()
    export_yolo(args.model, args.output, args.imgsz, args.dynamic, args.half)
