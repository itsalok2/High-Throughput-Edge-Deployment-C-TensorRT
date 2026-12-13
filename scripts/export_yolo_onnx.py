#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
import sys

LEARNING_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = LEARNING_DIR.parent
ONNX_DIR = LEARNING_DIR / "artifacts" / "onnx_files"

def export_model(model_name,output_path,imgsz,dynamic_batch=False,half=False):
    print(f"[*] Loading Ultralytics model: {model_name}...")
    
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[!] Ultralytics not installed. Activate your 'football' conda env first.")
        sys.exit(1)
    
    model = YOLO(model_name)
    print(f"[*] Exporting to ONNX ({imgsz}x{imgsz}, dynamic={dynamic_batch}, fp16={half})...")

    exported_file = model.export(
        format = "onnx",
        imgsz = imgsz,
        dynamic = dynamic_batch,
        half = half,
        simplify = True,
        opset = 17
    )

    if output_path and exported_file != output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        os.replace(exported_file,output_path)
        print(f"[+] saved clean onnx model to: {output_path}")
    else:
        output_path = exported_file
        print(f"[+] Saved clean ONNX model to: {output_path}")
    return output_path

def inspect_onnx(onnx_path):
    import onnx 

    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)
    print("\n--- ONNX Graph Inspection ---")
    print(f"Total nodes in graph: {len(model.graph.node)}")

    for inp in model.graph.input:
        dims = [d.dim_value if d.dim_value > 0 else d.dim_param for d in inp.type.tensor_type.shape.dim]
        print(f"Input  -> name: '{inp.name}', shape: {dims}")
    
    for out in model.graph.output:
        dims = [d.dim_value if d.dim_value > 0 else d.dim_param for d in out.type.tensor_type.shape.dim]
        print(f"Output -> name: '{out.name}', shape: {dims}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export YOLO model to ONNX")
    parser.add_argument("--model", type=str, default=str(REPO_DIR / "yolov8n.pt"), help="YOLO weights file")
    parser.add_argument("--output", type=str, default=str(ONNX_DIR / "yolov8n_raw.onnx"), help="Output ONNX path")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic batch size")
    parser.add_argument("--half", action="store_true", help="Export in FP16")

    args = parser.parse_args()
    onnx_file = export_model(args.model,args.output,args.imgsz,args.dynamic,args.half)

    inspect_onnx(args.output)