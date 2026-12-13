#!/usr/bin/env python3
"""Convert YOLOv8 raw ONNX body to FP16 (keeping FP32 I/O) and graft EfficientNMS_TRT.

For TensorRT 11+ (strongly typed by default), precision is dictated by the ONNX graph's
tensor dtypes. This script:
  1. Converts yolov8n_raw.onnx backbone/neck/head weights & ops to FP16 with keep_io_types=True
     (so `images` input and `output0` stay FP32 for zero C++ pipeline changes & crisp box math).
  2. Grafts Transpose -> Slice -> cxcywh->x1y1x2y2 -> EfficientNMS_TRT in FP32.
  3. Saves artifacts/onnx_files/yolov8n_efficient_nms_fp16.onnx.
"""
import argparse
from pathlib import Path
import numpy as np
import onnx
import onnx_graphsurgeon as gs

try:
    from onnxruntime.transformers.float16 import convert_float_to_float16
except ImportError:
    from onnxconverter_common.float16 import convert_float_to_float16


def build_fp16_efficient_nms_onnx(raw_onnx_path: Path, out_onnx_path: Path, num_classes: int = 80) -> None:
    print(f"[*] Loading raw ONNX: {raw_onnx_path}")
    model_fp32 = onnx.load(str(raw_onnx_path))

    print("[*] Converting YOLOv8 body to FP16 (keep_io_types=True)...")
    model_fp16 = convert_float_to_float16(model_fp32, keep_io_types=True)

    # Count FP16 vs FP32 initializers as a sanity check
    fp16_inits = sum(1 for init in model_fp16.graph.initializer if init.data_type == onnx.TensorProto.FLOAT16)
    fp32_inits = sum(1 for init in model_fp16.graph.initializer if init.data_type == onnx.TensorProto.FLOAT)
    print(f"[+] Converted initializers -> FP16: {fp16_inits}, FP32: {fp32_inits}")

    graph = gs.import_onnx(model_fp16)
    raw_output = graph.outputs[0]
    print(f"[*] Grafting EfficientNMS_TRT onto output '{raw_output.name}' (dtype={raw_output.dtype}, shape={raw_output.shape})")

    # Step 1: Transpose [B, 84, 8400] -> [B, 8400, 84] & Slice boxes + scores
    current_tensor = raw_output
    if len(raw_output.shape) == 3 and raw_output.shape[1] == (4 + num_classes):
        transposed = gs.Variable(name="yolo_transposed_output", dtype=np.float32)
        graph.nodes.append(gs.Node(
            op="Transpose",
            name="yolo_output_transpose",
            attrs={"perm": [0, 2, 1]},
            inputs=[raw_output],
            outputs=[transposed],
        ))
        current_tensor = transposed

    box_slice_out = gs.Variable(name="raw_boxes_cxcywh", dtype=np.float32)
    graph.nodes.append(gs.Node(
        op="Slice",
        name="slice_boxes_node",
        inputs=[
            current_tensor,
            gs.Constant("starts_box", values=np.array([0], dtype=np.int64)),
            gs.Constant("ends_box", values=np.array([4], dtype=np.int64)),
            gs.Constant("axes_box", values=np.array([2], dtype=np.int64)),
            gs.Constant("steps_box", values=np.array([1], dtype=np.int64)),
        ],
        outputs=[box_slice_out],
    ))

    scores_slice_out = gs.Variable(name="raw_scores", dtype=np.float32)
    graph.nodes.append(gs.Node(
        op="Slice",
        name="slice_scores_node",
        inputs=[
            current_tensor,
            gs.Constant("start_score", values=np.array([4], dtype=np.int64)),
            gs.Constant("ends_score", values=np.array([4 + num_classes], dtype=np.int64)),
            gs.Constant("axes_score", values=np.array([2], dtype=np.int64)),
            gs.Constant("steps_score", values=np.array([1], dtype=np.int64)),
        ],
        outputs=[scores_slice_out],
    ))

    # Step 2: Convert [cx, cy, w, h] -> [x1, y1, x2, y2]
    cx = gs.Variable(name="box_cx", dtype=np.float32)
    cy = gs.Variable(name="box_cy", dtype=np.float32)
    w = gs.Variable(name="box_w", dtype=np.float32)
    h = gs.Variable(name="box_h", dtype=np.float32)
    graph.nodes.append(gs.Node(
        op="Split",
        name="split_cxcywh",
        attrs={"axis": 2, "num_outputs": 4},
        inputs=[box_slice_out],
        outputs=[cx, cy, w, h],
    ))

    half = gs.Constant("const_half", values=np.array([0.5], dtype=np.float32))
    half_w = gs.Variable(name="half_w", dtype=np.float32)
    half_h = gs.Variable(name="half_h", dtype=np.float32)
    graph.nodes.append(gs.Node(op="Mul", name="mul_half_w", inputs=[w, half], outputs=[half_w]))
    graph.nodes.append(gs.Node(op="Mul", name="mul_half_h", inputs=[h, half], outputs=[half_h]))

    x1 = gs.Variable(name="box_x1", dtype=np.float32)
    y1 = gs.Variable(name="box_y1", dtype=np.float32)
    x2 = gs.Variable(name="box_x2", dtype=np.float32)
    y2 = gs.Variable(name="box_y2", dtype=np.float32)
    graph.nodes.append(gs.Node(op="Sub", name="sub_x1", inputs=[cx, half_w], outputs=[x1]))
    graph.nodes.append(gs.Node(op="Sub", name="sub_y1", inputs=[cy, half_h], outputs=[y1]))
    graph.nodes.append(gs.Node(op="Add", name="add_x2", inputs=[cx, half_w], outputs=[x2]))
    graph.nodes.append(gs.Node(op="Add", name="add_y2", inputs=[cy, half_h], outputs=[y2]))

    final_boxes = gs.Variable(name="detection_boxes_corner", dtype=np.float32)
    graph.nodes.append(gs.Node(
        op="Concat",
        name="concat_x1y1x2y2",
        attrs={"axis": 2},
        inputs=[x1, y1, x2, y2],
        outputs=[final_boxes],
    ))

    # Step 3: Graft EfficientNMS_TRT
    num_detections = gs.Variable(name="num_detections", dtype=np.int32)
    detection_boxes = gs.Variable(name="detection_boxes", dtype=np.float32)
    detection_scores = gs.Variable(name="detection_scores", dtype=np.float32)
    detection_classes = gs.Variable(name="detection_classes", dtype=np.int32)

    graph.nodes.append(gs.Node(
        op="EfficientNMS_TRT",
        name="efficient_nms_trt_plugin",
        attrs={
            "plugin_version": "1",
            "score_threshold": 0.25,
            "iou_threshold": 0.45,
            "max_output_boxes": 300,
            "background_class": -1,
            "score_activation": 0,
            "box_coding": 0,
        },
        inputs=[final_boxes, scores_slice_out],
        outputs=[num_detections, detection_boxes, detection_scores, detection_classes],
    ))

    graph.outputs = [num_detections, detection_boxes, detection_scores, detection_classes]
    graph.cleanup().toposort()

    out_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(gs.export_onnx(graph), str(out_onnx_path))
    print(f"[+] Saved FP16 EfficientNMS_TRT ONNX graph to: {out_onnx_path}")


if __name__ == "__main__":
    onnx_dir = Path(__file__).resolve().parent.parent / "artifacts" / "onnx_files"
    parser = argparse.ArgumentParser(description="Convert YOLOv8 raw ONNX to FP16 + EfficientNMS_TRT")
    parser.add_argument("--input", type=Path, default=onnx_dir / "yolov8n_raw.onnx")
    parser.add_argument("--output", type=Path, default=onnx_dir / "yolov8n_efficient_nms_fp16.onnx")
    args = parser.parse_args()
    build_fp16_efficient_nms_onnx(args.input, args.output)
