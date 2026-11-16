#!/usr/bin/env python3
"""
High-Throughput Edge AI: ONNX Graph Surgery with EfficientNMS_TRT
Part of Week 1 Track B: Eliminating CPU Post-Processing via Fused TensorRT Plugin

This script:
1. Parses an exported YOLOv8 / YOLOv11 ONNX graph using onnx_graphsurgeon.
2. Identifies the output tensor [batch, 84, 8400] (4 box coords + 80 class scores).
3. Transposes and slices it into decoupled 'boxes' [batch, 8400, 4] and 'scores' [batch, 8400, 80].
4. Converts box coordinates from center format [cx, cy, w, h] to corner format [x1, y1, x2, y2].
5. Grafts NVIDIA's 'EfficientNMS_TRT' plugin node to execute hardware-accelerated NMS in <0.2ms.
6. Prunes unused graph branches and serializes the optimized ONNX model.
"""

import argparse
import sys
import numpy as np

def perform_graph_surgery(
    input_onnx: str,
    output_onnx: str,
    score_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    max_output_boxes: int = 300,
    num_classes: int = 80
):
    print(f"[*] Loading ONNX model from: {input_onnx}")
    try:
        import onnx
        import onnx_graphsurgeon as gs
    except ImportError:
        print("[!] Required libraries not found. Install via: pip install onnx onnx_graphsurgeon")
        sys.exit(1)

    graph = gs.import_onnx(onnx.load(input_onnx))
    print(f"[+] Loaded graph: {graph.name} with {len(graph.nodes)} nodes")

    # Locate the raw output tensor
    # YOLOv8/v11 output is typically named 'output0' with shape [batch, 4 + num_classes, num_anchors]
    raw_output = graph.outputs[0]
    print(f"[*] Original output tensor: '{raw_output.name}' with shape {raw_output.shape} and dtype {raw_output.dtype}")

    # Check if transpose is needed: [batch, 84, 8400] -> [batch, 8400, 84]
    # In dynamic graphs, shape might contain strings or symbols (e.g. ['batch', 84, 'num_anchors'])
    needs_transpose = False
    if len(raw_output.shape) == 3:
        if raw_output.shape[1] == (4 + num_classes):
            needs_transpose = True

    current_tensor = raw_output
    if needs_transpose:
        print("[*] Transposing output from [batch, 84, 8400] to [batch, 8400, 84]...")
        transposed_tensor = gs.Variable(
            name="yolo_transposed_output",
            dtype=raw_output.dtype
        )
        transpose_node = gs.Node(
            op="Transpose",
            name="yolo_output_transpose",
            attrs={"perm": [0, 2, 1]},
            inputs=[raw_output],
            outputs=[transposed_tensor]
        )
        graph.nodes.append(transpose_node)
        current_tensor = transposed_tensor

    # Slice out box coordinates: [batch, 8400, 0:4]
    # and class scores: [batch, 8400, 4:84]
    print("[*] Slicing into decoupled bounding boxes and classification scores...")

    box_slice_out = gs.Variable(name="raw_boxes_cxcywh", dtype=np.float32)
    slice_boxes_node = gs.Node(
        op="Slice",
        name="slice_boxes_node",
        inputs=[
            current_tensor,
            gs.Constant("starts_box", values=np.array([0], dtype=np.int64)),
            gs.Constant("ends_box", values=np.array([4], dtype=np.int64)),
            gs.Constant("axes_box", values=np.array([2], dtype=np.int64)),
            gs.Constant("steps_box", values=np.array([1], dtype=np.int64))
        ],
        outputs=[box_slice_out]
    )
    graph.nodes.append(slice_boxes_node)

    scores_slice_out = gs.Variable(name="raw_scores", dtype=np.float32)
    slice_scores_node = gs.Node(
        op="Slice",
        name="slice_scores_node",
        inputs=[
            current_tensor,
            gs.Constant("starts_score", values=np.array([4], dtype=np.int64)),
            gs.Constant("ends_score", values=np.array([4 + num_classes], dtype=np.int64)),
            gs.Constant("axes_score", values=np.array([2], dtype=np.int64)),
            gs.Constant("steps_score", values=np.array([1], dtype=np.int64))
        ],
        outputs=[scores_slice_out]
    )
    graph.nodes.append(slice_scores_node)

    # Box conversion: [cx, cy, w, h] -> [x1, y1, x2, y2]
    # x1 = cx - w * 0.5, y1 = cy - h * 0.5
    # x2 = cx + w * 0.5, y2 = cy + h * 0.5
    print("[*] Inserting box coordinate transformation nodes (cxcywh -> x1y1x2y2)...")
    
    # Split boxes into cx, cy, w, h
    cx = gs.Variable(name="box_cx", dtype=np.float32)
    cy = gs.Variable(name="box_cy", dtype=np.float32)
    w  = gs.Variable(name="box_w", dtype=np.float32)
    h  = gs.Variable(name="box_h", dtype=np.float32)
    
    split_boxes_node = gs.Node(
        op="Split",
        name="split_cxcywh",
        attrs={"axis": 2, "num_outputs": 4},
        inputs=[box_slice_out],
        outputs=[cx, cy, w, h]
    )
    graph.nodes.append(split_boxes_node)

    half_const = gs.Constant("const_half", values=np.array([0.5], dtype=np.float32))
    
    half_w = gs.Variable(name="half_w", dtype=np.float32)
    graph.nodes.append(gs.Node(op="Mul", name="mul_half_w", inputs=[w, half_const], outputs=[half_w]))

    half_h = gs.Variable(name="half_h", dtype=np.float32)
    graph.nodes.append(gs.Node(op="Mul", name="mul_half_h", inputs=[h, half_const], outputs=[half_h]))

    x1 = gs.Variable(name="box_x1", dtype=np.float32)
    graph.nodes.append(gs.Node(op="Sub", name="sub_x1", inputs=[cx, half_w], outputs=[x1]))

    y1 = gs.Variable(name="box_y1", dtype=np.float32)
    graph.nodes.append(gs.Node(op="Sub", name="sub_y1", inputs=[cy, half_h], outputs=[y1]))

    x2 = gs.Variable(name="box_x2", dtype=np.float32)
    graph.nodes.append(gs.Node(op="Add", name="add_x2", inputs=[cx, half_w], outputs=[x2]))

    y2 = gs.Variable(name="box_y2", dtype=np.float32)
    graph.nodes.append(gs.Node(op="Add", name="add_y2", inputs=[cy, half_h], outputs=[y2]))

    final_boxes = gs.Variable(name="detection_boxes_corner", dtype=np.float32)
    concat_boxes_node = gs.Node(
        op="Concat",
        name="concat_x1y1x2y2",
        attrs={"axis": 2},
        inputs=[x1, y1, x2, y2],
        outputs=[final_boxes]
    )
    graph.nodes.append(concat_boxes_node)

    # =========================================================================
    # Graft EfficientNMS_TRT Plugin Node
    # =========================================================================
    print(f"[*] Grafting 'EfficientNMS_TRT' plugin node (score_thresh={score_threshold}, iou_thresh={iou_threshold})...")
    
    # 4 Output Tensors produced by EfficientNMS_TRT:
    num_detections = gs.Variable(name="num_detections", dtype=np.int32)
    detection_boxes = gs.Variable(name="detection_boxes", dtype=np.float32)
    detection_scores = gs.Variable(name="detection_scores", dtype=np.float32)
    detection_classes = gs.Variable(name="detection_classes", dtype=np.int32)

    nms_attrs = {
        "plugin_version": "1",
        "score_threshold": float(score_threshold),
        "iou_threshold": float(iou_threshold),
        "max_output_boxes": int(max_output_boxes),
        "background_class": -1,         # -1 means all classes are foreground objects
        "score_activation": 0,          # 0: scores are already activated, 1: apply sigmoid inside plugin
        "box_coding": 0                 # 0: corner format [x1, y1, x2, y2]
    }

    nms_node = gs.Node(
        op="EfficientNMS_TRT",
        name="efficient_nms_trt_plugin",
        attrs=nms_attrs,
        inputs=[final_boxes, scores_slice_out],
        outputs=[num_detections, detection_boxes, detection_scores, detection_classes]
    )
    graph.nodes.append(nms_node)

    # Set new graph outputs and disconnect old outputs
    graph.outputs = [num_detections, detection_boxes, detection_scores, detection_classes]

    # Clean up orphan nodes, unreachable branches, and sort topology
    print("[*] Running dead code elimination and topological sort...")
    graph.cleanup().toposort()

    # Save modified ONNX model
    print(f"[+] Serializing modified ONNX graph to: {output_onnx}")
    onnx.save(gs.export_onnx(graph), output_onnx)
    print("[+] Graph surgery completed successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Graft EfficientNMS_TRT plugin onto YOLO ONNX model")
    parser.add_argument("--input", type=str, default="yolov8n_raw.onnx", help="Input ONNX file path")
    parser.add_argument("--output", type=str, default="yolov8n_efficient_nms.onnx", help="Output ONNX file path")
    parser.add_argument("--score-thresh", type=float, default=0.25, help="NMS confidence score threshold")
    parser.add_argument("--iou-thresh", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--max-boxes", type=int, default=300, help="Maximum number of output boxes per frame")
    parser.add_argument("--num-classes", type=int, default=80, help="Number of object classes (e.g. 80 for COCO)")

    args = parser.parse_args()
    perform_graph_surgery(
        input_onnx=args.input,
        output_onnx=args.output,
        score_threshold=args.score_thresh,
        iou_threshold=args.iou_thresh,
        max_output_boxes=args.max_boxes,
        num_classes=args.num_classes
    )
