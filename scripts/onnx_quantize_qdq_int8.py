#!/usr/bin/env python3
"""Build a strongly-typed Q/DQ INT8 ONNX (+ EfficientNMS_TRT) for TensorRT 11+.

Matches the RTX 3050 mixed-precision design:
  - Calibration: MinMax over real `.cbgr` frames (`data/test_suite/calib_bgr/`)
  - Quantized (INT8 Q/DQ, symmetric QInt8, per-channel weights): Conv layers in /model.3/ .. /model.21/
  - Excluded (kept FP32): stem (/model.0/ .. /model.2/), Detect head (/model.22/), and grafted EfficientNMS_TRT
"""

import argparse
import struct
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnx_graphsurgeon as gs
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)

EXCLUDED_PREFIXES = ("/model.0/", "/model.1/", "/model.2/", "/model.22/")


def read_cbgr(path: Path) -> np.ndarray:
    data = path.read_bytes()
    w, h = struct.unpack_from("<ii", data, 0)
    return np.frombuffer(data, dtype=np.uint8, offset=8).reshape(h, w, 3)


def preprocess_letterbox_640(img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    scale = min(640.0 / w, 640.0 / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_l = int(round((640.0 - scale * w) * 0.5))
    pad_t = int(round((640.0 - scale * h) * 0.5))

    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[pad_t : pad_t + nh, pad_l : pad_l + nw] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) * (1.0 / 255.0)
    return np.ascontiguousarray(chw[None, ...])  # [1, 3, 640, 640]


class CbgrCalibrationReader(CalibrationDataReader):
    def __init__(self, calib_dir: Path, input_name: str, max_samples: int = 0):
        self.input_name = input_name
        files = sorted(calib_dir.glob("*.cbgr"))
        if not files:
            raise FileNotFoundError(f"No .cbgr files found in {calib_dir}. Run prepare_calib_set.py first.")
        self.files = files[:max_samples] if max_samples > 0 else files
        self._idx = 0

    def get_next(self):
        if self._idx >= len(self.files):
            return None
        path = self.files[self._idx]
        self._idx += 1
        if self._idx % 50 == 0 or self._idx == len(self.files):
            print(f"  [Calib] {self._idx} / {len(self.files)} frames processed")
        tensor = preprocess_letterbox_640(read_cbgr(path))
        return {self.input_name: tensor}

    def rewind(self):
        self._idx = 0


def collect_excluded_nodes(model_path: Path) -> tuple[list[str], int]:
    model = onnx.load(str(model_path))
    excluded = []
    quant_convs = 0
    for node in model.graph.node:
        if any(p in node.name for p in EXCLUDED_PREFIXES):
            excluded.append(node.name)
        elif node.op_type == "Conv":
            quant_convs += 1
    return excluded, quant_convs


def graft_efficient_nms(qdq_body_path: Path, out_onnx_path: Path, num_classes: int = 80) -> None:
    model_qdq = onnx.load(str(qdq_body_path))
    q_count = sum(1 for n in model_qdq.graph.node if n.op_type == "QuantizeLinear")
    dq_count = sum(1 for n in model_qdq.graph.node if n.op_type == "DequantizeLinear")
    print(f"[+] Q/DQ body nodes -> QuantizeLinear: {q_count}, DequantizeLinear: {dq_count}")

    graph = gs.import_onnx(model_qdq)
    raw_output = graph.outputs[0]
    print(f"[*] Grafting EfficientNMS_TRT onto '{raw_output.name}' (dtype={raw_output.dtype}, shape={raw_output.shape})")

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

    # Step 2: [cx, cy, w, h] -> [x1, y1, x2, y2]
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

    # Step 3: EfficientNMS_TRT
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
    print(f"[+] Saved strongly-typed Q/DQ INT8 ONNX to: {out_onnx_path}")


def main() -> None:
    onnx_dir = Path(__file__).resolve().parent.parent / "artifacts" / "onnx_files"
    ap = argparse.ArgumentParser(description="Quantize YOLOv8 raw ONNX to TRT-11 Q/DQ INT8 + EfficientNMS_TRT")
    ap.add_argument("--input", type=Path, default=onnx_dir / "yolov8n_raw.onnx")
    ap.add_argument("--calib-dir", type=Path, default=Path("data/test_suite/calib_bgr"))
    ap.add_argument("--output", type=Path, default=onnx_dir / "yolov8n_efficient_nms_qdq_int8.onnx")
    ap.add_argument("--max-samples", type=int, default=0, help="0 = use all .cbgr files")
    args = ap.parse_args()

    model = onnx.load(str(args.input))
    input_name = model.graph.input[0].name
    excluded_nodes, quant_convs = collect_excluded_nodes(args.input)
    print(f"[*] Input: {args.input} (input tensor='{input_name}')")
    print(f"[*] Quantizing {quant_convs} backbone/neck Conv nodes; excluding {len(excluded_nodes)} stem/head nodes")

    reader = CbgrCalibrationReader(args.calib_dir, input_name, max_samples=args.max_samples)

    with tempfile.TemporaryDirectory() as tmp:
        qdq_body = Path(tmp) / "yolov8n_qdq_body.onnx"
        print("[*] Running MinMax static Q/DQ calibration (symmetric QInt8, per-channel weights)...")
        quantize_static(
            model_input=str(args.input),
            model_output=str(qdq_body),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["Conv"],
            nodes_to_exclude=excluded_nodes,
            per_channel=True,
            calibrate_method=CalibrationMethod.MinMax,
            extra_options={
                "ActivationSymmetric": True,
                "WeightSymmetric": True,
                "QuantizeBias": False
            },
        )
        graft_efficient_nms(qdq_body, args.output)


if __name__ == "__main__":
    main()