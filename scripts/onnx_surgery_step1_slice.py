from pathlib import Path
import onnx 
import onnx_graphsurgeon as gs 
import numpy as np 

ONNX_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "onnx_files"
graph = gs.import_onnx(onnx.load(str(ONNX_DIR / "yolov8n_raw.onnx")))
raw_output = graph.outputs[0]
print("original output: ",raw_output.name, raw_output.shape)


num_classes = 80
current_tensor = raw_output 

if len(raw_output.shape) == 3 and raw_output.shape[1] == (4+num_classes):
    transposed_tensor = gs.Variable(
        name = 'yolo_transposed_output',
        dtype = raw_output.dtype
    )

    transpose_node = gs.Node(
        op = "Transpose",
        name = "yolo_output_transpose",
        attrs = {"perm": [0,2,1]},
        inputs = [raw_output],
        outputs = [transposed_tensor]
    )

    graph.nodes.append(transpose_node)
    current_tensor = transposed_tensor 

box_slice_out = gs.Variable(name = 'raw_boxes_cxcywh',dtype = np.float32)
slice_boxes_node = gs.Node(
    op = 'Slice',
    name = 'slice_boxes_node',
    inputs = [
        current_tensor,
        gs.Constant('starts_box',values=np.array([0],dtype=np.int64)),
        gs.Constant("ends_box", values=np.array([4], dtype=np.int64)),
        gs.Constant("axes_box", values=np.array([2], dtype=np.int64)),
        gs.Constant("steps_box", values=np.array([1], dtype=np.int64))
    ],
    outputs = [box_slice_out]
)

graph.nodes.append(slice_boxes_node)

scores_slice_out = gs.Variable(name = 'raw_scores',dtype=np.float32)
slice_scores_node = gs.Node(
    op = 'Slice',
    name = 'slice_scores_node',
    inputs = [
        current_tensor,
        gs.Constant('start_score',values = np.array([4],dtype=np.int64)),
        gs.Constant("ends_score", values=np.array([4 + num_classes], dtype=np.int64)),
        gs.Constant("axes_score", values=np.array([2], dtype=np.int64)),
        gs.Constant("steps_score", values=np.array([1], dtype=np.int64))
    ],
    outputs = [scores_slice_out]
)

graph.nodes.append(slice_scores_node)

graph.outputs = [box_slice_out,scores_slice_out]
graph.cleanup().toposort()  
onnx.save(gs.export_onnx(graph), str(ONNX_DIR / "yolov8n_step1_sliced.onnx"))
print("[+] Saved sliced ONNX graph!")

  