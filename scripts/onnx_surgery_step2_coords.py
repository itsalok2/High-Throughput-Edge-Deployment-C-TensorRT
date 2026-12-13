from pathlib import Path
import onnx 
import onnx_graphsurgeon as gs 
import numpy as np 

'''
[raw_boxes_cxcywh: 1x8400x4]
       │
       ▼  Split (axis=2, num_outputs=4)
  ┌────┼────┬────┐
  ▼    ▼    ▼    ▼
 cx   cy    w    h   (four 1x8400x1 wires)
  │    │    │    │
  │    │    ▼    ▼
  │    │  Mul(0.5) Mul(0.5)  ◄── uses your gs.Constant(0.5)
  │    │    │    │
  │    │  half_w half_h
  ├────┼────┤    │
  ▼    ▼    ▼    ▼
 Sub  Sub  Add  Add   ──► x1 = cx - half_w,  y1 = cy - half_h (watch typo: your code had half_w!)
  │    │    │    │        x2 = cx + half_w,  y2 = cy + half_h
  └────┴────┴────┘
       │
       ▼  Concat (axis=2)
[detection_boxes_corner: 1x8400x4]  (now in [x1, y1, x2, y2] format)

'''
ONNX_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "onnx_files"
graph = gs.import_onnx(onnx.load(str(ONNX_DIR / "yolov8n_step1_sliced.onnx")))
box_slice_out, scores_slice_out = graph.outputs[0], graph.outputs[1]


cx = gs.Variable(name='box_cx', dtype=np.float32)
cy = gs.Variable(name="box_cy", dtype=np.float32)
w  = gs.Variable(name="box_w",  dtype=np.float32)
h  = gs.Variable(name="box_h",  dtype=np.float32)

graph.nodes.append(gs.Node(
    op = 'Split',
    name = 'split_cxcywh',
    attrs= {'axis':2, 'num_outputs':4},
    inputs=[box_slice_out],
    outputs=[cx,cy,w,h]
))

half = gs.Constant('const_half',values=np.array([0.5],dtype=np.float32))

half_w = gs.Variable(name='half_w',dtype=np.float32)
half_h = gs.Variable(name='half_h',dtype=np.float32)
graph.nodes.append(gs.Node(op = 'Mul',name='mul_half_w',inputs=[w,half],outputs=[half_w]))
graph.nodes.append(gs.Node(op = 'Mul',name='mul_half_h',inputs=[h,half],outputs=[half_h]))

x1 = gs.Variable(name="box_x1", dtype=np.float32)
y1 = gs.Variable(name="box_y1", dtype=np.float32)
x2 = gs.Variable(name="box_x2", dtype=np.float32)
y2 = gs.Variable(name="box_y2", dtype=np.float32)

graph.nodes.append(gs.Node(op='Sub', name='sub_x1', inputs=[cx, half_w], outputs=[x1]))
graph.nodes.append(gs.Node(op='Sub', name='sub_y1', inputs=[cy, half_h], outputs=[y1]))
graph.nodes.append(gs.Node(op="Add", name="add_x2", inputs=[cx, half_w], outputs=[x2]))
graph.nodes.append(gs.Node(op="Add", name="add_y2", inputs=[cy, half_h], outputs=[y2]))

final_boxes =gs.Variable(name='detection_boxes_corner',dtype=np.float32)
graph.nodes.append(gs.Node(
    op='Concat',
    name='concat_x1y1x2y2',
    attrs={'axis':2},
    inputs=[x1,y1,x2,y2],
    outputs=[final_boxes]
))

graph.outputs = [final_boxes,scores_slice_out]
graph.cleanup().toposort()
onnx.save(gs.export_onnx(graph), str(ONNX_DIR / "yolov8n_step2_coords.onnx"))
print("[+] Saved corner-box ONNX graph!")

  

  