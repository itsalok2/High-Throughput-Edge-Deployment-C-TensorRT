# Phase 2: Multi-Camera Tracking (MOT), Re-ID & Video Analytics
## Step-by-Step Learning Plan (Weeks 5–8)

This plan splits Phase 2 into **31 steps you can do one at a time (Step 0 → Step 30)**. Each step builds on the previous ones and on what you already finished in Phase 1.

Every step follows the same format as the Phase 1 plan (**Topic → Objective → Necessity → How It Connects → Utility → Target File**) and adds three more fields so later steps go smoothly:
* **Track / Time:** which track it belongs to (A = Systems, B = Math/Models, W = Weekend Integration) and roughly how many hours it takes.
* **Small Details & Gotchas:** the easy-to-miss details that cause most of the debugging time later.
* **Done When:** a concrete checkpoint. Don't start the next step until it passes.

> **Phase 2 Goal (from the curriculum):** Run 4–8 RTSP feeds at once on the local 6 GB GPU, keep object IDs stable through occlusion, and re-identify people/vehicles as they move between cameras that don't overlap.
> **Stretch goal (Path A from our discussion):** 10 × 1080p @ 120 FPS using H.265 sub-streams, `batch=10`, `interval=3`, and Kalman prediction on the skipped frames.

---

## Part I — Orientation (Read First)

### I.1 What You Already Have From Phase 1 (Reused in Phase 2)

| Phase 1 Asset | File | Reused in Phase 2 As |
| :--- | :--- | :--- |
| `CUDA_CHECK` macro | `include/common/error_handling.hpp` | Every new `.cu`/`.cpp` file |
| Pinned / device RAII buffers | `include/memory/*.hpp` | Re-ID crop batches and embedding buffers |
| Fused letterbox + normalize kernel | `src/preprocess/cuda_preprocess.cu` | Template for the **NV12 → RGB** kernel and the **batched ROI crop** kernel (Re-ID) |
| `NormParams` (mean/std already supported) | `include/preprocess/cuda_preprocess.cuh` | OSNet needs ImageNet mean/std rather than plain `/255` |
| `TensorRTEngine` (dynamic batch profiles) | `include/engine/trt_engine.hpp` | Detector at `batch=4..10` and the Re-ID engine at a dynamic crop batch |
| `EfficientNMS_TRT` ONNX | `scripts/onnx_surgery_efficient_nms.py` | Detector for DeepStream (needs a **custom bbox parser**, Step 3) |
| NVDEC H.265 measurements (`442 FPS` 4K on RTX 3050) | `artifacts/docs/phase_completion/*.md` | Capacity math for the multi-stream design |

### I.2 Target Architecture at the End of Phase 2

```mermaid
flowchart LR
    subgraph CAMS["Camera Farm (mediamtx RTSP)"]
        C1["cam1 H.265 1080p"]
        C2["cam2"]
        CN["camN"]
    end
    C1 --> DEC["nvurisrcbin / nvv4l2decoder (NVDEC, zero-copy NVMM)"]
    C2 --> DEC
    CN --> DEC
    DEC --> MUX["nvstreammux batch=N"]
    MUX --> PGIE["nvinfer PGIE YOLOv8n + EfficientNMS (interval=3)"]
    PGIE --> PROBE["C++ Probe: per-camera BoT-SORT (Eigen KF + lapjv + CMC)"]
    PROBE --> SGIE["nvinfer SGIE OSNet Re-ID (512-D embeddings)"]
    SGIE --> GID["Global ID Manager (FAISS / cosine gallery + spatio-temporal rules)"]
    GID --> EVT["Event Engine: zones, lines, dwell, KDE heatmap"]
    EVT --> WS["JSON over WebSocket / Kafka"]
    GID --> OSD["nvmultistreamtiler + nvdsosd"]
    OSD --> ENC["nvv4l2h264enc (NVENC)"]
    ENC --> OUT["RTSP out via mediamtx"]
```

### I.3 Weekly Rhythm (15 h/week, same 40/40/20 split as Phase 1)

| Week | Track A — Systems (6 h) | Track B — Math & Models (6 h) | Weekend Integration (3 h) |
| :--- | :--- | :--- | :--- |
| **Step 0 (bridge, ~4 h)** | Phase 1 fixes + environment setup | — | — |
| **Week 5** | Steps 1–4: Codecs, camera farm, GStreamer, DeepStream, `NvDsBatchMeta` | Steps 5–7: Kalman filter math, Eigen implementation, Mahalanobis gating | Step 8: Kalman-predicted boxes on skipped frames (`interval=3`) |
| **Week 6** | Steps 9, 11: `lapjv` assignment, MOT17 evaluation harness | Steps 10, 12, 13: ByteTrack lifecycle, CMC, BoT-SORT | Step 14: BoT-SORT running live in the DeepStream probe |
| **Week 7** | Steps 17, 19: Re-ID TRT engine + crop kernel, FAISS gallery | Steps 15, 16, 18: Metric learning, OSNet training/export, appearance fusion | Steps 20–21: Global ID manager + Cam1 → Cam2 hand-off demo |
| **Week 8** | Steps 25, 26: JSON event streaming, annotated RTSP output | Steps 22–24: Geometry, event engine, KDE heatmaps | Step 27: Full system integration |
| **Wrap-up** | Steps 28–29: Profiling, scaling, robustness, Docker | — | Step 30: Portfolio deliverable |

### I.4 Proposed Directory Layout (Same Repo, New Modules)

```text
include/
  video/        ds_pipeline.hpp, ds_meta_utils.hpp, fps_meter.hpp
  tracking/     box_utils.hpp, kalman_filter.hpp, lapjv.hpp, strack.hpp,
                byte_tracker.hpp, gmc.hpp, bot_sort.hpp
  reid/         embedding_bank.hpp, gallery.hpp, global_id_manager.hpp
  analytics/    geometry.hpp, event_engine.hpp, heatmap.hpp
  io/           event_publisher.hpp, json_schema.hpp
src/            (matching .cpp / .cu files, plus src/deepstream/nvdsparsebbox_efficient_nms.cpp)
apps/           multicam_app.cpp, mot_eval_runner.cpp
configs/        deepstream/*.txt, mediamtx.yml, zones/cam*.json, tracker.yaml
scripts/        camera_farm/, reid/, eval/
tests/          test_kalman.cpp, test_lapjv.cpp, test_geometry.cpp, ...
docker/         Dockerfile.deepstream
```

### I.5 Five Rules for All of Phase 2

1. **One box format per boundary.** Bugs happen when formats get mixed. The formats are: `xyxy` (NMS output, IoU), `tlwh` (MOT files, DeepStream `rect_params`), `xyah` (DeepSORT/ByteTrack Kalman), and `xywh`-center (BoT-SORT Kalman). Convert only in `box_utils.hpp`.
2. **Never block a GStreamer streaming thread.** Pad probes may run the tracker (< 1 ms). Networking, disk I/O, and JSON serialization go to a worker thread through a bounded queue.
3. **Use media time, not wall-clock time.** Use buffer PTS / NTP timestamps for dwell time and cross-camera timing, and `std::chrono::steady_clock` for benchmarks (Phase 1 lesson: `high_resolution_clock` jumped backwards on WSL2).
4. **Keep the algorithm separate from the I/O.** Build every tracker piece against an offline harness (image folders + MOT17) first, then plug it into the live pipeline.
5. **Measure every stage.** Each step ends with a number: ms per frame, FPS per stream, HOTA/IDF1, Rank-1/mAP, or NVDEC/NVENC %.

---

## Part II — The Steps

---

### Step 0: Phase 1 Carry-Over Fixes & Phase 2 Environment
* **Track / Time:** Bridge • ~4 h
* **Topic Name:** Preparing the Phase 1 Engine for Multi-Camera Tracking + Installing the Phase 2 Toolchain
* **Objective:** Make six small changes to Phase 1 artifacts that tracking needs, and install DeepStream (in Docker), Eigen, OpenCV, GStreamer dev headers, and the RTSP tooling.
* **Its Necessity:** Several Phase 1 defaults quietly break tracking. The worst one: `score_threshold=0.25` in `EfficientNMS_TRT` **deletes the 0.1–0.25 confidence boxes that ByteTrack's second association stage depends on** to recover occluded objects.
* **How It Connects Further:** Every later step assumes these fixes are in place.
* **Its Utility:** Prevents days of debugging why IDs switch during occlusion.
* **Carry-over fixes (do all six):**
  1. **Re-graft NMS with `score_threshold: 0.1`** in `scripts/onnx_surgery_efficient_nms.py`, and save it as a **new** file (`yolov8n_efficient_nms_t010.onnx`) so the Phase 1 benchmarks stay reproducible. Also delete the duplicate `num_detections` line (line 10).
  2. **Raise `max_batch` from `4` → `16`** (and `opt_batch` = number of cameras) in `EngineBuildConfig` (`include/engine/trt_engine.hpp`). The `batch=10` engine must exist before scaling.
  3. **Real INT8 calibration data.** Phase 1's calibrator ran on zeros. Point it at 300–500 real frames from your own camera footage before using INT8 in multi-camera runs (otherwise FP16 only).
  4. **NV12 input kernel.** NVDEC outputs **NV12** (Y plane + interleaved UV plane at half resolution), not BGR. Add `launch_fused_preprocess_nv12_kernel(...)` that takes **`pitch`** (row stride in bytes, which is ≠ width on NVDEC surfaces).
  5. **Pick one context strategy.** Either one `IExecutionContext` per pipeline slot, or a single *batched* context. Never share one context across concurrent streams (Phase 1 Bug 2).
  6. **Make class filtering configurable** (COCO `0`=person, `2`=car, `3`=motorcycle, `5`=bus, `7`=truck).
* **Environment setup (Debian 13 host):**
  ```bash
  # Host libraries for tracker/analytics code that runs outside the container
  sudo apt install -y libeigen3-dev libopencv-dev nlohmann-json3-dev libgtest-dev libboost-dev \
       gstreamer1.0-tools libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
       libgstreamer-plugins-bad1.0-dev libgstrtspserver-1.0-dev gstreamer1.0-rtsp
  # GPU access for Docker (NVIDIA Container Toolkit, from NVIDIA's apt repo), then:
  sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
  docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi   # must print your RTX 3050
  ```
* **Small Details & Gotchas:**
  * **DeepStream doesn't support Debian 13 on the host.** It ships for Ubuntu (22.04 for DS 7.0/7.1, 24.04 for DS 8.x), so run it in **NVIDIA's NGC container**. The host only needs the NVIDIA driver and the NVIDIA Container Toolkit (`nvidia-ctk` is not installed yet on this machine).
  * **Match the DeepStream version to your driver (`550.163.01`).** DS 7.0 (CUDA 12.2, TRT 8.6) works on the 535+ driver branch. DS 7.1 and newer need driver ≥ 560. GeForce cards can't use the CUDA forward-compat package, so either use **DS 7.0** (`nvcr.io/nvidia/deepstream:7.0-gc-triton-devel`, the `devel` image has headers for compiling custom libs) or upgrade the driver first. Always check NVIDIA's DeepStream compatibility table before pulling.
  * **TensorRT engines don't transfer between versions.** Engines built on the host with TRT 10.7 **won't load** inside a TRT 8.6 container. Keep them separate (`artifacts/ds_engines/`) and let `nvinfer` build its own engine from the ONNX file the first time it runs.
  * Your Phase 1 C++ code compiles against TRT 8.6 too: `enqueueV3`, `setTensorAddress`, and `setMemoryPoolLimit` exist since TRT 8.5, and your `#if NV_TENSORRT_MAJOR < 11` guards take the TRT 10 path.
  * ONNX opset 17 (your `export_yolo_onnx.py` setting) is supported by TRT 8.6. Use the **FP32-weights** ONNX in DeepStream and set `network-mode=2` for FP16. Don't use the TRT 11 strongly-typed FP16 ONNX there.
  * `libgstnvcodec.so` (from `gst-plugins-bad`) is already on the host. It provides `nvh264dec`/`nvh265dec` with CUDA memory output, which is the non-DeepStream fallback path (Step 4b).
* **Done When:** `nvidia-smi` works inside the DeepStream container, `deepstream-app --version-all` prints versions, and the re-grafted ONNX file shows `score_threshold=0.1` in Netron.
* **Target Files:** `scripts/onnx_surgery_efficient_nms.py`, `include/engine/trt_engine.hpp`, `src/preprocess/cuda_preprocess.cu`, `docker/Dockerfile.deepstream`

---

## WEEK 5 — GStreamer / DeepStream vs. State Estimation (Kalman Filters)

---

### Step 1: Video Streaming Fundamentals & Building a Synthetic Camera Farm
* **Track / Time:** A • ~2 h
* **Topic Name:** H.264/H.265 Bitstreams, GOP Structure, RTSP/RTP, NV12 Memory, PTS/DTS + a Local RTSP Camera Farm
* **Objective:** Learn what actually travels over the network from an IP camera, then simulate 4–10 cameras on localhost with **mediamtx** + **ffmpeg**.
* **Its Necessity:** You have video files but no IP cameras. You need repeatable, controllable RTSP streams (codec, FPS, resolution, GOP) to develop and benchmark against.
* **How It Connects Further:** Every pipeline from Step 3 to Step 30 reads from these RTSP URLs. Later you only change the URL to a real camera.
* **Its Utility:** Real client cameras (Hikvision, Dahua, Axis) speak the same RTSP/RTP H.264/H.265 protocol, so code tested here works in the field.
* **Concepts to learn (in order):**
  * **NAL units, SPS/PPS/VPS:** H.265 sends VPS+SPS+PPS headers. The decoder can't start until it gets them plus a keyframe.
  * **GOP (I/P/B frames):** I-frame = keyframe. **Keyframe interval** (`-g`) sets how long a new viewer or a reconnect waits for a picture. Use `-g = fps` (1 keyframe per second).
  * **B-frames add latency and reorder frames (PTS ≠ DTS).** Use `-bf 0` for live analytics.
  * **RTSP** (control: DESCRIBE/SETUP/PLAY) → **SDP** (stream description) → **RTP** (media packets) + **RTCP** (timing reports, NTP sync).
  * **NV12 layout:** a `W×H` Y plane, then a `W×H/2` interleaved UV plane = **1.5 bytes/pixel** (1080p NV12 = 3.11 MB, vs. 6.22 MB BGR).
* **Commands:**
  ```bash
  # 1. RTSP server
  docker run -d --name mediamtx --network host bluenviron/mediamtx:latest
  # 2. Prepare 1080p H.265 "camera" files once (NVENC, 1 keyframe/sec, no B-frames)
  ffmpeg -y -hwaccel cuda -hwaccel_output_format cuda -i data/4k_120fps_30s.mp4 \
    -vf scale_cuda=1920:1080 -c:v hevc_nvenc -preset p4 -tune ll -g 120 -bf 0 \
    -b:v 8M data/cams/cam_1080p120_hevc.mp4
  # 3. Push it as a live camera in a loop (-re = real-time pace, -c copy = no re-encode)
  ffmpeg -re -stream_loop -1 -i data/cams/cam_1080p120_hevc.mp4 -c copy \
    -f rtsp -rtsp_transport tcp rtsp://localhost:8554/cam1
  ```
* **Small Details & Gotchas:**
  * **Without `-re`, ffmpeg floods the server** as fast as the disk allows, and your FPS numbers become meaningless.
  * **Don't push the same clip to all cameras for Re-ID tests.** Identical frames in every camera make cross-camera matching trivially "perfect". Use different clips, or at least different `-ss` start offsets.
  * Use `-rtsp_transport tcp` on localhost at high bitrates. UDP drops packets → grey/smeared frames → fake "detector errors".
  * Simulate **dual-stream cameras** (Path A) by pushing two paths per camera: `/cam1_main` (4K) and `/cam1_sub` (1080p).
  * Verify each stream with `ffprobe -rtsp_transport tcp rtsp://localhost:8554/cam1` (check codec, fps, resolution).
  * A one-shot script (`start_cameras.sh N CODEC FPS`) saves many hours later.
* **Done When:** `ffplay rtsp://localhost:8554/cam1` through `cam4` all play smoothly, and the 1080p H.265 NVDEC rate is measured: `ffmpeg -hwaccel cuda -hwaccel_output_format cuda -c:v hevc_cuvid -i data/cams/cam_1080p120_hevc.mp4 -f null -`. Record the FPS. This checks the ~1,600 FPS estimate from Phase 1.
* **Target Files:** `scripts/camera_farm/prepare_clips.sh`, `scripts/camera_farm/start_cameras.sh`, `configs/mediamtx.yml`

---

### Step 2: GStreamer Core Concepts & Command-Line Prototyping
* **Track / Time:** A • ~1.5 h
* **Topic Name:** Elements, Pads, Caps, Bins, Bus, States, Queues/Threads, and Memory Types (`memory:NVMM`, `memory:CUDAMemory`)
* **Objective:** Understand GStreamer's dataflow model well enough to read and write any DeepStream pipeline. Prototype everything with `gst-launch-1.0` before writing C++.
* **Its Necessity:** DeepStream *is* GStreamer plus NVIDIA plugins. Its errors (`not-negotiated`, `internal data stream error`) only make sense once you understand caps negotiation and pad linking.
* **How It Connects Further:** Step 3 (DeepStream config) and Step 4 (C++ app) build these same pipelines.
* **Its Utility:** You can debug any GStreamer/DeepStream pipeline a client hands you.
* **Concepts to learn:**
  * **Element** (decoder, muxer), **pad** (src/sink endpoints), **caps** (format agreement, e.g. `video/x-raw(memory:NVMM),format=NV12`), **bin** (container of elements), **bus** (error/EOS messages to your app), **states** (`NULL → READY → PAUSED → PLAYING`).
  * **`queue` elements create thread boundaries.** Without them, one slow element stalls the whole chain.
  * **Dynamic pads:** `rtspsrc`/`uridecodebin` create pads only once the stream is known. In C++ you link them in a `pad-added` callback.
* **Prototype commands (host, using `nvcodec`):**
  ```bash
  gst-launch-1.0 -e rtspsrc location=rtsp://localhost:8554/cam1 protocols=tcp latency=200 ! \
    rtph265depay ! h265parse ! nvh265dec ! fpsdisplaysink video-sink=fakesink text-overlay=false sync=false -v
  ```
* **Small Details & Gotchas:**
  * `sync=false` on the sink is **required for benchmarking**. Otherwise the sink paces playback to the clock and you measure the camera FPS, not your pipeline.
  * `GST_DEBUG=3` (warnings) or `GST_DEBUG=*:3,nvinfer:5` for targeted logs. `GST_DEBUG_DUMP_DOT_DIR=/tmp/dots` + `dot -Tpng` draws the negotiated pipeline graph, which is very useful.
  * `-e` sends EOS on Ctrl+C so MP4 files finalize properly (otherwise you get an unplayable file without a `moov` atom).
  * `rtspsrc latency` is the jitter buffer in ms. Lower means less delay but more risk of stutter. 100–300 ms is typical for analytics.
* **Done When:** You can print the negotiated caps between every element (`-v`) and explain each field.
* **Target File:** `docs/notes/gstreamer_prototypes.md` (your own command notebook)

---

### Step 3: DeepStream Container, First Multi-Stream Pipeline & Custom EfficientNMS Parser
* **Track / Time:** A • ~1.5 h (+ build time)
* **Topic Name:** `nvurisrcbin → nvstreammux → nvinfer → nvdsosd`, `deepstream-app` configs, and a Custom Bounding-Box Parser for `EfficientNMS_TRT` Outputs
* **Objective:** Run your Phase 1 YOLOv8n + EfficientNMS ONNX inside DeepStream on 4 RTSP streams, and write the small C++ `.so` parser that turns the 4 NMS output tensors into DeepStream objects.
* **Its Necessity:** `nvinfer` only understands a few standard detector output formats. Your grafted outputs (`num_detections`, `detection_boxes`, `detection_scores`, `detection_classes`) need a custom parse function, or `nvinfer` reports zero objects.
* **How It Connects Further:** This PGIE (primary inference engine) produces the detections your tracker uses from Step 8 onward.
* **Its Utility:** Plugging a custom-surgery model into DeepStream is a common paid task on its own.
* **PGIE config essentials (`configs/deepstream/pgie_yolov8n.txt`):**
  ```ini
  [property]
  gpu-id=0
  onnx-file=/workspace/artifacts/onnx_files/yolov8n_efficient_nms_t010.onnx
  model-engine-file=/workspace/artifacts/ds_engines/yolov8n_b4_fp16.engine
  batch-size=4                  # = number of sources (= nvstreammux batch-size)
  network-mode=2                # 0=FP32, 1=INT8, 2=FP16
  num-detected-classes=80
  gie-unique-id=1
  process-mode=1                # 1=primary (full frame)
  network-type=0                # detector
  cluster-mode=4                # 4 = no clustering (NMS already in the engine!)
  maintain-aspect-ratio=1       # letterbox like your Phase 1 kernel
  symmetric-padding=1           # center the image (YOLO letterbox), not top-left
  net-scale-factor=0.0039215697906911373   # 1/255
  model-color-format=0          # 0=RGB
  interval=0                    # set to 3 in Step 8 (Path A)
  parse-bbox-func-name=NvDsInferParseEfficientNMS
  custom-lib-path=/workspace/build_ds/libnvds_efficient_nms_parser.so
  [class-attrs-all]
  pre-cluster-threshold=0.1     # keep low boxes for ByteTrack
  ```
* **Parser signature (`src/deepstream/nvdsparsebbox_efficient_nms.cpp`):**
  ```cpp
  extern "C" bool NvDsInferParseEfficientNMS(
      std::vector<NvDsInferLayerInfo> const& outputLayersInfo,
      NvDsInferNetworkInfo const& networkInfo,
      NvDsInferParseDetectionParams const& detectionParams,
      std::vector<NvDsInferObjectDetectionInfo>& objectList);
  CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseEfficientNMS);
  ```
* **Small Details & Gotchas:**
  * **Look up output layers by `layerName`, not by index.** Output order isn't guaranteed to match ONNX order.
  * `NvDsInferObjectDetectionInfo` wants `left, top, width, height` (**tlwh**) in **network input coordinates (640×640)**. Your NMS gives **xyxy**, so convert. `nvinfer` then maps boxes back to frame coordinates and removes the letterbox padding.
  * Clamp boxes to `[0, 640]` and drop boxes with `width <= 0` or `height <= 0`. Degenerate boxes crash downstream OSD and trackers.
  * `nvstreammux` (legacy) **scales every source to its `width`/`height`**. Set it to `1920×1080` so 1080p sources aren't rescaled. Set `batched-push-timeout` in **microseconds** ≈ `1e6 / fps` (33333 for 30 FPS, 8333 for 120 FPS) and `live-source=1` for RTSP.
  * DeepStream's letterbox pads with **black (0)**, while your Phase 1 kernel used **gray 114**. It's a small accuracy difference, but expect slightly different boxes between the two pipelines.
  * The first run builds the engine (1–3 min). Later runs load `model-engine-file`. Delete it whenever the ONNX changes, or you'll load a stale engine silently.
  * The `nvinfer` engine's max batch must be ≥ `batch-size`. Your ONNX has a dynamic batch dimension (exported with `--dynamic`), so `nvinfer` builds a profile up to `batch-size`.
* **Done When:** `deepstream-app -c configs/deepstream/app_4cam.txt` shows a 2×2 tiled view (or writes an MP4) with correct boxes on all 4 cameras, plus per-stream FPS printed (`[tests] perf-measurement` / `enable-perf-measurement=1`).
* **Target Files:** `configs/deepstream/app_4cam.txt`, `configs/deepstream/pgie_yolov8n.txt`, `src/deepstream/nvdsparsebbox_efficient_nms.cpp`, `docker/Dockerfile.deepstream`

---

### Step 4: Programmatic C++ DeepStream App & Reading `NvDsBatchMeta`
* **Track / Time:** A • ~1.5 h
* **Topic Name:** Building the Pipeline in C++ (`gst_element_factory_make`, `pad-added`, Bus Watch) + Batched Metadata Traversal in a Pad Probe
* **Objective:** Replace `deepstream-app` with your own C++ executable that builds the pipeline, attaches a **pad probe on the PGIE src pad**, and walks the batch → frame → object metadata.
* **Its Necessity:** Your own tracker, Re-ID, and analytics logic must run inside the pipeline. `deepstream-app` configs can't host custom C++ logic. Probes can.
* **How It Connects Further:** This probe is where BoT-SORT (Step 14), Re-ID lookups (Step 18), and the event engine (Step 27) run.
* **Its Utility:** Production DeepStream apps are almost always custom C++ (or Python bindings), not configs.
* **Core traversal pattern:**
  ```cpp
  static GstPadProbeReturn pgie_src_probe(GstPad*, GstPadProbeInfo* info, gpointer user) {
    auto* batch = gst_buffer_get_nvds_batch_meta(GST_PAD_PROBE_INFO_BUFFER(info));
    for (NvDsMetaList* lf = batch->frame_meta_list; lf; lf = lf->next) {
      auto* fm = static_cast<NvDsFrameMeta*>(lf->data);
      // fm->source_id (which camera), fm->frame_num, fm->buf_pts (ns), fm->ntp_timestamp,
      // fm->bInferDone (did PGIE actually run on this frame? -> false on interval-skipped frames)
      for (NvDsMetaList* lo = fm->obj_meta_list; lo; lo = lo->next) {
        auto* om = static_cast<NvDsObjectMeta*>(lo->data);
        // om->rect_params.{left,top,width,height} (tlwh, mux resolution), om->confidence, om->class_id
      }
    }
    return GST_PAD_PROBE_OK;
  }
  ```
* **Small Details & Gotchas:**
  * **`fm->source_id` comes from the mux sink pad index** (`sink_0`, `sink_1`, ...). Keep a `source_id → camera_name` map. Don't assume RTSP URL order.
  * **`fm->bInferDone`** is how you tell inferred frames from skipped frames once `interval>0` (Step 8).
  * Metadata pointers are **valid only inside the probe**. Copy what you need into your own structs and never store `NvDsObjectMeta*`.
  * Add objects with `nvds_acquire_obj_meta_from_pool()` + `nvds_add_obj_meta_to_frame()`. Text for OSD must be **`g_strdup`'d** (DeepStream frees it, so a stack string means a crash).
  * Handle `GST_MESSAGE_ERROR` and `GST_MESSAGE_EOS` on the bus, and **per-stream EOS** (`GST_NVEVENT_STREAM_EOS`) so one dead camera doesn't stop the app.
  * Write a per-source FPS meter (`fps_meter.hpp`, sliding window of PTS). You'll use it in every benchmark.
* **Optional Step 4b (deeper learning, non-DeepStream path on the Debian host):** `rtspsrc ! rtph265depay ! h265parse ! nvh265dec ! "video/x-raw(memory:CUDAMemory),format=NV12" ! appsink`. Take the CUDA device pointer from `GstCudaMemory` and feed your Step 0 NV12 kernel and Phase 1 engine directly. Check that GStreamer's CUDA context is the device's **primary context**, so pointers are valid in your runtime-API code.
* **Done When:** Your C++ app prints `cam_id, frame_num, pts_ms, num_objects` for 4 streams with stable per-stream FPS, and survives killing one camera's ffmpeg process.
* **Target Files:** `apps/multicam_app.cpp`, `include/video/ds_pipeline.hpp`, `include/video/ds_meta_utils.hpp`, `include/video/fps_meter.hpp`

---

### Step 5: State Estimation Theory — The Kalman Filter From First Principles
* **Track / Time:** B • ~2 h (paper + pen)
* **Topic Name:** Gaussian Belief, Predict/Update Cycle, Constant-Velocity Motion Model, and Designing the 8-D State
* **Objective:** Derive the linear Kalman filter and understand every matrix ($F, H, Q, R, P, K$) before writing code.
* **Its Necessity:** Detectors are noisy and miss frames. With `interval=3` they only run on 1 in 4 frames. The Kalman filter predicts where each object is between detections and smooths jitter.
* **How It Connects Further:** It's the core motion model of SORT, DeepSORT, ByteTrack, and BoT-SORT, and the reason Path A can skip 3 of every 4 frames.
* **Its Utility:** You'll be able to explain and tune trackers instead of copying magic numbers.
* **Equations to derive and memorize:**
  * **Predict:** $\hat{x}^- = F\hat{x}$, $\quad P^- = F P F^\top + Q$
  * **Update:** $y = z - H\hat{x}^-$, $\quad S = H P^- H^\top + R$, $\quad K = P^- H^\top S^{-1}$
  * $\hat{x} = \hat{x}^- + K y$, $\quad P = (I - K H) P^-$
  * **Constant velocity, $dt = 1$ frame:** $F = \begin{bmatrix} I_4 & dt\,I_4 \\ 0 & I_4 \end{bmatrix}$, $\quad H = \begin{bmatrix} I_4 & 0 \end{bmatrix}$
* **Two state designs (know both):**
  * **DeepSORT / ByteTrack:** $[u, v, \gamma, h, \dot u, \dot v, \dot\gamma, \dot h]$, where $(u, v)$ = box center, $\gamma = w/h$ (aspect ratio), and $h$ = height.
  * **BoT-SORT:** $[x_c, y_c, w, h, \dot x_c, \dot y_c, \dot w, \dot h]$. It estimates **width directly** instead of aspect ratio, which gives tighter boxes. The curriculum text lists the DeepSORT form, but your BoT-SORT uses this one.
* **Noise design (scale-aware, per DeepSORT / BoT-SORT):** $\sigma_{pos} = 1/20$ and $\sigma_{vel} = 1/160$ are *relative* standard deviations multiplied by box height (or width/height for BoT-SORT). Big, close objects get bigger pixel uncertainty than small, far ones.
  * Initial $P$ (xyah): $\text{diag}([2\sigma_p h,\ 2\sigma_p h,\ 10^{-2},\ 2\sigma_p h,\ 10\sigma_v h,\ 10\sigma_v h,\ 10^{-5},\ 10\sigma_v h])^2$
  * $Q$ (xyah): $\text{diag}([\sigma_p h,\ \sigma_p h,\ 10^{-2},\ \sigma_p h,\ \sigma_v h,\ \sigma_v h,\ 10^{-5},\ \sigma_v h])^2$
  * $R$ (xyah): $\text{diag}([\sigma_p h,\ \sigma_p h,\ 10^{-1},\ \sigma_p h])^2$
* **Small Details & Gotchas:**
  * **These defaults were tuned around ~30 FPS video (MOT17).** At 120 FPS, motion per frame is ~4× smaller, so process noise per step should be smaller too. Expect to retune $\sigma$ values per camera FPS.
  * The *covariance* $P$ grows during skipped frames (each predict adds $Q$). That's correct: uncertainty should grow when there's no measurement, and it automatically widens the gating region (Step 7).
  * Exercise: by hand, run 3 predicts + 1 update on a 1-D constant-velocity example and check that $K$ shrinks as $P$ shrinks.
* **Done When:** You can derive $K$ without notes and explain why $\gamma$ gets tiny noise ($10^{-2}$, $10^{-5}$) compared to position.
* **Target File:** `docs/notes/kalman_derivation.md` (handwritten-notes scan or Markdown)

---

### Step 6: Implementing the 8-D Kalman Filter in C++ with Eigen
* **Track / Time:** B • ~2 h
* **Topic Name:** Fixed-Size Eigen Matrices, Cholesky (LLT) Solves, Multi-Step Prediction, and Box Format Conversions
* **Objective:** Implement `KalmanFilterXYAH` and `KalmanFilterXYWH` (`initiate`, `predict`, `multi_predict`, `update`, `project`) with zero heap allocations, plus `box_utils.hpp` converters.
* **Its Necessity:** The filter runs once per track per frame per camera: `50 tracks × 10 cams × 120 FPS = 60,000` predicts/sec. It has to be allocation-free and numerically stable.
* **How It Connects Further:** Used by `STrack` (Step 10), gating (Step 7), and CMC warping (Step 12).
* **Its Utility:** A production-quality tracker core that's measurably faster than the Python versions.
* **Small Details & Gotchas:**
  * Use **`Eigen::Matrix<float, 8, 8>`, `Matrix<float, 8, 1>`, `Matrix<float, 4, 4>`** (fixed size: stack allocated, SIMD-unrolled). Avoid `MatrixXf` in the hot path.
  * **Never call `.inverse()` on $S$.** Compute $K$ via Cholesky: `K = S.llt().solve(H * P).transpose()` ($S$ is symmetric positive-definite). It's faster and more stable.
  * Re-symmetrize after updates if you see drift: `P = 0.5f * (P + P.transpose())`.
  * **With C++17/20 you do *not* need `EIGEN_MAKE_ALIGNED_OPERATOR_NEW`** or aligned allocators for `std::vector<Track>`. Over-aligned `new` is standard now. Don't follow old StackOverflow answers on this.
  * **Path A rule:** call `predict()` **every frame** (including skipped ones), and `update()` **only when `bInferDone == true`** and the track got matched.
  * `box_utils.hpp`: `xyxy↔tlwh↔xyah↔xywh_center`. Write a round-trip unit test for every pair (`x → y → x` within `1e-5`).
  * Compile tests with `-fsanitize=address,undefined` (CPU-only code, so ASan works fine here).
* **Reference parity test:** Run the Ultralytics / BoT-SORT Python `KalmanFilterXYAH` on the same 20-step input sequence, dump the means and covariances to JSON, and assert your C++ output matches within `1e-4`. (Read reference repos to *learn*. Check licenses before copying code into client work. Ultralytics is AGPL-3.0.)
* **Done When:** GoogleTest passes the parity and round-trip tests, and a micro-benchmark shows `predict+update` < **1 µs** per track.
* **Target Files:** `include/tracking/box_utils.hpp`, `include/tracking/kalman_filter.hpp`, `src/tracking/kalman_filter.cpp`, `tests/test_kalman.cpp`

---

### Step 7: Mahalanobis Distance & Chi-Square Gating
* **Track / Time:** B • ~1.5 h
* **Topic Name:** Uncertainty-Aware Distance, Chi-Square Distribution, and Gating Infeasible Matches
* **Objective:** Implement `gating_distance(mean, cov, measurements, only_position)` using a triangular solve, and gate cost matrices with the 95% chi-square thresholds.
* **Its Necessity:** IoU alone can't reject a match 300 px away from where the filter is confident the object should be. Gating rules out physically impossible assignments before Hungarian matching.
* **How It Connects Further:** It's applied to cost matrices in ByteTrack/BoT-SORT (Steps 10, 13) and to Re-ID fusion (Step 18).
* **Its Utility:** Fewer ID switches in crowded scenes.
* **Math:** $d^2 = y^\top S^{-1} y$. Compute it as $L = \text{chol}(S)$, solve $L z = y$, then $d^2 = z^\top z$.
* **Chi-square 95% table (degrees of freedom → threshold):** 1: `3.8415`, 2: `5.9915`, 3: `7.8147`, **4: `9.4877`** (full box), 5: `11.070`, 6: `12.592`, 7: `14.067`, 8: `15.507`, 9: `16.919`
* **Small Details & Gotchas:**
  * `only_position=true` → use 2 DOF (`5.9915`), comparing only the center $(u, v)$.
  * Set gated entries to a **large finite value** (`1e5`), **not `INFINITY`**. Infinite values break LAP solvers (NaNs from `inf - inf`).
  * Because $P$ grows on skipped frames, gates automatically widen in Path A, which is correct.
* **Done When:** A unit test shows a detection 3σ away passes and one 5σ away is gated, for both 2 and 4 DOF.
* **Target Files:** `include/tracking/kalman_filter.hpp` (add `gating_distance`), `tests/test_kalman.cpp`

---

### Step 8 (Weekend): Kalman-Predicted Boxes on Skipped Frames — The Path A Preview
* **Track / Time:** W • ~3 h
* **Topic Name:** `interval=3` Inference Stride + Per-Frame Kalman Prediction Inside the DeepStream Probe
* **Objective:** Set `interval=3` in the PGIE. In the probe, keep a simple per-camera list of Kalman tracks (greedy IoU matching for now; real matching comes in Week 6) and **inject predicted boxes as `NvDsObjectMeta`** on frames where `bInferDone == false`.
* **Its Necessity:** It proves on your own GPU that 4× fewer inferences still give smooth boxes on every frame. That's the central claim of Path A.
* **How It Connects Further:** The greedy matcher gets replaced by ByteTrack/BoT-SORT in Steps 10–14. The injection code stays.
* **Its Utility:** Directly shows GPU savings you can put on a client slide.
* **Small Details & Gotchas:**
  * `interval` counts **skipped batches**: `interval=3` → infer on 1 of every 4 batches.
  * Mark injected objects (e.g., `om->unique_component_id = 99` or a distinct color) so you can visually tell predicted boxes from detected ones.
  * Keep `pre-cluster-threshold=0.1`, but only *start* new tracks from detections ≥ 0.5 to avoid ghost tracks.
* **Done When:** A side-by-side recording shows `interval=0` vs. `interval=3` with visually similar boxes. Log PGIE GPU time and SM utilization (`nvidia-smi dmon -s u`) for both.
* **Target Files:** `apps/multicam_app.cpp`, `include/video/ds_meta_utils.hpp`

---

## WEEK 6 — Two-Stage Hungarian Matching vs. Camera Motion Compensation (CMC)

---

### Step 9: The Linear Assignment Problem & a C++ Jonker-Volgenant (`lapjv`) Solver
* **Track / Time:** A • ~3 h
* **Topic Name:** Bipartite Matching, Hungarian vs. Jonker-Volgenant, Rectangular Matrices, and `cost_limit`
* **Objective:** Implement (or carefully port) `lapjv` in C++ with a `linear_assignment(cost, thresh)` wrapper that returns `matches`, `unmatched_tracks`, and `unmatched_dets`, using the same behavior as `lap.lapjv(cost, extend_cost=True, cost_limit=thresh)` in ByteTrack.
* **Its Necessity:** Every frame you must assign N tracks to M detections with minimum total cost. Greedy matching (Step 8) fails when objects cross each other.
* **How It Connects Further:** Used 3× per frame in ByteTrack/BoT-SORT (high, low, and unconfirmed stages), and again for cross-camera ID assignment (Step 20).
* **Its Utility:** A sub-millisecond assignment solver you can reuse in any tracking or matching problem.
* **Concepts:**
  * Hungarian = $O(n^3)$, conceptually simple. **JV** = also $O(n^3)$ worst case but much faster in practice (augmenting-path shortest-path search with column reduction).
  * **Rectangular → square:** pad to `(N+M)×(N+M)`, with dummy entries at `cost_limit/2` so any real pair costing more than `cost_limit` loses to "leave both unmatched".
* **Small Details & Gotchas:**
  * Handle the **empty cases** first (`N==0` or `M==0`). This is the #1 crash in tracker code.
  * Reuse cost-matrix buffers (`Eigen::MatrixXf` with `.resize()` only when the size grows) to avoid per-frame allocation.
  * Write an **IoU matrix** function (`ious(tracks_xyxy, dets_xyxy)`) next to it. Use float coordinates **without the old `+1` pixel convention**, and an `eps` guard on the union.
  * Test: brute-force all permutations for random matrices up to 7×7 and check that `lapjv` finds the same optimal cost.
* **Done When:** Randomized tests match brute force, and a 100×100 solve takes < **0.2 ms** (Release build).
* **Target Files:** `include/tracking/lapjv.hpp`, `src/tracking/lapjv.cpp`, `include/tracking/matching.hpp` (IoU, fuse_score, gating), `tests/test_lapjv.cpp`

---

### Step 10: Track Lifecycle & ByteTrack Two-Stage Association
* **Track / Time:** B • ~2.5 h
* **Topic Name:** `STrack` States (New → Tracked → Lost → Removed), High/Low Score Splitting, and FPS-Scaled Track Buffers
* **Objective:** Implement `STrack` and `BYTETracker::update(detections)` with ByteTrack's full association order.
* **Its Necessity:** Most ID switches happen during **occlusion**, when the detector's confidence drops to 0.1–0.4. ByteTrack recovers those low-confidence boxes instead of throwing them away.
* **How It Connects Further:** BoT-SORT (Step 13) extends this exact class with CMC and Re-ID.
* **Its Utility:** ByteTrack alone is a strong production baseline. Many client systems ship exactly this.
* **Association order per frame (memorize this):**
  1. Split detections: **high** (`score ≥ track_high_thresh`) and **low** (`track_low_thresh ≤ score < high`).
  2. Pool = tracked + lost tracks. Run `predict()` on all of them (`multi_predict`).
  3. **Stage 1:** high dets ↔ pool, IoU cost (optionally `fuse_score`: `1 − IoU·score`), thresh `match_thresh=0.8`.
  4. **Stage 2:** low dets ↔ *remaining tracked (not lost)* tracks, IoU only, thresh `0.5`.
  5. Unmatched tracked tracks → **Lost**.
  6. **Stage 3:** unconfirmed (new, seen once) tracks ↔ remaining high dets, thresh `0.7`. Unmatched unconfirmed → **Removed**.
  7. Remaining high dets with `score ≥ new_track_thresh` → new tracks.
  8. Lost tracks older than `max_time_lost` → **Removed**. Remove duplicate tracked/lost pairs (IoU > 0.85, keep the older one).
* **Starting parameters:** Original paper (YOLOX-X on MOT17): high `0.6`, low `0.1`, new `0.7`, match `0.8`, buffer `30`. **YOLOv8n COCO gives lower scores**, so start at high `0.5`, new `0.6` and tune on your footage.
* **Small Details & Gotchas:**
  * **`max_time_lost = track_buffer × fps / 30`.** At 120 FPS, `30` becomes **120 frames** (still 1 second). Forgetting this makes tracks die after 0.25 s at 120 FPS.
  * **Two ID counters:** a per-camera `local_id` (this step) and a separate `global_id` (Step 20). Never mix them.
  * One tracker instance **per camera**, with no shared mutable state. That makes per-camera parallelism trivial later.
  * Only *confirmed* tracks are emitted to downstream logic and OSD. Unconfirmed tracks cause flicker.
* **Done When:** Running offline on MOT17-02 (static camera) produces stable IDs on visual inspection, and unit tests cover each state transition.
* **Target Files:** `include/tracking/strack.hpp`, `include/tracking/byte_tracker.hpp`, `src/tracking/byte_tracker.cpp`, `configs/tracker.yaml`

---

### Step 11: Offline Evaluation Harness — MOT17 + TrackEval (HOTA, IDF1, MOTA)
* **Track / Time:** A • ~3 h
* **Topic Name:** Decoupling the Tracker From I/O, MOTChallenge File Formats, and Tracking Metrics
* **Objective:** Build `mot_eval_runner`. It reads MOT17 image sequences, runs your Phase 1 TensorRT detector (reusing `DoubleBufferedPipeline` with real images via `cv::imread`), feeds the tracker, and writes MOT-format results, which you then score with **TrackEval**.
* **Its Necessity:** "Looks good" isn't a metric. Without HOTA/IDF1 you can't prove BoT-SORT beats ByteTrack or that a tuning change helped.
* **How It Connects Further:** Every tracker change in Steps 12–18 gets a before/after score here.
* **Its Utility:** Benchmark tables with real tracking metrics set your portfolio apart.
* **Formats & metrics:**
  * Output line: `frame,id,x,y,w,h,conf,-1,-1,-1`. **Frame is 1-based** and the box is **tlwh in original image pixels**.
  * **MOTA** (detection-heavy), **IDF1** (identity consistency, the most important one for Re-ID), **HOTA** (balanced detection + association), **IDSW** (ID switch count).
* **Small Details & Gotchas:**
  * MOT17 sequences have different FPS (14, 25, 30). Read `seqinfo.ini` (`frameRate`) and pass it to the tracker for `max_time_lost` scaling.
  * MOT17 ground truth only scores pedestrians. Filter your output to class `0` (person) or MOTA collapses from false positives.
  * Your detector is **COCO-pretrained YOLOv8n, not MOT17-trained**, so absolute scores will be well below leaderboard numbers. That's expected. Use **relative** comparisons (ByteTrack vs. BoT-SORT, before vs. after a tuning change).
  * Evaluate on the **train split** (it has public ground truth). Moving-camera sequences (**MOT17-05, -10, -11, -13**) are where CMC (Step 12) should help.
  * MOT17 is licensed CC BY-NC-SA. Fine for learning and benchmarks; don't ship it.
* **Done When:** One command (`scripts/eval/run_trackeval.sh bytetrack`) prints HOTA/IDF1/MOTA/IDSW for all 7 MOT17 train sequences, and you record the ByteTrack baseline numbers.
* **Target Files:** `apps/mot_eval_runner.cpp`, `scripts/eval/run_trackeval.sh`, `artifacts/docs/phase2_results/tracking_metrics.md`

---

### Step 12: Camera Motion Compensation (CMC) — Sparse Optical Flow, ORB & RANSAC Affine
* **Track / Time:** B • ~2 h
* **Topic Name:** Global Motion Estimation, Lucas-Kanade Pyramidal Optical Flow, `estimateAffinePartial2D`, and Warping Kalman States
* **Objective:** Implement `GMC::apply(frame_gray) → cv::Mat 2×3 affine`, then apply that affine to every track's Kalman mean **and covariance** before association.
* **Its Necessity:** When a PTZ camera pans, a drone moves, or a pole vibrates, every object appears to jump, so IoU with the predicted boxes drops to zero and IDs reset. CMC removes the camera's own motion.
* **How It Connects Further:** It's the "Bag of Tricks" component that turns ByteTrack into BoT-SORT (Step 13).
* **Its Utility:** It's what makes tracking work on moving or vibrating cameras.
* **Algorithm (sparse optical flow version):**
  1. Downscale the grayscale frame (e.g., ×0.5).
  2. `goodFeaturesToTrack` on the previous frame (mask out detected object boxes so you track the *background*).
  3. `calcOpticalFlowPyrLK` prev → current.
  4. `estimateAffinePartial2D(prev_pts, cur_pts, RANSAC)` → 2×3 matrix $A = [M \mid t]$ (rotation + uniform scale + translation).
  5. Rescale the translation back to full resolution.
* **Applying it to the Kalman state (BoT-SORT `xywh`):** $R_8 = I_4 \otimes M$ (block-diagonal copies of $M$), then $\text{mean} \leftarrow R_8\,\text{mean}$, $\text{mean}_{0:2} \mathrel{+}= t$, and $P \leftarrow R_8 P R_8^\top$.
* **Small Details & Gotchas:**
  * **Make CMC configurable per camera.** Fixed surveillance cameras don't need it, and running it there wastes CPU and adds noise. Turn it off by default and on for PTZ/mobile feeds.
  * In DeepStream, the frame is in GPU NVMM memory. Getting a grayscale CPU copy needs `NvBufSurface` mapping (`NvBufSurfaceMap` + `NvBufSurfaceSyncForCpu`) or a tiny CUDA downscale kernel. Only map **downscaled** frames.
  * Debian's `libopencv-dev` isn't built with CUDA, so `cv::cuda::SparsePyrLKOpticalFlow` isn't available. The CPU version at ×0.5 scale is fine for 1–4 moving cameras.
  * If RANSAC finds too few inliers, return **identity**. A bad affine is worse than none.
* **Done When:** On MOT17-13 (moving camera), the warped predicted boxes visibly stick to people during camera motion in a debug video.
* **Target Files:** `include/tracking/gmc.hpp`, `src/tracking/gmc.cpp`

---

### Step 13: Assembling BoT-SORT (KF-XYWH + CMC + Re-ID Hook)
* **Track / Time:** B • ~1.5 h
* **Topic Name:** Composing the Full BoT-SORT Tracker on Top of ByteTrack
* **Objective:** Build `BoTSORT : public BYTETracker` (or composition). It switches to `KalmanFilterXYWH`, calls `GMC` before Stage 1, and leaves an `appearance_cost()` hook empty until Week 7.
* **Its Necessity:** This is the tracker the curriculum targets. It combines motion, camera compensation, and (soon) appearance.
* **How It Connects Further:** Step 18 fills the Re-ID hook, and Step 14 runs it live.
* **Its Utility:** A complete BoT-SORT implementation in C++ (not wrapped Python) is a rare portfolio item.
* **Small Details & Gotchas:**
  * Keep ByteTrack and BoT-SORT selectable at runtime (`tracker: bytetrack|botsort` in `tracker.yaml`) so the evaluation harness can compare them.
  * BoT-SORT's paper parameters: `proximity_thresh=0.5`, `appearance_thresh=0.25` (used in Step 18).
* **Done When:** TrackEval shows BoT-SORT (CMC on) ≥ ByteTrack in IDF1 on the moving-camera sequences (05/10/11/13), and roughly equal on static ones. Record the table.
* **Target Files:** `include/tracking/bot_sort.hpp`, `src/tracking/bot_sort.cpp`, `artifacts/docs/phase2_results/tracking_metrics.md`

---

### Step 14 (Weekend): BoT-SORT Live in the DeepStream Probe + nvtracker Baseline
* **Track / Time:** W • ~3 h
* **Topic Name:** Per-Camera Tracker Instances in the Pipeline, Writing `object_id`, and Comparing Against NVIDIA's `nvtracker`
* **Objective:** Replace the Step 8 greedy matcher with `std::unordered_map<source_id, BoTSORT>`. Write `om->object_id = local_id` on detected objects, inject predicted objects on skipped frames, and benchmark tracker time.
* **Its Necessity:** It moves your tracker from offline images to live multi-camera RTSP.
* **How It Connects Further:** This is the base for Re-ID (Week 7) and analytics (Week 8).
* **Its Utility:** You can then say you have "custom C++ BoT-SORT inside DeepStream," a strong pitch line.
* **Small Details & Gotchas:**
  * Wrap the tracker update in an **NVTX range** (`nvtxRangePushA("botsort")`) so it shows up in Nsight Systems (Step 28).
  * Convert DeepStream `rect_params` (tlwh, mux resolution) ↔ tracker format in **one place** only.
  * Run NVIDIA's `nvtracker` (NvDCF or NvSORT config) on the same streams as a reference. It's your baseline to beat or match.
  * *(Stretch)* The "official" integration is a low-level tracker library implementing NVIDIA's NvMOT API (`ll-lib-file`). Learn it after the probe version works.
* **Done When:** 4 live cameras show stable colored IDs with `interval=3`. Tracker time is < **0.5 ms/frame/camera** at ~50 objects. You've written a short comparison vs. `nvtracker`.
* **Target Files:** `apps/multicam_app.cpp`, `src/tracking/bot_sort.cpp`

---

## WEEK 7 — Metric Learning Embeddings vs. Vector Similarity Search

---

### Step 15: Metric Learning Theory for Re-Identification
* **Track / Time:** B • ~2 h
* **Topic Name:** Embedding Spaces, Cosine Similarity, Softmax/ID Loss, Triplet Loss with Batch-Hard Mining, ArcFace, BNNeck, and Re-ID Metrics
* **Objective:** Understand how a network learns to map the same person seen from different cameras to nearby 512-D vectors, and how Re-ID is evaluated.
* **Its Necessity:** Motion (Kalman) can't connect a person who leaves Camera 1 and appears 10 s later in Camera 2. Only appearance can.
* **How It Connects Further:** It explains the training choices (Step 16), the similarity thresholds (Steps 18, 20), and the gallery design (Step 19).
* **Its Utility:** You'll know why a Re-ID model fails on client footage (domain shift) and how to fix it.
* **Concepts to master:**
  * **L2-normalized embeddings:** cosine similarity = dot product $f_a \cdot f_b$, and cosine distance = $1 - f_a \cdot f_b$.
  * **Triplet loss:** $\mathcal{L} = \max(0,\ d(a,p) - d(a,n) + m)$, margin $m \approx 0.3$. Use **batch-hard mining** with **PK sampling** (P identities × K images, e.g., 16×4 = 64 per batch).
  * **ArcFace:** adds an angular margin $m$ (≈ 0.5) to the target-class angle with scale $s$ (≈ 30), which gives tighter clusters than plain softmax.
  * **"Bag of Tricks" Re-ID (Luo et al.):** ID loss + triplet loss + **BNNeck** (batch-norm between the triplet features and the classifier) + label smoothing + warmup. It's a strong, standard recipe.
  * **Metrics:** **Rank-1** (is the top match correct?) and **mAP** (ranking quality across all true matches), measured across *different* cameras only.
* **Small Details & Gotchas:**
  * **Domain shift is the main real-world failure.** Models trained on Market-1501 (outdoor campus, 2015 cameras) drop sharply on a client's indoor warehouse. OSNet-AIN or multi-dataset training generalizes better, and fine-tuning on even ~50 labeled client IDs helps a lot.
  * Re-ID embeddings from tiny, blurred, or occluded crops are noise. Quality gating (Step 18) matters as much as the model itself.
* **Done When:** You can explain batch-hard triplet mining and why BNNeck exists.
* **Target File:** `docs/notes/metric_learning.md`

---

### Step 16: Training / Fine-Tuning OSNet & Exporting to ONNX
* **Track / Time:** B • ~2.5 h (+ GPU training time)
* **Topic Name:** OSNet Omni-Scale Architecture, `torchreid` Training on Market-1501, and Dynamic-Batch ONNX Export
* **Objective:** Get a Re-ID model: start from pretrained `osnet_x1_0` (2.2M params) or `osnet_x0_25` (~0.2M params, fastest). Optionally fine-tune on Market-1501, then export to ONNX with a **dynamic batch** dimension.
* **Its Necessity:** You need a small, fast, TensorRT-friendly appearance model that fits next to YOLOv8n on 6 GB.
* **How It Connects Further:** It becomes the secondary TensorRT engine in Step 17.
* **Its Utility:** A Re-ID training-to-deployment pipeline you can retrain on any client's data.
* **Facts to know:**
  * Input **256×128 (H×W)**, RGB, **ImageNet normalization** (`mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]`), output **512-D**.
  * Market-1501: 1,501 IDs from 6 cameras. Train split = 751 IDs / 12,936 images. Test = 750 IDs (3,368 query, 19,732 gallery images).
  * For vehicles, the equivalent dataset is **VeRi-776**.
* **Small Details & Gotchas:**
  * Use your existing conda env (`football`). `torchreid` (deep-person-reid) on PyPI may lag behind GitHub, so install from source if imports fail.
  * On 6 GB: `osnet_x1_0`, batch 64, AMP (FP16 mixed precision) at 256×128 fits. Watch `nvidia-smi` during the first epoch.
  * **Export in `eval()` mode.** In train mode OSNet returns logits (and BN uses batch statistics), not embeddings. Export opset 17, `dynamic_axes={"input": {0: "N"}, "embedding": {0: "N"}}`.
  * **Parity check:** for 20 crops, ONNX Runtime vs. PyTorch cosine similarity must be > **0.999**. Do the same check again for the FP16 TensorRT engine (> 0.995).
  * Whether to L2-normalize *inside* the ONNX graph or in C++ is your choice. Pick one and document it, because double normalization is harmless but forgetting it isn't.
* **Done When:** You have `artifacts/onnx_files/osnet_x1_0_dyn.onnx`, Rank-1/mAP numbers recorded on Market-1501 (or the published pretrained numbers noted), and parity tests passing.
* **Target Files:** `scripts/reid/train_osnet.py`, `scripts/reid/export_osnet_onnx.py`, `scripts/reid/verify_onnx_parity.py`

---

### Step 17: Re-ID TensorRT Engine, Batched GPU Crop Kernel & DeepStream SGIE
* **Track / Time:** A • ~3 h
* **Topic Name:** Cascaded Inference (PGIE → SGIE), Batched ROI Crop+Resize+Normalize CUDA Kernel, and Raw Tensor Output Metadata
* **Objective:** Run OSNet on detected crops **without the crops ever leaving GPU memory**. In DeepStream this is a secondary `nvinfer`. In the custom path (Step 4b) it's your own batched ROI kernel.
* **Its Necessity:** Copying crops to the CPU and back over PCIe for 10 cameras × 30 objects would erase your Phase 1 gains.
* **How It Connects Further:** It produces the 512-D vectors used by Steps 18–20.
* **Its Utility:** A GPU-resident detector → Re-ID cascade is the design production clients expect.
* **SGIE config essentials (`configs/deepstream/sgie_osnet.txt`):**
  ```ini
  [property]
  onnx-file=/workspace/artifacts/onnx_files/osnet_x1_0_dyn.onnx
  batch-size=32                 # max crops per batch
  network-mode=2
  process-mode=2                # 2 = secondary (operates on objects)
  gie-unique-id=2
  operate-on-gie-id=1
  operate-on-class-ids=0        # persons only
  network-type=100              # "other" -> no parsing, raw tensors
  output-tensor-meta=1          # attach NvDsInferTensorMeta to each object
  net-scale-factor=0.0173520    # ≈ 1/(255*0.226) -- see gotcha below
  offsets=123.675;116.28;103.53 # ImageNet mean * 255
  model-color-format=0
  input-object-min-width=32
  input-object-min-height=64
  ```
* **Small Details & Gotchas:**
  * **`nvinfer` normalization is `y = net-scale-factor × (x − offset)` with ONE scale for all channels**, but ImageNet uses a different std per channel. Common fixes: (a) use the average std (≈ 0.226 → `1/(255×0.226)`), accepting a small error, or (b) **bake the exact per-channel normalization into the ONNX graph** (add Sub/Div nodes with graph surgery, like Phase 1) and feed raw `/255` input. **(b) is exact. Prefer it.**
  * Read embeddings from `NvDsInferTensorMeta` (`NVDSINFER_TENSOR_OUTPUT_META`) in the object's `obj_user_meta_list`. The output buffer pointer is `out_buf_ptrs_host[0]`.
  * **Don't re-infer every object every frame.** Use the scheduling rules in Step 18. In DeepStream, `secondary-reinfer-interval` and gating on tracker IDs reduce SGIE load.
  * Custom-path kernel: `launch_roi_crop_kernel(nv12_ptr, pitch, W, H, d_boxes[N], N, dst[N,3,256,128], norm)`, with **one thread block row per crop**. Reuse Phase 1's bilinear sampling and `NormParams`. Use a fixed max N (e.g., 64) and split larger batches.
  * Re-ID engine optimization profile: `min=1, opt=16, max=64` crops.
* **Done When:** Every confirmed person has a 512-D L2-normalized embedding available in the probe. Logged SGIE time for 4 cameras × ~20 people stays within your frame budget.
* **Target Files:** `configs/deepstream/sgie_osnet.txt`, `src/preprocess/roi_crop_kernel.cu`, `include/preprocess/roi_crop_kernel.cuh`, `scripts/reid/bake_imagenet_norm.py`

---

### Step 18: Embedding Scheduling, EMA Galleries & Appearance-Fused Association
* **Track / Time:** B • ~1.5 h
* **Topic Name:** Quality-Gated Feature Extraction, Exponential Moving Average Updates, and BoT-SORT's IoU + Re-ID Cost Fusion
* **Objective:** Decide *when* to compute embeddings, keep a smoothed feature per track, and fill the Step 13 `appearance_cost()` hook.
* **Its Necessity:** Embeddings from occluded or overlapping crops pull a track's identity toward the wrong person, which causes ID switches.
* **How It Connects Further:** The clean per-track features are what cross-camera matching (Step 20) uses.
* **Its Utility:** Turns a "Re-ID model" into Re-ID that holds up under occlusion.
* **Rules:**
  * **Extract an embedding only if:** the track is confirmed, the box is ≥ 32×64 px, detection score ≥ 0.6, the box isn't overlapping another box (max IoU with others < 0.3), it's not touching the image border, and at least N frames have passed since the last extraction (e.g., every 5th inferred frame).
  * **EMA:** $f_t = \alpha f_{t-1} + (1-\alpha) f_{new}$ with $\alpha = 0.9$, then **re-normalize** $f_t$ (a weighted average of unit vectors isn't a unit vector).
  * **BoT-SORT fusion:** $d^{emb} = 1 - \cos$. Set $d^{emb} = 1$ if $d^{emb} > \theta_{emb}=0.25$ **or** $d^{IoU} > \theta_{IoU}=0.5$. Final cost $= \min(d^{IoU}, d^{emb})$.
* **Small Details & Gotchas:**
  * Fusion only applies in **Stage 1** (high-confidence dets). Low-score detections are often occluded, so their embeddings are unreliable and Stage 2 stays IoU-only.
  * Re-run TrackEval with Re-ID on vs. off. IDF1 should rise. If it doesn't, check the quality gating first.
* **Done When:** TrackEval shows an IDF1 change with appearance enabled (recorded), with no FPS regression beyond your budget.
* **Target Files:** `include/reid/embedding_bank.hpp`, `src/tracking/bot_sort.cpp`

---

### Step 19: Vector Similarity Search — Ring-Buffer Gallery vs. FAISS
* **Track / Time:** A • ~3 h
* **Topic Name:** Exact Inner-Product Search, Gallery Lifecycle (TTL, Max Samples per ID), and When FAISS Is Actually Needed
* **Objective:** Build a `Gallery` interface with two backends: (1) an Eigen matrix (`G[N×512] · q`) brute-force cosine search, and (2) FAISS `IndexIDMap2(IndexFlatIP)`. Benchmark both at 1k / 10k / 100k entries.
* **Its Necessity:** Cross-camera matching asks "who does this new person look like among everyone seen recently?" many times per second.
* **How It Connects Further:** It's the storage layer of the Global ID Manager (Step 20).
* **Its Utility:** You'll be able to tell clients exactly when they need a vector database and when they don't.
* **Small Details & Gotchas:**
  * **At < ~10k vectors, a single BLAS-backed matrix-vector product is microseconds on CPU.** GPU FAISS is overkill for one site, so measure before choosing.
  * `IndexFlatIP` = exact inner product. With **L2-normalized** float32 vectors this equals cosine similarity. Forgetting to normalize gives wrong rankings with no error.
  * Use `IndexIDMap2` so the vector ID **is** your `global_id`, and so `remove_ids` works for TTL eviction.
  * Keep **K samples per ID** (e.g., 10 diverse views: front/back/side) rather than one EMA vector. Score = max (or top-3 mean) similarity over the samples.
  * **TTL eviction** (e.g., 5–15 min) bounds memory and prevents matches against people who left hours ago.
  * Getting FAISS for C++: `conda install -c pytorch faiss-cpu` (includes headers and `libfaiss.so`) or build from source with CMake. Check `apt-cache search faiss` on Debian too.
* **Done When:** A benchmark table (backend × gallery size → µs per query, top-5) is recorded, and the `Gallery` interface passes add/search/remove/TTL tests.
* **Target Files:** `include/reid/gallery.hpp`, `src/reid/gallery_eigen.cpp`, `src/reid/gallery_faiss.cpp`, `tests/test_gallery.cpp`

---

### Step 20 (Weekend Part 1): Cross-Camera Global ID Manager
* **Track / Time:** W • ~2 h
* **Topic Name:** Lost-Track Pools, Camera Topology & Transit-Time Windows, Deferred Assignment, and One-to-One Cross-Camera Matching
* **Objective:** Build `GlobalIdManager`. When a local track ends in Camera A, its gallery samples move to a **lost pool**. When a new confirmed track appears in Camera B, it's matched against the pool, with constraints, to inherit the old `global_id`.
* **Its Necessity:** This produces the curriculum's headline demo: *"ID #42 leaves Cam 1 and re-appears in Cam 2 ten seconds later as ID #42."*
* **How It Connects Further:** Dwell time, zone analytics, and JSON events (Week 8) are all keyed by `global_id`.
* **Its Utility:** Cross-camera identity is the most valuable feature in retail and warehouse analytics contracts.
* **Rules:**
  * **Camera topology graph:** `cam1 → cam2` allowed with transit time in `[3 s, 60 s]`. Only consider pool candidates that are consistent with the topology and timing. This removes most false matches cheaply.
  * **Deferred assignment:** don't decide on the first frame. Collect 3–5 quality embeddings for the new track, average them, then decide.
  * **Thresholds:** similarity ≥ `0.65` → inherit the ID; `0.5–0.65` → wait for more samples; `< 0.5` after N samples → new global ID. (These are starting values. Calibrate them on your own footage.)
  * **One-to-one:** when several new tracks compete for the same lost IDs, solve with your `lapjv` (Step 9). Never give one global ID to two simultaneous tracks in non-overlapping cameras.
* **Small Details & Gotchas:**
  * The manager is shared across cameras: protect it with a mutex, or run it in its own thread fed by a queue (preferred, per Rule 2).
  * For cross-camera timing use **`ntp_timestamp`** or system time attached by the mux (`attach-sys-ts=1`), not per-stream PTS. Each camera's PTS starts at its own zero.
  * Log every merge decision (`new_local → global, similarity, Δt`) so you can debug wrong merges afterwards.
* **Done When:** Unit tests with synthetic embeddings cover inherit/new/deferred/topology-reject cases.
* **Target Files:** `include/reid/global_id_manager.hpp`, `src/reid/global_id_manager.cpp`, `configs/camera_topology.yaml`, `tests/test_global_id.cpp`

---

### Step 21 (Weekend Part 2): The Cam1 → Cam2 Hand-Off Demo
* **Track / Time:** W • ~1 h (+ filming)
* **Topic Name:** Recording Realistic Multi-Camera Test Footage and Validating Global IDs End-to-End
* **Objective:** Record 2–4 phone or webcam clips of different rooms/corridors (**non-overlapping**) with the same 2–3 people walking between them, push them as cameras, and verify the global IDs carry over.
* **Its Necessity:** Public multi-camera datasets are either overlapping-view (e.g., Wildtrack) or restrictively licensed. Your own footage also gives you a demo video you're free to use in your portfolio.
* **How It Connects Further:** This footage is reused for the Week 8 analytics and the final Loom demo.
* **Small Details & Gotchas:**
  * Change clothing for one run to see Re-ID fail. It shows you (and clients) the limits of the method.
  * Re-encode phone clips to constant frame rate (`-vsync cfr -r 30`), because phones record variable frame rate, which breaks timing.
  * Get consent from anyone filmed, and don't publish faces without it.
* **Done When:** A split-screen video shows the same global ID on the same person across cameras, with a printed merge log.
* **Target Files:** `data/multicam_demo/` (git-ignored), `scripts/camera_farm/push_demo_clips.sh`

---

## WEEK 8 — Spatial Business Logic & RTSP Output Streaming

---

### Step 22: Computational Geometry for Analytics
* **Track / Time:** B • ~2 h
* **Topic Name:** Foot Points, Point-in-Polygon (Ray Casting), Segment Intersection via Cross Products, and Directional Line Crossing
* **Objective:** Implement and test robust geometry primitives in `geometry.hpp`.
* **Its Necessity:** "Person entered the loading zone" or "car crossed the line northbound" are geometry questions asked thousands of times per second.
* **How It Connects Further:** The event engine (Step 23) and heatmaps (Step 24) use these primitives.
* **Its Utility:** Zone, line, and direction logic appears in almost every video analytics contract.
* **Math:**
  * **Foot point = bottom-center of the box** $(x_c, y_2)$, not the box center. A person's center is at waist height, so the center enters a floor zone too late or not at all.
  * **Ray casting:** cast a horizontal ray from point $p$ and count edge crossings. Odd = inside.
  * **Cross product sign:** $\text{cross}(b-a,\ p-a) = (b_x-a_x)(p_y-a_y) - (b_y-a_y)(p_x-a_x)$. Its sign tells which side of line $ab$ point $p$ is on, which gives crossing direction.
  * **Segment intersection:** segments $p_1p_2$ and $q_1q_2$ intersect if the endpoints of each lie on opposite sides of the other (with collinear special cases).
* **Small Details & Gotchas:**
  * Image y-axis points **down**, so "left/right" of a line is flipped compared to math class. Define the direction convention explicitly in the config (`"in_direction": "left_to_right"` with a test image).
  * Handle points exactly on edges and horizontal edges in ray casting (the classic half-open edge rule `(yi > py) != (yj > py)`).
  * Polygons in configs are in **source resolution pixels**. If the mux resolution differs, scale once at load time.
* **Done When:** Unit tests pass for convex and concave polygons, edge points, and both crossing directions.
* **Target Files:** `include/analytics/geometry.hpp`, `tests/test_geometry.cpp`

---

### Step 23: Event Engine — Zones, Line Counting, Dwell Time & Debouncing
* **Track / Time:** B • ~2 h
* **Topic Name:** Per-(Track, Zone) State Machines, Hysteresis, Grace Periods, and Timestamping With Media Time
* **Objective:** Build `EventEngine::update(camera_id, tracks, timestamp)`, which emits `zone_enter`, `zone_exit`, `line_cross`, and `dwell_exceeded` events from config-defined zones and lines.
* **Its Necessity:** Raw tracks aren't the product. Business events are what clients pay for.
* **How It Connects Further:** Events feed the JSON publisher (Step 25) and OSD dwell timers (Step 26).
* **Its Utility:** Ready for retail queue/dwell, warehouse safety zones, and traffic counting.
* **Small Details & Gotchas:**
  * **Debounce:** require the foot point inside for **N consecutive frames** (e.g., 5) before `zone_enter`, and outside for a **grace period** (e.g., 1 s) before `zone_exit`. Otherwise box jitter at the boundary creates enter/exit storms.
  * **Line crossing uses the trajectory segment** (previous foot point → current foot point) intersecting the line, plus a per-`(global_id, line)` "already counted" set with a cooldown so the same object isn't counted twice.
  * **Dwell time** = `exit_ts − enter_ts` using **buffer PTS / NTP**, not `steady_clock` at processing time. Processing jitter must not change business numbers.
  * Key state by **`global_id`** so a person moving between cameras doesn't restart their total site dwell time (define in the config whether that's per-camera or site-wide).
  * Zones and lines live in `configs/zones/cam*.json` and are hot-reloadable (watch the file mtime). Clients always want to redraw zones.
* **Done When:** Replaying the demo footage gives deterministic event counts across 3 runs (same input → same events).
* **Target Files:** `include/analytics/event_engine.hpp`, `src/analytics/event_engine.cpp`, `configs/zones/cam1.json`

---

### Step 24: Kernel Density Estimation (KDE) Heatmaps
* **Track / Time:** B • ~2 h
* **Topic Name:** KDE Math, Bandwidth Selection, Separable Gaussian Blur, Exponential Decay for "Live" Heatmaps, and Colormap Overlay
* **Objective:** Accumulate foot points into a low-resolution occupancy grid, turn it into a smooth density map, and overlay it on the camera view.
* **Its Necessity:** Heatmaps are the most requested visual in retail and warehouse dashboards ("where do people spend time?").
* **How It Connects Further:** In Phase 3 you'll project the same foot points onto a **metric floor plan** via homography. Design the grid so it can switch to floor coordinates later.
* **Its Utility:** Turns tracking data into an image clients can read at a glance.
* **Math:** $\hat{f}(x) = \frac{1}{n h^2}\sum_i K\left(\frac{x - x_i}{h}\right)$. With a Gaussian $K$, accumulating points into a grid and then applying a **Gaussian blur with $\sigma = h$** is mathematically the same, and fast.
* **Small Details & Gotchas:**
  * Use a grid at **1/8 resolution** (240×135 for 1080p). Blur with a separable kernel (`cv::GaussianBlur`, two 1-D passes).
  * **Live heatmap:** `grid *= decay` each second (e.g., 0.98) so old activity fades. **Cumulative heatmap:** no decay, reset daily.
  * Weight each sample by **dt (time)**, not by frame count. Otherwise a 120 FPS camera produces "hotter" maps than a 30 FPS one.
  * Normalize with a robust max (99th percentile), or a single standing person saturates the whole colormap.
* **Done When:** The demo footage produces a heatmap PNG and a live overlay with hot spots where people actually stood.
* **Target Files:** `include/analytics/heatmap.hpp`, `src/analytics/heatmap.cpp`

---

### Step 25: Structured Event Streaming — JSON Schema, Bounded Queues, WebSockets / Kafka
* **Track / Time:** A • ~3 h
* **Topic Name:** Versioned Event Schemas, Producer/Consumer Decoupling, Back-Pressure, and a Boost.Beast WebSocket Broadcaster
* **Objective:** Serialize events with `nlohmann::json`, push them into a **bounded** MPSC queue from the probe, and broadcast them from a worker thread to WebSocket clients (Kafka via `nvmsgbroker` is optional).
* **Its Necessity:** Clients connect your system to their dashboards, alarms, and databases. A clean, stable JSON contract is the integration surface.
* **How It Connects Further:** The final demo dashboard and the Phase 4 VLM agents consume this stream.
* **Its Utility:** This is the "delivered as a production service" part of your pitch.
* **Example event:**
  ```json
  {
    "schema_version": "1.0",
    "event_type": "zone_enter",
    "event_id": "c1-000123",
    "timestamp_utc": "2026-12-14T07:23:51.120Z",
    "camera_id": "cam1",
    "zone_id": "loading_dock",
    "global_id": 42,
    "local_track_id": 7,
    "class": "person",
    "confidence": 0.83,
    "bbox_tlwh": [812, 404, 96, 230],
    "foot_point": [860, 634]
  }
  ```
* **Small Details & Gotchas:**
  * **Never do network I/O in the probe** (Rule 2). If the queue is full, **drop the oldest events and increment a `dropped_events` counter**. Never block video.
  * Timestamps in **ISO-8601 UTC with milliseconds**. Include `schema_version` from day one so later changes don't break consumers.
  * Boost.Beast is header-only and included in Debian's `libboost-dev`. A ~50-line HTML/JS page that connects and logs events is enough as a test client.
  * Kafka option: DeepStream's `nvmsgconv` + `nvmsgbroker` with the Kafka protocol adapter. Learn it if a client requires Kafka. Otherwise WebSockets (or ZeroMQ PUB, since `libzmq5` is already installed) is simpler.
* **Done When:** A browser page shows live events from 4 cameras, and killing or slowing the client never drops the video FPS.
* **Target Files:** `include/io/json_schema.hpp`, `include/io/event_publisher.hpp`, `src/io/websocket_server.cpp`, `tools/dashboard/index.html`

---

### Step 26: Annotated RTSP Output — OSD, Tiling & NVENC
* **Track / Time:** A • ~3 h
* **Topic Name:** `nvdsosd` Custom Drawing, `nvmultistreamtiler`, `nvv4l2h264enc` Settings, and Publishing via `rtspclientsink` to mediamtx
* **Objective:** Draw boxes with `global_id`, dwell timers, zones, and lines, tile all cameras into one view, hardware-encode to H.264, and serve it as `rtsp://localhost:8554/analytics`.
* **Its Necessity:** Clients and operators need to *see* the system working. It's also where your Loom demo footage comes from.
* **How It Connects Further:** The final deliverable video (Step 30) is recorded from this stream.
* **Its Utility:** A complete "RTSP in → analytics → RTSP out" appliance.
* **Pipeline tail:**
  ```text
  ... ! nvmultistreamtiler rows=2 columns=2 width=1920 height=1080 ! nvvideoconvert ! nvdsosd !
      nvvideoconvert ! nvv4l2h264enc bitrate=6000000 iframeinterval=30 ! h264parse !
      rtspclientsink location=rtsp://localhost:8554/analytics protocols=tcp
  ```
* **Small Details & Gotchas:**
  * **GeForce cards limit concurrent NVENC sessions** (the limit has changed across driver versions; check NVIDIA's Video Encode/Decode support matrix for your driver). NVDEC has no such limit. **Tile into ONE encoded output** instead of encoding 10 separate streams.
  * Draw zones and lines with `NvDsDisplayMeta` (`nvds_acquire_display_meta_from_pool`, max 16 lines/rects per display meta, so acquire more as needed).
  * Put the dwell timer in the `text_params` of each object (`g_strdup_printf("ID %d | %.1fs", gid, dwell)`).
  * `iframeinterval` = keyframe every N frames. Too large means slow startup for new viewers.
  * **Optional Path A recording branch:** before the decoder, `tee` the compressed stream → `h265parse ! splitmuxsink location=rec/cam1_%05d.mp4 max-size-time=60000000000` (60 s chunks, value in **nanoseconds**). This records with **no decode and no re-encode** (the `ffmpeg -c copy` equivalent).
* **Done When:** VLC/ffplay plays `rtsp://localhost:8554/analytics` with IDs, dwell timers, and zones, and `nvidia-smi dmon -s u` shows the `enc` column active and `dec` handling all inputs.
* **Target Files:** `include/video/ds_pipeline.hpp`, `src/video/osd_renderer.cpp`

---

### Step 27 (Weekend): Full System Integration
* **Track / Time:** W • ~3 h
* **Topic Name:** Wiring Detector → BoT-SORT → Re-ID → Global IDs → Events → OSD/RTSP Into One App
* **Objective:** One binary, one config file: `./build/multicam_app --config configs/site_demo.yaml`.
* **Its Necessity:** Separate working parts aren't a product until they run together under load.
* **Small Details & Gotchas:**
  * Single YAML config: cameras (URL, FPS, CMC on/off), PGIE/SGIE paths, tracker params, topology, zones, outputs. **Validate the config at startup** with clear error messages.
  * Graceful shutdown on SIGINT: send EOS → wait for the pipeline → flush event queue → close WebSockets → finalize recordings.
  * Log one line per second per camera: FPS, objects, active tracks, events/s, dropped events.
* **Done When:** The full demo runs for 30 min on 4 cameras without crashes, memory growth (`/proc/<pid>/status` VmRSS stable), or FPS decay.
* **Target Files:** `apps/multicam_app.cpp`, `configs/site_demo.yaml`

---

## WRAP-UP — Profiling, Scaling, Robustness & Deliverable

---

### Step 28: Profiling & Scaling Study (1 → 4 → 8 → 10 Streams, Path A)
* **Track / Time:** A • ~3 h
* **Topic Name:** Nsight Systems on DeepStream, NVTX Ranges, `nvidia-smi dmon` Engine Utilization, GStreamer Latency Tracers, and Finding the Bottleneck Engine
* **Objective:** Fill a scaling table and identify **which hardware engine saturates first** (NVDEC, SM/Tensor cores, NVENC, CPU, or PCIe) at each stream count.
* **Its Necessity:** Clients ask "how many cameras per box?" The answer must come from measurements.
* **How It Connects Further:** It gives you the numbers for the README and your proposals.
* **Commands:**
  ```bash
  nvidia-smi dmon -s u                          # columns: sm, mem, enc, dec (%)
  nsys profile -t cuda,nvtx,osrt -o artifacts/profiles/ds_4cam ./build/multicam_app --config ...
  GST_TRACERS="latency(flags=pipeline+element)" GST_DEBUG=GST_TRACER:7 ./build/multicam_app ...
  ```
* **Scaling table to fill (record every cell):**

  | Streams | Codec / Res / FPS | PGIE `interval` | Batch | Per-Stream FPS | SM % | DEC % | ENC % | CPU % | Tracker ms | E2E Latency |
  | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
  | 1 | H.265 1080p30 | 0 | 1 | | | | | | | |
  | 4 | H.265 1080p30 | 0 | 4 | | | | | | | |
  | 4 | H.265 1080p120 | 3 | 4 | | | | | | | |
  | 8 | H.265 1080p60 | 3 | 8 | | | | | | | |
  | **10** | **H.265 1080p120 (Path A)** | **3** | **10** | | | | | | | |
  | 10 | H.264 1080p120 (control) | 3 | 10 | | | | | | | |

* **Small Details & Gotchas:**
  * Measure **end-to-end (glass-to-glass) latency** by burning a timestamp into the source video (`ffmpeg drawtext=text='%{localtime\:%T.%3N}'`) and comparing it with the output stream's clock. This is the number clients care about.
  * When per-stream FPS drops below the source FPS, check **DEC % first** (H.264 vs. H.265 makes a big difference, per your Phase 1 results), then SM %.
  * Run the H.264 control row on purpose. It reproduces the Phase 1 lesson (CABAC-bound NVDEC) at 1080p.
  * The camera farm's own ffmpeg processes use CPU. Account for them, or run the farm on another machine.
* **Done When:** The table is complete, with a one-paragraph bottleneck analysis per row and an `nsys` screenshot showing NVDEC, PGIE, SGIE, and the tracker NVTX range overlapping.
* **Target File:** `artifacts/docs/phase2_results/scaling_benchmark.md`

---

### Step 29: Robustness, Soak Testing & Docker Packaging
* **Track / Time:** A • ~2 h
* **Topic Name:** RTSP Reconnects, Per-Source Failures, Memory-Leak Hunting, Long-Run Soak, and Reproducible Containers
* **Objective:** Make the app survive real-world failures, and ship it as one Docker image.
* **Its Necessity:** Real cameras reboot, Wi-Fi drops, and NVRs restart. A pipeline that dies when one camera fails can't be sold.
* **Small Details & Gotchas:**
  * `nvurisrcbin` has **`rtsp-reconnect-interval`** (seconds). Test by stopping and restarting one camera's ffmpeg push. The other cameras must keep running and tracks for the reconnected camera must reset cleanly.
  * On reconnect, **reset that camera's tracker and CMC state** (stale Kalman states plus a time gap produce garbage associations).
  * Leak hunting: ASan/UBSan on CPU-only unit tests. `compute-sanitizer` for your `.cu` kernels. Valgrind is unreliable with CUDA, so watch VmRSS and `nvidia-smi` memory over a **2-hour soak**.
  * Docker: base on the same DeepStream image as development, a multi-stage build (compile → slim runtime), pass `--gpus all`, mount `configs/` and `artifacts/ds_engines/` as volumes, and **build engines on first start** (they're GPU/TRT-version specific, as in the Phase 1 lesson).
* **Done When:** A 2 h soak with 2 forced camera disconnects gives no crash, flat memory, and an automatic resume. `docker run --gpus all ... multicam:phase2` works on a clean machine.
* **Target Files:** `docker/Dockerfile.deepstream`, `scripts/soak_test.sh`, `artifacts/docs/phase2_results/robustness.md`

---

### Step 30: Phase 2 Portfolio Deliverable — `multicam-reid-analytics-engine`
* **Track / Time:** W • ~3 h
* **Topic Name:** README Engineering, Benchmark Tables, and the 60-Second Client Demo
* **Objective:** Package everything into the curriculum's deliverable: a multi-camera analytics microservice with cross-camera identity hand-off.
* **Its Necessity:** This is what you'll show on Upwork/Toptal profiles and in proposals.
* **README must contain:**
  1. An architecture diagram (Part I.2 of this plan).
  2. A **tracking metrics table**: ByteTrack vs. BoT-SORT vs. BoT-SORT + Re-ID on MOT17 train (HOTA / IDF1 / MOTA / IDSW), from Steps 11, 13, 18.
  3. A **Re-ID table**: model, Rank-1, mAP, FP16 TRT ms per 32-crop batch (Steps 16–17).
  4. A **scaling table** from Step 28, including the Path A row.
  5. A `docker run` quick start and a config reference.
* **Demo video (60 s split-screen):** person leaves Cam 1 → enters Cam 2 ~10 s later → keeps **ID #42** with a live dwell timer. Then a zone-entry event appears in the WebSocket dashboard, and a heatmap overlay comes up.
* **Done When:** A fresh clone + `docker run` reproduces the demo, and every number in the README links to a results file in `artifacts/docs/phase2_results/`.
* **Target Files:** `README.md` (Phase 2 section or new repo), `artifacts/docs/phase2_results/*`

---

## Part III — Quick Reference

### III.1 Step Dependency Map

```mermaid
flowchart TD
    S0["0 Fixes + Env"] --> S1["1 Camera Farm"] --> S2["2 GStreamer"] --> S3["3 DeepStream + Parser"] --> S4["4 C++ App + Probe"]
    S0 --> S5["5 KF Theory"] --> S6["6 KF Eigen"] --> S7["7 Gating"]
    S4 --> S8["8 interval=3 + KF predict"]
    S7 --> S8
    S7 --> S10["10 ByteTrack"]
    S9["9 lapjv"] --> S10
    S10 --> S11["11 MOT17 Eval"]
    S12["12 CMC"] --> S13["13 BoT-SORT"]
    S10 --> S13
    S13 --> S14["14 Live BoT-SORT"]
    S8 --> S14
    S15["15 Metric Learning"] --> S16["16 OSNet Train/Export"] --> S17["17 Re-ID TRT/SGIE"]
    S17 --> S18["18 Appearance Fusion"]
    S13 --> S18
    S18 --> S20["20 Global IDs"]
    S19["19 Gallery/FAISS"] --> S20
    S20 --> S21["21 Hand-Off Demo"]
    S22["22 Geometry"] --> S23["23 Event Engine"] --> S27["27 Integration"]
    S24["24 Heatmaps"] --> S27
    S25["25 JSON/WebSocket"] --> S27
    S26["26 OSD + RTSP Out"] --> S27
    S21 --> S27
    S27 --> S28["28 Profiling"] --> S29["29 Robustness"] --> S30["30 Deliverable"]
```

### III.2 Parameter Cheat Sheet (Starting Values — Always Tune)

| Component | Parameter | Start Value | Note |
| :--- | :--- | :--- | :--- |
| EfficientNMS | `score_threshold` | `0.1` | Keep low boxes for ByteTrack Stage 2 |
| PGIE | `interval` | `0` → `3` | `3` = infer 1 of 4 batches (Path A) |
| nvstreammux | `batched-push-timeout` | `1e6 / fps` µs | 33333 @ 30 FPS, 8333 @ 120 FPS |
| Kalman | `σ_pos`, `σ_vel` | `1/20`, `1/160` | Tuned for ~30 FPS; retune at 120 FPS |
| Gating | χ² 95% (4 DOF / 2 DOF) | `9.4877` / `5.9915` | Gated cost = `1e5`, never `inf` |
| ByteTrack | high / low / new | `0.5` / `0.1` / `0.6` | Paper: `0.6 / 0.1 / 0.7` with YOLOX-X |
| ByteTrack | `match_thresh` | `0.8` | Stage 2 = `0.5`, unconfirmed = `0.7` |
| ByteTrack | `track_buffer` | `30` × fps/30 | = 1 s at any FPS |
| BoT-SORT | `proximity_thresh` / `appearance_thresh` | `0.5` / `0.25` | IoU + embedding fusion gates |
| Re-ID | EMA `α` | `0.9` | Re-normalize after every update |
| Global IDs | accept / defer | `≥ 0.65` / `0.5–0.65` | Calibrate on your footage |
| Events | enter debounce / exit grace | 5 frames / 1 s | Prevents boundary flicker |
| Heatmap | grid / live decay | 1/8 res / `0.98` per s | Weight by dt, not frames |

### III.3 Glossary of New Terms

| Term | Plain-English Meaning |
| :--- | :--- |
| **MOT** | Multi-Object Tracking: giving every object a consistent ID across frames. |
| **SORT / DeepSORT** | Simple Online and Realtime Tracking (Kalman + Hungarian on IoU). DeepSORT adds an appearance embedding. |
| **ByteTrack** | Tracker that also associates *low-confidence* detections in a second stage to survive occlusion. |
| **BoT-SORT** | "Bag of Tricks for SORT": ByteTrack + XYWH Kalman + Camera Motion Compensation + Re-ID fusion. |
| **Re-ID** | Re-Identification: recognizing the same person/vehicle again (across time or cameras) from appearance. |
| **CMC / GMC** | Camera / Global Motion Compensation: estimating and removing the camera's own movement. |
| **PGIE / SGIE** | Primary / Secondary GPU Inference Engine in DeepStream (detector on full frames / classifier or Re-ID on crops). |
| **NvDsBatchMeta** | DeepStream's metadata tree attached to each batched buffer: batch → frames → objects → user meta. |
| **NVMM** | NVIDIA's GPU-resident buffer memory type in DeepStream caps (zero-copy between plugins). |
| **NV12** | 4:2:0 YUV format output by NVDEC: full-res Y plane + half-res interleaved UV plane. |
| **HOTA / IDF1 / MOTA** | Tracking metrics: balanced detection + association / identity consistency / detection-centric accuracy. |
| **Rank-1 / mAP** | Re-ID metrics: top-1 match accuracy / mean average precision over the full ranking. |
| **KDE** | Kernel Density Estimation: smoothing point samples into a continuous density map (heatmap). |
| **Foot Point** | Bottom-center of a bounding box. The object's contact point with the floor, used for zone logic. |

### III.4 Phase 2 Completion Checklist

- [ ] Step 0: NMS re-grafted at 0.1, `max_batch` ≥ 10, NV12 kernel, DeepStream container running
- [ ] Week 5: 4-cam DeepStream app in C++ + Eigen KF (parity-tested) + `interval=3` prediction demo
- [ ] Week 6: `lapjv` + ByteTrack + CMC + BoT-SORT, MOT17 metrics table, live tracker in the probe
- [ ] Week 7: OSNet ONNX/TRT, SGIE embeddings, EMA fusion, gallery benchmark, Cam1 → Cam2 hand-off demo
- [ ] Week 8: Geometry + event engine + heatmaps + WebSocket JSON + annotated RTSP output
- [ ] Wrap-up: Scaling table (incl. Path A 10 × 1080p120), 2 h soak, Docker image, README + 60 s demo
