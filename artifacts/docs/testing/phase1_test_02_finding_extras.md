# Phase 1 — Test 2 Extra Notes & Intuitions

---

## 1. If `images` Was Clipped at `0.45`, Why Reuse `artifacts/calibration.cache`?

### The Question
> During Test 2, `artifacts/calibration.cache` gave the input wire (`images`) a bad max value of **`0.45`**. If the input got clipped at `0.45`, doesn't that mean the histograms for all the deeper layers (`model.1` → `model.21`) were also built from bad, clipped numbers—so why should we reuse the same `calibration.cache`?

### The Short Answer: **No — calibration does NOT clip anything while running the forward pass.**

TensorRT calibration happens in **two separate stages**:

```text
STAGE 1: Forward Pass (232 frames) — 100% PURE FP32, ZERO CLIPPING
  images [0.0..1.0] ──► model.0 (FP32) ──► model.1 (FP32) ──► ... ──► model.22 (FP32)
       │                    │                  │                         │
   [record hist]        [record hist]      [record hist]             [record hist]
   (watch only)         (watch only)       (watch only)              (watch only)

STAGE 2: Pick Scales (post-processing) — SOLVED INDEPENDENTLY PER WIRE
  hist(images)           ──► KL-div ──► writes "images: 0.4500"            (BAD!)
  hist(model.1..21)      ──► KL-div ──► writes "model.1..21: ..."          (built from clean 0..1 FP32!)
  hist(Sigmoid_output_0) ──► KL-div ──► writes "Sigmoid_output_0: 0.2780"  (BAD!)
```

1. **In Stage 1**, the full, un-clipped `0.0 .. 1.0` pixels flowed through every layer in **pure FP32**. TensorRT only sat on the side and recorded histograms—it did **not** apply the `0.45` cap yet.
2. **In Stage 2**, TensorRT looked at each wire's histogram **one by one** and picked a scale for that wire independently.
3. So the bad `0.45` scale on `images` was **never fed into `model.1` during calibration**. It only clipped bright pixels later at **runtime**, when the built INT8 engine actually ran.

---

### Where Your Intuition *Is* Still Right (Remember This!)

Even though `images` wasn't clipped during calibration, **the gray `114/255` letterbox bars still physically existed in 43.75% of every `16:9` calibration image**:

* On the raw `images` wire, almost half the picture is one exact constant (`0.4471`), which creates a giant spike and fools KL-divergence into cutting off everything above `0.45`.
* Inside early layers (`model.1` → `model.4`), those same gray bars still cover ~40% of the feature map. It is usually much less severe there (because Conv + BatchNorm + SiLU spread numbers out), **but** KL-divergence can still slightly over-clip rare bright peaks when every calibration image is `16:9`.

---

### How to Test It Properly (One Variable at a Time)

1. **Step A — Reuse `calibration.cache` first** and pin only the broken boundaries (`images`/`model.0` + `model.22`/NMS surgery) to FP16/FP32.
   * If **Recall jumps to `97–99%+` and IoU hits `>= 0.92`**, that proves `model.1` → `model.21` scales in the cache were clean and the boundary wires were the real culprit.
2. **Step B — Only if Recall or IoU is still low**, delete `calibration.cache` and fix the calibration itself (e.g., switch to `IInt8MinMaxCalibrator` or mix in square/non-`16:9` COCO images so gray bars don't dominate the histograms).

> **Rule of Thumb:** Change **one thing at a time** during debugging. That way you *know* what fixed the bug instead of guessing.
