# Step 9 Explained: Inverse Affine Letterbox Geometry (From Scratch)

This note breaks down **why** `AffineMatrix` exists in [cuda_preprocess.cuh](file:///home/vpatrol/Desktop/High-Throughput%20Edge%20Deployment%20%26%20C%2B%2B%20TensorRT/1_learning/include/preprocess/cuda_preprocess.cuh), **how** letterboxing works with real numbers, and **what every single term** inside `v[0..5]` means.

---

## 1. What Are We Trying to Do? (Letterboxing)

* Your camera gives a wide photo: **`1920 × 1080`**.
* YOLO only accepts a square: **`640 × 640`**.

If we simply squish `1920×1080` into `640×640`, people and cars look stretched/skinny and detection accuracy drops. Instead, we **shrink it proportionally** until it fits inside `640×640`:

* Width fit ratio: `640 / 1920 = 0.3333`
* Height fit ratio: `640 / 1080 = 0.5926`
* Pick the **smaller** one (**`scale = 0.3333`**) so neither side overflows:
  * New width = `1920 × 0.3333 = 640`
  * New height = `1080 × 0.3333 = 360`

Now we have a `640 × 360` photo inside a `640 × 640` square. That leaves `280` empty rows (`640 - 360`).  
To center the photo, we split the empty space equally: **140 gray rows on top** (`oy = 140`) and **140 gray rows on bottom**. (`ox = 0` because the width already fills all 640 pixels).

```text
+--------------------+  y = 0
|   140 gray rows    |
+--------------------+  y = 140  (oy)
|                    |
|   640 x 360 photo  |
|                    |
+--------------------+  y = 500
|   140 gray rows    |
+--------------------+  y = 640
```

---

## 2. Why "Inverse"? (The Paint-by-Numbers Analogy)

Imagine you have `409,600` tiny GPU workers (`640 × 640`), and you want them to paint the output canvas.

### Approach A: Forward Mapping (Start from the `1920×1080` photo)
A worker stands on pixel `(300, 300)` in the big photo and calculates where it lands in the small canvas:

```text
y_dst = (300 × 0.3333) + 140 = 240
```

**Why this breaks on a GPU:**
1. **Write Collisions:** Pixel `(300, 300)`, `(301, 300)`, and `(300, 301)` **all land on the same spot `(100, 240)`**. When thousands of GPU threads try to write to the exact same pixel at the exact same time, they overwrite each other (a race condition).
2. **Black Holes (when upscaling):** If your input is smaller than `640×640`, some output pixels are never landed on, leaving empty black dots.

### Approach B: Inverse Mapping (Start from the `640×640` output canvas)
Instead, we assign **1 worker to each empty pixel `(x_dst, y_dst)` in the `640×640` output**.  
Each worker asks: *"What color should I paint myself? Let me look backward into the `1920×1080` photo."*

To go backward, we just **reverse** the forward formula:
* **Forward was:** `y_dst = (y_src × 0.3333) + 140`
* **Reverse it:** `y_src = (y_dst - 140) / 0.3333`

Test it with two workers:
1. **Worker at `y_dst = 240` (inside the photo):**  
   `y_src = (240 - 140) / 0.3333 = 300`.  
   It reads pixel `y = 300` from the `1920×1080` photo and paints itself that color.
2. **Worker at `y_dst = 50` (inside the top gray bar):**  
   `y_src = (50 - 140) / 0.3333 = -270`.  
   Negative means *"outside the original photo!"* So the worker paints itself **gray** (`114 / 255`).

**Result:** Every output pixel has **one dedicated owner**. Zero write collisions, zero holes!

---

## 3. Breaking Down `AffineMatrix` and Every Individual Term

First, rewrite the reverse formula by splitting the fraction:

$$x_{\text{src}} = \frac{x_{\text{dst}} - o_x}{\text{scale}} = \left(\frac{1}{\text{scale}}\right) \cdot x_{\text{dst}} + \left(\frac{-o_x}{\text{scale}}\right)$$

$$y_{\text{src}} = \frac{y_{\text{dst}} - o_y}{\text{scale}} = \left(\frac{1}{\text{scale}}\right) \cdot y_{\text{dst}} + \left(\frac{-o_y}{\text{scale}}\right)$$

### What is an Affine Matrix in 2D?
In math, a 2D affine matrix is a **2×3 table of 6 numbers** (`float v[6]`) that transforms any point `(x, y)` into a new point:

```text
[ v[0]  v[1]  v[2] ]   [ x_dst ]     x_src = v[0]*x_dst + v[1]*y_dst + v[2]
[ v[3]  v[4]  v[5] ] × [ y_dst ]  =  y_src = v[3]*x_dst + v[4]*y_dst + v[5]
                       [   1   ]
```

### Term-by-Term Breakdown

| Term | Code | Value in our `1920×1080 → 640×640` example | Meaning in Plain English |
| :--- | :--- | :--- | :--- |
| **`scale`** | `fminf(dst_w/src_w, dst_h/src_h)` | `0.3333` (`1/3`) | How much we shrunk the original photo to fit inside `640×640` without stretching. |
| **`ox`** | `(dst_w - scale * src_w) * 0.5f` | `0.0` | Horizontal padding (gray bar width on the left side). |
| **`oy`** | `(dst_h - scale * src_h) * 0.5f` | `140.0` | Vertical padding (gray bar height on the top). |
| **`v[0]`** | `1.0f / scale` | `3.0` | **Inverse X Zoom:** Every 1 pixel step right in the `640×640` output equals 3 pixels right in the `1920×1080` input. |
| **`v[1]`** | `0.0f` | `0.0` | **X-from-Y Tilt (Shear/Rotation):** `0` because we are not rotating or tilting the image—moving down (`y_dst`) does not change `x_src`. |
| **`v[2]`** | `-ox / scale` | `0.0` | **Inverse X Shift:** Removes the left gray bar offset and scales it back into `1920×1080` coordinates. |
| **`v[3]`** | `0.0f` | `0.0` | **Y-from-X Tilt (Shear/Rotation):** `0` because we are not rotating or tilting the image—moving right (`x_dst`) does not change `y_src`. |
| **`v[4]`** | `1.0f / scale` | `3.0` | **Inverse Y Zoom:** Every 1 pixel step down in the `640×640` output equals 3 pixels down in the `1920×1080` input. |
| **`v[5]`** | `-oy / scale` | `-420.0` (`-140 / 0.3333`) | **Inverse Y Shift:** Subtracts the 140-pixel top gray bar (scaled by 3 = 420 input pixels) so `y_dst = 140` maps cleanly to `y_src = 0` (the very top edge of the real photo!). |

### Why Pre-Compute `v[0..5]` on the CPU?
1. **No slow division on the GPU:** Division (`/` ) takes many more clock cycles on a GPU than multiplication (`*`). By computing `1.0f / scale` and `-oy / scale` **once on the CPU**, all `409,600` GPU threads only do one super-fast **multiply-add**:
   ```cpp
   float x_src = matrix.v[0] * x_dst + matrix.v[2];
   float y_src = matrix.v[4] * y_dst + matrix.v[5];
   ```
2. **One tiny struct:** Passing `AffineMatrix` (just 6 floats = 24 bytes) into the CUDA kernel is clean, fast, and reusable.
