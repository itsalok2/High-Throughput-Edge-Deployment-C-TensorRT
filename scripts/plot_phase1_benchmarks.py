#!/usr/bin/env python3
"""Generate reproducible Phase 1 benchmark charts for README.md.

Outputs:
  - artifacts/docs/assets/phase1_capstone_benchmark.png
  - artifacts/docs/assets/phase1_cross_gpu_and_pipe_tax.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "docs" / "assets"

# Clean white Chart.js-inspired palette (flat fills, subtle gray grid, dark-gray text)
BG_FIG = "#ffffff"
BG_AX = "#ffffff"
GRID_COLOR = "#e5e7eb"
SPINE_COLOR = "#d1d5db"
TEXT_TITLE = "#1f2937"
TEXT_MAIN = "#374151"
TEXT_MUTED = "#6b7280"

# Flat bar colors inspired by reference
C_CYAN = "#38d9d9"
C_PEACH = "#ffa06e"
C_CORAL = "#ff3b6b"
C_GREEN = "#7ad14c"
C_GREEN_DARK = "#4ea82a"
C_BLUE = "#3b82f6"
C_BLUE_SOFT = "#93c5fd"
C_SAND = "#f6d7a7"


def style_axes(ax):
    ax.set_facecolor(BG_AX)
    ax.tick_params(colors=TEXT_MUTED, labelsize=10, length=4, color=SPINE_COLOR)
    for spine in ("top", "right"):
        ax.spines[spine].set_color(GRID_COLOR)
        ax.spines[spine].set_linewidth(0.8)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(SPINE_COLOR)
        ax.spines[spine].set_linewidth(0.9)
    ax.grid(True, axis="y", linestyle="-", linewidth=0.8, color=GRID_COLOR)
    ax.grid(True, axis="x", linestyle="-", linewidth=0.6, color=GRID_COLOR, alpha=0.6)
    ax.set_axisbelow(True)


def plot_capstone_benchmark(out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6), dpi=200)
    fig.patch.set_facecolor(BG_FIG)

    # --- Left panel: 4-Way Throughput (FPS) ---
    labels = [
        "ONNX Runtime\nFP32 (CPU)",
        "PyTorch\nFP32 (GPU)",
        "C++20 TRT\nFP16",
        "C++20 TRT\nINT8 (Calib)",
    ]
    fps = [25.7, 218.3, 528.4, 587.7]
    sub_tags = [
        "0.12× | IoU 1.000",
        "1.00× | Ref",
        "2.42× | IoU 0.987",
        "2.69× | IoU 0.950",
    ]
    colors = [C_SAND, C_PEACH, C_CYAN, C_GREEN]

    style_axes(ax1)
    x = np.arange(len(labels))
    bars = ax1.bar(x, fps, width=0.56, color=colors, edgecolor="none")

    ax1.axhline(120, color=C_CORAL, linestyle="--", linewidth=1.2, zorder=3)
    ax1.text(
        -0.44, 134, "120 FPS real-time target",
        color=C_CORAL, fontsize=8.8, fontweight="bold", ha="left",
    )

    for bar, val, tag in zip(bars, fps, sub_tags):
        cx = bar.get_x() + bar.get_width() / 2.0
        ax1.text(
            cx, val + 34, f"{val:.1f} FPS",
            ha="center", va="bottom", color=TEXT_TITLE, fontsize=10.5, fontweight="bold",
        )
        ax1.text(
            cx, val + 11, tag,
            ha="center", va="bottom", color=TEXT_MUTED, fontsize=8.5,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, color=TEXT_MAIN, fontsize=9.8)
    ax1.set_ylabel("Throughput (FPS)", color=TEXT_MAIN, fontsize=10.5, fontweight="bold")
    ax1.set_title(
        "1080p → 640 End-to-End Throughput (Higher is Better)",
        color=TEXT_TITLE, fontsize=11.5, fontweight="bold", pad=12,
    )
    ax1.set_ylim(0, 700)

    # --- Right panel: p50 vs p99 Latency (GPU Runtimes) ---
    gpu_labels = ["PyTorch FP32\n(GPU)", "C++20 TRT\nFP16", "C++20 TRT\nINT8 (Calib)"]
    p50 = [4.49, 1.85, 1.63]
    p99 = [6.07, 2.34, 2.27]

    style_axes(ax2)
    x2 = np.arange(len(gpu_labels))
    w = 0.34
    b50 = ax2.bar(x2 - w / 2, p50, width=w, label="p50 (Median)", color=C_CYAN, edgecolor="none")
    b99 = ax2.bar(x2 + w / 2, p99, width=w, label="p99 (Tail)", color=C_GREEN, edgecolor="none")

    ax2.axhline(8.33, color=C_CORAL, linestyle="--", linewidth=1.2, label="120 FPS budget (8.33 ms)")
    ax2.axhline(5.00, color=C_PEACH, linestyle=":", linewidth=1.4, label="Phase 1 p99 SLA (5.00 ms)")

    for bar in b50:
        v = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0, v + 0.13, f"{v:.2f} ms",
            ha="center", va="bottom", color=TEXT_MAIN, fontsize=9.5, fontweight="bold",
        )
    for bar in b99:
        v = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0, v + 0.13, f"{v:.2f} ms",
            ha="center", va="bottom", color=TEXT_TITLE, fontsize=9.5, fontweight="bold",
        )

    ax2.annotate(
        "2.67× tighter p99 vs. PyTorch\n(0.64 ms spread, zero GC stalls)",
        xy=(2 + w / 2, 2.85),
        xytext=(1.22, 6.85),
        ha="center",
        color=TEXT_TITLE,
        fontsize=8.8,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f9fafb", edgecolor=C_GREEN_DARK, linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color=C_GREEN_DARK, lw=1.2, connectionstyle="arc3,rad=-0.15"),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(gpu_labels, color=TEXT_MAIN, fontsize=9.8)
    ax2.set_ylabel("Latency per Frame (ms)", color=TEXT_MAIN, fontsize=10.5, fontweight="bold")
    ax2.set_title(
        "GPU Latency & Tail Stability — p50 vs. p99 (Lower is Better)",
        color=TEXT_TITLE, fontsize=11.5, fontweight="bold", pad=12,
    )
    ax2.set_ylim(0, 9.5)
    ax2.legend(
        loc="upper left", frameon=True, facecolor="#ffffff",
        edgecolor=SPINE_COLOR, labelcolor=TEXT_MAIN, fontsize=8.8,
    )

    fig.suptitle(
        "Phase 1 Capstone Benchmark — 500 Real 1080p Highway Frames (RTX 3050 6GB, Native Debian 13, TRT 10.7)",
        color=TEXT_TITLE, fontsize=12.8, fontweight="bold", y=0.98,
    )
    fig.text(
        0.5, 0.015,
        "Clip: data/highway_alot_car.mp4 (50 unique 1920×1080 frames cycled ×500 after 20 warmup). "
        "ONNX Runtime CPU omitted from right latency axis (p50 = 38.00 ms, p99 = 56.39 ms).",
        ha="center", color=TEXT_MUTED, fontsize=8.5,
    )

    plt.tight_layout(rect=[0.0, 0.045, 1.0, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=BG_FIG)
    plt.close(fig)
    print(f"[+] Saved: {out_path}")


def plot_cross_gpu_and_pipe_tax(out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.9), dpi=200)
    fig.patch.set_facecolor(BG_FIG)

    # --- Left panel: Pure GPU vs Host-Driven Flip (RTX 3050 Native Linux vs RTX 4050 WSL2) ---
    cats = [
        "trtexec FP16\n(Pure GPU)",
        "C++ TRT FP16\n(1080p Real)",
        "Crowd Stress\n(2320×1080)",
        "PyTorch FP32\n(1080p Real)",
    ]
    rtx3050 = [572.4, 528.4, 498.1, 218.3]
    rtx4050 = [971.8, 251.1, 186.6, 38.0]

    style_axes(ax1)
    x = np.arange(len(cats))
    w = 0.36
    b30 = ax1.bar(
        x - w / 2, rtx3050, width=w,
        label="RTX 3050 (sm_86, Native Debian 13, TRT 10.7)",
        color=C_GREEN, edgecolor="none",
    )
    b40 = ax1.bar(
        x + w / 2, rtx4050, width=w,
        label="RTX 4050 (sm_89, WSL2 / WDDM, TRT 11.4)",
        color=C_CYAN, edgecolor="none",
    )

    ax1.axvline(0.5, color="#9ca3af", linestyle="--", linewidth=1.0, alpha=0.9)
    ax1.text(0.0, 1085, "No Host / OS Tax", ha="center", color="#0e7490", fontsize=8.8, fontweight="bold")
    ax1.text(2.0, 1085, "Host-Driven Pipelines (WSL2 /dev/dxg WDDM Tax)", ha="center", color=C_CORAL, fontsize=8.8, fontweight="bold")

    for bar in b30:
        v = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0, v + 18, f"{v:.0f}",
            ha="center", va="bottom", color=TEXT_TITLE, fontsize=9.5, fontweight="bold",
        )
    for bar in b40:
        v = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0, v + 18, f"{v:.0f}",
            ha="center", va="bottom", color=TEXT_TITLE, fontsize=9.5, fontweight="bold",
        )

    ax1.annotate(
        "1.70× faster\nsilicon",
        xy=(0 + w / 2, 972), xytext=(-0.18, 825),
        ha="center", color=TEXT_TITLE, fontsize=8.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f9fafb", edgecolor="#06b6d4", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#06b6d4", lw=1.1, connectionstyle="arc3,rad=-0.15"),
    )
    ax1.annotate(
        "Linux 2.1× faster\n(6.6× vs PyTorch WSL2)",
        xy=(1 - w / 2, 595), xytext=(1.58, 745),
        ha="center", color=TEXT_TITLE, fontsize=8.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f9fafb", edgecolor=C_GREEN_DARK, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_GREEN_DARK, lw=1.2, connectionstyle="arc3,rad=0.15"),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, color=TEXT_MAIN, fontsize=9.5)
    ax1.set_ylabel("Throughput (FPS)", color=TEXT_MAIN, fontsize=10.5, fontweight="bold")
    ax1.set_title(
        "Bare-Metal Linux vs. WSL2/WDDM: Pure GPU vs. Real Pipeline",
        color=TEXT_TITLE, fontsize=11.3, fontweight="bold", pad=12,
    )
    ax1.set_ylim(0, 1160)
    ax1.legend(
        loc="upper right", bbox_to_anchor=(1.0, 0.90), frameon=True,
        facecolor="#ffffff", edgecolor=SPINE_COLOR, labelcolor=TEXT_MAIN, fontsize=8.4,
    )

    # --- Right panel: Resolution Scaling & 4K CPU-Pipe Collapse ---
    res_labels = ["720p\n(2.76 MB)", "1440p\n(11.06 MB)", "4K\n(24.88 MB)"]
    r30_core = [774.3, 353.3, 288.0]  # RTX 3050 INT8 Timer A
    r30_e2e = [388.5, 120.6, 54.1]    # RTX 3050 INT8 True E2E Pipe
    r40_core = [279.1, 210.4, 197.8]  # RTX 4050 FP16 Timer A
    r40_e2e = [130.5, 53.3, 26.8]     # RTX 4050 FP16 True E2E Pipe

    style_axes(ax2)
    xr = np.arange(len(res_labels))
    bw = 0.19
    bars_30c = ax2.bar(xr - 1.5 * bw, r30_core, width=bw, label="RTX 3050 Engine (Timer A, Linux)", color=C_GREEN, edgecolor="none")
    bars_30e = ax2.bar(xr - 0.5 * bw, r30_e2e, width=bw, label="RTX 3050 E2E Pipe (Linux)", color=C_PEACH, edgecolor="none")
    bars_40c = ax2.bar(xr + 0.5 * bw, r40_core, width=bw, label="RTX 4050 Engine (Timer A, WSL2)", color=C_CYAN, edgecolor="none")
    bars_40e = ax2.bar(xr + 1.5 * bw, r40_e2e, width=bw, label="RTX 4050 E2E Pipe (WSL2)", color=C_CORAL, edgecolor="none")

    for group in (bars_30c, bars_30e, bars_40c, bars_40e):
        for bar in group:
            v = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0, v + 12, f"{v:.0f}",
                ha="center", va="bottom", color=TEXT_TITLE, fontsize=8.5, fontweight="bold",
            )

    ax2.annotate(
        "4K CPU-Pipe Collapse:\nLinux: 288 → 54 FPS (5.3×)\nWSL2: 198 → 27 FPS (7.4×)\n(80–85% pixel transport tax)",
        xy=(2 - 0.5 * bw, 110),
        xytext=(1.48, 520),
        ha="center",
        color=TEXT_TITLE,
        fontsize=8.6,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff5f7", edgecolor=C_CORAL, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.2, connectionstyle="arc3,rad=0.15"),
    )

    ax2.set_xticks(xr)
    ax2.set_xticklabels(res_labels, color=TEXT_MAIN, fontsize=9.8)
    ax2.set_ylabel("Throughput (FPS)", color=TEXT_MAIN, fontsize=10.5, fontweight="bold")
    ax2.set_title(
        "Live Video Scaling: Core Engine vs. CPU-Pipe E2E (Test 3)",
        color=TEXT_TITLE, fontsize=11.3, fontweight="bold", pad=12,
    )
    ax2.set_ylim(0, 880)
    ax2.legend(
        loc="upper right", frameon=True, facecolor="#ffffff",
        edgecolor=SPINE_COLOR, labelcolor=TEXT_MAIN, fontsize=8.2,
    )

    fig.suptitle(
        "Cross-GPU & Systems Bottleneck Analysis (Why OS Stack & Zero-Copy VRAM Matter More Than Raw TFLOPS)",
        color=TEXT_TITLE, fontsize=12.6, fontweight="bold", y=0.98,
    )
    fig.text(
        0.5, 0.015,
        "Left: Identical FP16/FP32 models across both machines. Right: Test 3 live NVDEC → bgr24 OS pipe → C++ DoubleBufferedPipeline "
        "(RTX 3050 = INT8; RTX 4050 = FP16).",
        ha="center", color=TEXT_MUTED, fontsize=8.5,
    )

    plt.tight_layout(rect=[0.0, 0.045, 1.0, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=BG_FIG)
    plt.close(fig)
    print(f"[+] Saved: {out_path}")


if __name__ == "__main__":
    plot_capstone_benchmark(OUT_DIR / "phase1_capstone_benchmark.png")
    plot_cross_gpu_and_pipe_tax(OUT_DIR / "phase1_cross_gpu_and_pipe_tax.png")
