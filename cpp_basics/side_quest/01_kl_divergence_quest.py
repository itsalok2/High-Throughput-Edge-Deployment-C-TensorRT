"""
Side Quest 01: KL Divergence — From Scratch to TensorRT INT8 Calibration
========================================================================

Real-world connection:
  When NVIDIA TensorRT converts an FP32 neural network (like YOLOv8) to INT8,
  it has to pick a clipping threshold `T` for each layer's activations:
    - Too large `T` -> wastes INT8 precision on rare outliers (bins too wide).
    - Too small `T` -> clips important activations (saturation error).

  TensorRT's `IInt8EntropyCalibrator2` solves this by searching for the
  threshold `T` that MINIMIZES the KL Divergence D_KL(P || Q) between:
    - P: the true FP32 activation distribution
    - Q: the quantized INT8 approximation

Your mission (3 stages):
  Stage 1: Implement `kl_divergence(p, q)` from scratch.
  Stage 2: Explore why KL divergence is asymmetric (P || Q != Q || P).
  Stage 3: Implement `find_optimal_threshold(...)` to calibrate INT8 quantization
           just like TensorRT does, and visualize the result!

Run this script anytime to check your progress:
  python3 cpp_basics/side_quest/01_kl_divergence_quest.py
"""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")  # Safe for headless/terminal runs; saves plot to PNG
import matplotlib.pyplot as plt


# =============================================================================
# STAGE 1: Implement KL Divergence from scratch
# =============================================================================
def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """
    Compute the Kullback-Leibler divergence D_KL(P || Q) in nats (natural log):

        D_KL(P || Q) = sum_i  P(i) * ln( P(i) / Q(i) )

    Steps to implement:
      1. Convert `p` and `q` to float64 numpy arrays.
      2. Normalize both so they sum to 1.0 (turning counts/weights into probabilities).
         Hint: p = p / np.sum(p)
      3. Handle zeros safely!
         - Wherever P(i) == 0, that bin contributes 0 to the sum (0 * ln(0) = 0).
         - Wherever P(i) > 0, Q(i) might be 0 -> clip Q with `np.maximum(q, eps)`
           (or add `eps` and re-normalize) so you never divide by zero or take ln(0).
      4. Compute and return the scalar float: sum( p[mask] * np.log(p[mask] / q[mask]) )
         where `mask = p > 0`.
    """
    # TODO (Stage 1): Replace the line below with your implementation!

    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / np.sum(p)
    q = q / np.sum(q)

    mask = p > 0
    q_safe = np.maximum(q[mask], eps)
    log_ratio = np.log(p[mask] / q_safe)
    return float(np.sum(p[mask] * log_ratio))


def run_stage_1_checks() -> bool:
    print("\n--- Stage 1: Core KL Divergence Checks ---")
    p = np.array([0.4, 0.3, 0.2, 0.1])
    q = np.array([0.25, 0.25, 0.25, 0.25])

    # 1. Identical distributions must have 0 divergence
    same = kl_divergence(p, p)
    assert np.isclose(same, 0.0, atol=1e-9), f"Expected 0.0 for D_KL(P||P), got {same}"
    print(f"  [PASS] D_KL(P || P) = {same:.6f} (zero information loss!)")

    # 2. Known value check (also tests unnormalized input counts!)
    val = kl_divergence(p * 100.0, q * 50.0)
    expected = 0.10644013881842764
    assert np.isclose(val, expected, atol=1e-5), f"Expected ~{expected:.6f}, got {val:.6f}"
    print(f"  [PASS] D_KL(P || Q) = {val:.6f} (matches analytical value)")

    # 3. Zero-handling check (P has a 0 entry, Q has a 0 entry)
    p_zero = np.array([0.5, 0.5, 0.0])
    q_zero = np.array([0.5, 0.5, 0.0])
    val_zero = kl_divergence(p_zero, q_zero)
    assert np.isclose(val_zero, 0.0, atol=1e-9), f"Expected 0.0 with shared zeros, got {val_zero}"
    print(f"  [PASS] Zero bins handled cleanly: {val_zero:.6f}")
    return True


# =============================================================================
# STAGE 2: Feel the Asymmetry — Why D_KL(P || Q) != D_KL(Q || P)
# =============================================================================
def compare_asymmetry() -> tuple[float, float]:
    """
    Imagine a sensor/activation distribution `P` that has a rare outlier spike
    in bin 4, while your simple model `Q` almost ignores bin 4:

        P = [0.45, 0.35, 0.10, 0.02, 0.08]   # True distribution (has outlier!)
        Q = [0.49, 0.39, 0.10, 0.019, 0.001] # Model that underestimates outlier

    TODO (Stage 2):
      Compute BOTH:
        - forward_kl = kl_divergence(P, Q)   # "How much surprise if reality is P, model is Q?"
        - reverse_kl = kl_divergence(Q, P)   # "How much surprise if reality is Q, model is P?"
      Return (forward_kl, reverse_kl).

    Observe which one is MUCH bigger and think about why!
    """
    P = np.array([0.45, 0.35, 0.10, 0.02, 0.08])
    Q = np.array([0.49, 0.39, 0.10, 0.019, 0.001])

    forward_kl = kl_divergence(P, Q)
    reverse_kl = kl_divergence(Q, P)
    return forward_kl, reverse_kl


def run_stage_2_checks() -> bool:
    print("\n--- Stage 2: Asymmetry Check ---")
    fwd, rev = compare_asymmetry()
    assert fwd > rev * 2.0, f"Expected forward KL ({fwd:.4f}) to be much larger than reverse KL ({rev:.4f})"
    print(f"  [PASS] Forward D_KL(P || Q) = {fwd:.4f} nats")
    print(f"  [PASS] Reverse D_KL(Q || P) = {rev:.4f} nats")
    print("  Insight: Missing a real event (P=0.08, Q=0.001) hurts D_KL(P||Q) heavily!")
    return True


# =============================================================================
# STAGE 3: Real-World Boss Fight — TensorRT INT8 Entropy Calibration
# =============================================================================
def generate_fake_relu_activations(n_samples: int = 200_000, seed: int = 42) -> np.ndarray:
    """
    Simulates FP32 activations from a CNN layer (like YOLOv8 Conv+SiLU/ReLU):
    99% of values sit nicely in [0, 4], while ~1% are rare high-magnitude outliers up to ~18.
    """
    rng = np.random.default_rng(seed)
    main_body = rng.gamma(shape=2.0, scale=0.8, size=int(n_samples * 0.99))
    outliers = rng.uniform(low=6.0, high=18.0, size=int(n_samples * 0.01))
    return np.concatenate([main_body, outliers])


def quantize_histogram_to_int8(hist: np.ndarray, threshold_bin: int, num_quant_bins: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """
    Given a fine-grained FP32 histogram `hist` (e.g., 2048 bins) and a candidate
    clipping bin `threshold_bin` (where threshold_bin >= num_quant_bins):

      1. Build reference distribution `P`:
         - Keep bins [0 : threshold_bin]
         - Fold all clipped outlier mass `hist[threshold_bin:]` into the last bin `P[-1]`
           (just like saturating/clamping activations above T!).

      2. Build quantized distribution `Q` (with the same length as `P`):
         - Merge the `threshold_bin` fine bins into `num_quant_bins` (128) coarse INT8 bins.
         - Expand each coarse bin back evenly across only the NON-ZERO fine bins inside it
           (this is NVIDIA TensorRT's exact expansion trick from the 2017 GTC INT8 talk!).

    Returns (P, Q) ready to be passed into `kl_divergence(P, Q)`.
    (Helper provided for you so you can focus on the calibration search!)
    """
    # 1. Reference distribution P with saturation at threshold_bin
    P = hist[:threshold_bin].astype(np.float64).copy()
    P[-1] += np.sum(hist[threshold_bin:])

    # 2. Quantize unclipped `hist[:threshold_bin]` into `num_quant_bins` and expand back
    #    (Using hist instead of P means clipping too early creates a mismatch at the tail!)
    Q = np.zeros_like(P, dtype=np.float64)
    edges = np.linspace(0, threshold_bin, num_quant_bins + 1, dtype=int)
    for b in range(num_quant_bins):
        start, end = edges[b], edges[b + 1]
        if start == end:
            continue
        slice_h = hist[start:end].astype(np.float64)
        non_zero_count = np.count_nonzero(slice_h)
        if non_zero_count > 0:
            avg_val = np.sum(slice_h) / non_zero_count
            Q[start:end] = np.where(slice_h > 0, avg_val, 0.0)

    return P, Q


def find_optimal_threshold(
    activations: np.ndarray,
    num_hist_bins: int = 2048,
    num_quant_bins: int = 128,
    step: int = 16,
) -> tuple[float, list[float], list[float]]:
    """
    TensorRT-style INT8 calibration loop!

    Steps to implement:
      1. Compute a fine histogram of `activations` using `np.histogram(activations, bins=num_hist_bins)`.
         hist, bin_edges = np.histogram(activations, bins=num_hist_bins)
      2. Sweep `threshold_bin` from `num_quant_bins` to `num_hist_bins` in increments of `step`:
           for t_bin in range(num_quant_bins, num_hist_bins + 1, step):
             - Call `P, Q = quantize_histogram_to_int8(hist, t_bin, num_quant_bins)`
             - Compute `div = kl_divergence(P, Q)`
             - Record the threshold value `bin_edges[t_bin]` in `thresholds`
             - Record `div` in `divergences`
      3. Find the threshold with the MINIMUM KL divergence (`best_threshold`).
      4. Return `(best_threshold, thresholds, divergences)`.
    """
    hist, bin_edges = np.histogram(activations, bins = num_hist_bins)
    threshold, divergences = [], []
    for t_bin in range(num_quant_bins, num_hist_bins + 1, step):
      P, Q = quantize_histogram_to_int8(hist, t_bin, num_quant_bins)
      threshold.append(float(bin_edges[t_bin]))
      divergences.append(kl_divergence(P, Q))
    best_idx = int(np.argmin(divergences))
    return threshold[best_idx], threshold, divergences


def run_stage_3_boss_fight() -> None:
    print("\n--- Stage 3: TensorRT INT8 Calibration Boss Fight ---")
    activations = generate_fake_relu_activations()
    naive_max_threshold = float(np.max(activations))

    best_T, thresholds, divergences = find_optimal_threshold(activations)
    min_kl = min(divergences)

    print(f"  [PASS] Naive max-abs threshold : T = {naive_max_threshold:.2f}")
    print(f"  [PASS] KL-optimal INT8 threshold: T* = {best_T:.2f} (min D_KL = {min_kl:.5f} nats)")
    print(f"  Precision gain: INT8 step size shrinks from {naive_max_threshold/127:.4f} -> {best_T/127:.4f} "
          f"({naive_max_threshold/best_T:.1f}x finer resolution!)")

    # Save visualization
    out_path = Path(__file__).parent / "kl_calibration_result.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.hist(activations, bins=120, density=True, color="#4C78A8", alpha=0.8, label="FP32 activations")
    ax1.axvline(naive_max_threshold, color="#E45756", linestyle="--", linewidth=2,
                label=f"Naive Max T={naive_max_threshold:.1f}")
    ax1.axvline(best_T, color="#54A24B", linestyle="-", linewidth=2.5,
                label=f"KL-Optimal T*={best_T:.1f}")
    ax1.set_title("FP32 Activation Distribution (with 1% Outliers)")
    ax1.set_xlabel("Activation Value")
    ax1.set_ylabel("Density")
    ax1.set_yscale("log")
    ax1.legend()

    ax2.plot(thresholds, divergences, color="#4C78A8", linewidth=2)
    ax2.scatter([best_T], [min_kl], color="#54A24B", s=100, zorder=5,
                label=f"Optimal T*={best_T:.2f}\nD_KL={min_kl:.4f}")
    ax2.set_title("TensorRT INT8 Calibration: D_KL(P || Q) vs Threshold T")
    ax2.set_xlabel("Clipping Threshold T")
    ax2.set_ylabel("KL Divergence (nats)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    print(f"  [SAVED] Plot written to: {out_path}")


if __name__ == "__main__":
    print("=== Side Quest 01: KL Divergence ===")
    try:
        run_stage_1_checks()
        run_stage_2_checks()
        run_stage_3_boss_fight()
        print("\nAll 3 stages complete! You just rebuilt TensorRT's INT8 entropy calibrator.")
    except NotImplementedError as e:
        print(f"\n[NEXT TODO] {e}")
        print("Open cpp_basics/side_quest/01_kl_divergence_quest.py and implement that function!")
