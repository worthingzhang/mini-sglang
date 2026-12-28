"""Phase 4: Analytical Decode Memory Traffic Model & INT8 Speedup Boundary Analysis.

Calibrated against real RTX 4090 (GDDR6X 1008 GB/s) Qwen3-8B measurements.
Clearly distinguishes analytical roofline predictions from empirical measurements.
Generates:
  - docs/assets/int8_speedup_heatmap.png
  - docs/assets/kv_vs_weight_traffic.png
  - reports/int8_boundary_analysis.json
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Qwen3-8B exact architecture constants
NUM_LAYERS = 36
NUM_KV_HEADS = 8
HEAD_DIM = 128
WEIGHT_BYTES = 16.38 * (1024**3)  # ~16.38 GiB BF16 weights
KV_BYTES_PER_TOK_BF16 = NUM_LAYERS * 2 * NUM_KV_HEADS * HEAD_DIM * 2  # 147,456 B (144 KiB)
KV_BYTES_PER_TOK_INT8 = (
    NUM_LAYERS * 2 * NUM_KV_HEADS * HEAD_DIM * 1
    + NUM_LAYERS * 2 * NUM_KV_HEADS * 2
)  # 74,880 B (73.125 KiB; 1.56% FP16 scale metadata)

# RTX 4090 (24 GiB GDDR6X, 1008 GB/s theoretical)
RTX4090_PEAK_BW_GBS = 1008.0
RTX4090_USABLE_KV_BUDGET_GIB = 5.0  # 24 GiB - 16.38 GiB weights - ~2.6 GiB activations/CUDA Graph

# Calibrated from real Phase 2 & Benchmark traces (Qwen3-8B @ RTX 4090):
# - GEMM + Norm/Elementwise + Graph launch fixed floor at small/mid B: ~20.9 ms
# - Observed BF16 PagedAttention effective BW at B=16, L=1024: 830.1 GB/s (~82.4% of 1008 GB/s)
# - Observed INT8 PagedAttention effective BW at B=16, L=1024: 469.1 GB/s (due to int8->fp32 dequant ALU)
EMPIRICAL_BASE_FIXED_MS = 20.9
EMPIRICAL_BF16_ATTN_BW_GBS = 830.1
EMPIRICAL_INT8_ATTN_BW_GBS = 469.1
# Per-layer fixed kernel launch + reduction overhead (~15 us/layer * 36 = 0.54 ms)
EMPIRICAL_ATTN_FIXED_MS = 0.54


def predict_decode_tpot_ms(batch_size: int, ctx_len: int, is_int8: bool) -> dict:
    total_tokens = batch_size * ctx_len
    kv_bytes = total_tokens * (KV_BYTES_PER_TOK_INT8 if is_int8 else KV_BYTES_PER_TOK_BF16)
    kv_gib = kv_bytes / (1024**3)
    kv_gb = kv_bytes / 1e9
    weight_gb = WEIGHT_BYTES / 1e9

    # Analytical GDDR6X theoretical floor (100% peak 1008 GB/s)
    theo_floor_ms = ((weight_gb + kv_gb) / RTX4090_PEAK_BW_GBS) * 1000.0

    # Calibrated empirical model (GEMM/Norm fixed + calibrated Triton PagedAttention)
    attn_bw = EMPIRICAL_INT8_ATTN_BW_GBS if is_int8 else EMPIRICAL_BF16_ATTN_BW_GBS
    attn_ms = EMPIRICAL_ATTN_FIXED_MS + (kv_gb / attn_bw) * 1000.0
    # Slight linear GEMM growth with batch size (activations)
    non_attn_ms = EMPIRICAL_BASE_FIXED_MS + 0.04 * batch_size
    pred_tpot_ms = non_attn_ms + attn_ms

    fits_4090 = kv_gib <= RTX4090_USABLE_KV_BUDGET_GIB
    kv_traffic_share = kv_gb / (weight_gb + kv_gb)
    return {
        "batch_size": batch_size,
        "ctx_len": ctx_len,
        "total_kv_tokens": total_tokens,
        "kv_gib": round(kv_gib, 3),
        "fits_4090_5gib_kv": fits_4090,
        "kv_traffic_share_pct": round(kv_traffic_share * 100.0, 2),
        "theo_floor_ms": round(theo_floor_ms, 2),
        "pred_attn_ms": round(attn_ms, 2),
        "pred_tpot_ms": round(pred_tpot_ms, 2),
    }


def main() -> None:
    batches = [1, 4, 8, 16, 32]
    ctxs = [512, 2048, 4096, 8192, 16384]

    grid_data = []
    speedup_mat = np.zeros((len(batches), len(ctxs)))
    bf16_oom_mat = np.zeros((len(batches), len(ctxs)), dtype=bool)
    int8_oom_mat = np.zeros((len(batches), len(ctxs)), dtype=bool)

    for i, b in enumerate(batches):
        for j, l in enumerate(ctxs):
            bf = predict_decode_tpot_ms(b, l, is_int8=False)
            i8 = predict_decode_tpot_ms(b, l, is_int8=True)
            sp = bf["pred_tpot_ms"] / i8["pred_tpot_ms"]
            speedup_mat[i, j] = sp
            bf16_oom_mat[i, j] = not bf["fits_4090_5gib_kv"]
            int8_oom_mat[i, j] = not i8["fits_4090_5gib_kv"]
            grid_data.append({
                "batch_size": b,
                "ctx_len": l,
                "bf16": bf,
                "int8": i8,
                "analytical_speedup": round(sp, 3),
                "bf16_oom_on_4090": not bf["fits_4090_5gib_kv"],
                "int8_oom_on_4090": not i8["fits_4090_5gib_kv"],
            })

    # Calibration check at measured point (B=8, L=340)
    cal_bf = predict_decode_tpot_ms(8, 340, False)
    cal_i8 = predict_decode_tpot_ms(8, 340, True)

    # Crossover point where BF16 KV bytes == Weight bytes (16.38 GiB)
    crossover_tokens_bf16 = int(WEIGHT_BYTES // KV_BYTES_PER_TOK_BF16)
    crossover_tokens_int8 = int(WEIGHT_BYTES // KV_BYTES_PER_TOK_INT8)

    os.makedirs("reports", exist_ok=True)
    os.makedirs("docs/assets", exist_ok=True)

    summary = {
        "hardware": "NVIDIA GeForce RTX 4090 (24 GiB GDDR6X, 1008 GB/s)",
        "model": "Qwen3-8B (36L, 8 KV heads, 128 head_dim, 16.38 GiB BF16 weights)",
        "kv_bytes_per_token_bf16": KV_BYTES_PER_TOK_BF16,
        "kv_bytes_per_token_int8": KV_BYTES_PER_TOK_INT8,
        "kv_compression_ratio": round(KV_BYTES_PER_TOK_BF16 / KV_BYTES_PER_TOK_INT8, 3),
        "crossover_tokens_kv_eq_weight_bf16": crossover_tokens_bf16,
        "crossover_tokens_kv_eq_weight_int8": crossover_tokens_int8,
        "calibration_b8_l340": {
            "measured_bf16_ms": 22.37,
            "measured_int8_ms": 22.11,
            "measured_speedup": round(22.37 / 22.11, 4),
            "predicted_bf16_ms": cal_bf["pred_tpot_ms"],
            "predicted_int8_ms": cal_i8["pred_tpot_ms"],
            "predicted_speedup": round(cal_bf["pred_tpot_ms"] / cal_i8["pred_tpot_ms"], 4),
        },
        "grid": grid_data,
    }
    with open("reports/int8_boundary_analysis.json", "w") as f:
        json.dump(summary, f, indent=2)

    # --- Plot 1: Batch x Context Speedup & OOM Boundary Heatmap ---
    fig, ax = plt.subplots(figsize=(9, 5.5))
    im = ax.imshow(speedup_mat, cmap="YlGnBu", aspect="auto", vmin=1.0, vmax=1.55)
    ax.set_xticks(np.arange(len(ctxs)))
    ax.set_yticks(np.arange(len(batches)))
    ax.set_xticklabels([str(c) for c in ctxs])
    ax.set_yticklabels([str(b) for b in batches])
    ax.set_xlabel("Context Length (tokens)")
    ax.set_ylabel("Batch Size")
    ax.set_title(
        "Qwen3-8B Decode Analytical Speedup (INT8 vs BF16, Calibrated to RTX 4090)\n"
        "Annotating 24 GiB RTX 4090 Feasibility (5.0 GiB KV Budget)"
    )

    for i in range(len(batches)):
        for j in range(len(ctxs)):
            sp = speedup_mat[i, j]
            if bf16_oom_mat[i, j] and not int8_oom_mat[i, j]:
                txt = f"{sp:.2f}x*\n(BF16 OOM\nINT8 OK!)"
                color = "#b91c1c"
            elif bf16_oom_mat[i, j] and int8_oom_mat[i, j]:
                txt = f"{sp:.2f}x*\n(Both OOM\non 24GB)"
                color = "#4b5563"
            else:
                txt = f"{sp:.2f}x"
                color = "white" if sp > 1.32 else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5, fontweight="bold", color=color)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Analytical Decode Speedup (BF16 TPOT / INT8 TPOT)")
    plt.tight_layout()
    plt.savefig("docs/assets/int8_speedup_heatmap.png", dpi=160)
    plt.close()

    # --- Plot 2: Weight vs KV Traffic Crossover Curve ---
    tot_toks = np.array([1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144])
    kv_bf16_gb = tot_toks * KV_BYTES_PER_TOK_BF16 / 1e9
    kv_int8_gb = tot_toks * KV_BYTES_PER_TOK_INT8 / 1e9
    w_gb = np.full_like(kv_bf16_gb, WEIGHT_BYTES / 1e9)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(tot_toks / 1024, w_gb, "--", color="#6b7280", linewidth=2, label="BF16 Model Weights (17.59 GB)")
    ax.plot(tot_toks / 1024, kv_bf16_gb, "o-", color="#ef4444", linewidth=2, label="BF16 KV Cache Read (144 KiB/tok)")
    ax.plot(tot_toks / 1024, kv_int8_gb, "s-", color="#2563eb", linewidth=2, label="INT8 KV Cache Read (73.1 KiB/tok)")
    ax.axvline(crossover_tokens_bf16 / 1024, color="#ef4444", linestyle=":", alpha=0.7)
    ax.text(
        crossover_tokens_bf16 / 1024 + 4, 24,
        f"BF16 KV = Weights\n({crossover_tokens_bf16:,} tokens)",
        color="#b91c1c", fontsize=8.5, fontweight="bold",
    )
    ax.set_xlabel("Total Active KV Tokens Across Batch (B × Context Length, in K tokens)")
    ax.set_ylabel("Memory Read per Decode Step (GB)")
    ax.set_title("Qwen3-8B Decode Memory Traffic: Weights vs KV Cache")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("docs/assets/kv_vs_weight_traffic.png", dpi=160)
    plt.close()

    print(json.dumps(summary["calibration_b8_l340"], indent=2))
    print(f"BF16 KV == Weight crossover: {crossover_tokens_bf16:,} active tokens")
    print(f"INT8 KV == Weight crossover: {crossover_tokens_int8:,} active tokens")
    print("Saved charts -> docs/assets/int8_speedup_heatmap.png, docs/assets/kv_vs_weight_traffic.png")


if __name__ == "__main__":
    main()
