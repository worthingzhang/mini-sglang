"""Phase 4 (Audited & Corrected): Analytical Decode Memory Traffic Model & INT8 Speedup Boundary.

Fixes all unit & modeling rigor issues:
  - Strictly separates decimal GB (10^9 B) from binary GiB (2^30 B).
  - Uses exact Qwen3-8B official weights = 16,381,470,720 Bytes (16.381 GB / 15.256 GiB).
  - Subtracts sparse `embed_tokens` (1,244,659,712 B; only B rows read during Decode) ->
    exact Active Decode Weights = 15,136,811,008 Bytes (15.137 GB / 14.097 GiB),
    covering 36 Transformer layers (13,892,143,104 B) + final norm (8,192 B) + lm_head (1,244,659,712 B).
  - Exact BF16 KV = 147,456 B/token (144 KiB); INT8 KV + FP16 scale = 74,880 B/token (73.125 KiB).
  - Exact BF16 Active-Weight == KV crossover = 102,653 tokens (INT8 = 202,148 tokens).
  - Strictly separates in-sample calibration from out-of-sample validation on independent shapes.
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Exact Qwen3-8B byte counts (verified from config: 36L, H=4096, I=12288, Hq=32, Hkv=8, D=128, V=151936)
NUM_LAYERS = 36
NUM_KV_HEADS = 8
HEAD_DIM = 128

OFFICIAL_TOTAL_WEIGHT_BYTES = 16_381_470_720       # 16.381 GB = 15.256 GiB
EMBED_TOKENS_BYTES = 151_936 * 4096 * 2            # 1,244,659,712 B (sparse lookup in Decode!)
ACTIVE_DECODE_WEIGHT_BYTES = OFFICIAL_TOTAL_WEIGHT_BYTES - EMBED_TOKENS_BYTES  # 15,136,811,008 B (15.137 GB / 14.097 GiB)

KV_BYTES_PER_TOK_BF16 = NUM_LAYERS * 2 * NUM_KV_HEADS * HEAD_DIM * 2  # 147,456 B/tok (144.000 KiB)
KV_BYTES_PER_TOK_INT8 = (
    NUM_LAYERS * 2 * NUM_KV_HEADS * HEAD_DIM * 1
    + NUM_LAYERS * 2 * NUM_KV_HEADS * 2
)  # 74,880 B/tok (73.125 KiB; 1.56% FP16 scale overhead)

# RTX 4090 (24 GiB = 25.77 GB GDDR6X, 1008 GB/s decimal peak bandwidth)
RTX4090_PEAK_BW_GBS = 1008.0
# Usable KV budget on 24 GiB RTX 4090: 24.0 GiB - 15.26 GiB weights - ~2.74 GiB activations/CUDA Graph ≈ 6.0 GiB
RTX4090_USABLE_KV_BUDGET_BYTES = 6 * (1024**3)  # 6.0 GiB = 6,442,450,944 B

# Model parameters calibrated ONLY from B=8, L=340 and B=16, L=1024 single-op measurements
CALIBRATED_NON_ATTN_MS = 20.6
CALIBRATED_BF16_ATTN_BW_GBS = 830.1
CALIBRATED_INT8_ATTN_BW_GBS = 469.1
CALIBRATED_ATTN_FIXED_MS = 0.54


def predict_decode_tpot_ms(batch_size: int, ctx_len: int, is_int8: bool) -> dict:
    total_tokens = batch_size * ctx_len
    # Sparse embedding read for B tokens is tiny (B * 8192 B), included for completeness
    active_w_bytes = ACTIVE_DECODE_WEIGHT_BYTES + batch_size * 4096 * 2
    kv_bytes = total_tokens * (KV_BYTES_PER_TOK_INT8 if is_int8 else KV_BYTES_PER_TOK_BF16)

    # Decimal GB (10^9 B) for bandwidth division against 1008 GB/s
    active_w_gb = active_w_bytes / 1e9
    kv_gb = kv_bytes / 1e9
    # Binary GiB (2^30 B) for VRAM capacity checks
    kv_gib = kv_bytes / (1024**3)

    theo_floor_ms = ((active_w_gb + kv_gb) / RTX4090_PEAK_BW_GBS) * 1000.0

    attn_bw = CALIBRATED_INT8_ATTN_BW_GBS if is_int8 else CALIBRATED_BF16_ATTN_BW_GBS
    attn_ms = CALIBRATED_ATTN_FIXED_MS + (kv_gb / attn_bw) * 1000.0
    non_attn_ms = CALIBRATED_NON_ATTN_MS + 0.04 * batch_size
    pred_tpot_ms = non_attn_ms + attn_ms

    fits_4090 = kv_bytes <= RTX4090_USABLE_KV_BUDGET_BYTES
    kv_traffic_share = kv_bytes / (active_w_bytes + kv_bytes)
    return {
        "batch_size": batch_size,
        "ctx_len": ctx_len,
        "total_kv_tokens": total_tokens,
        "kv_gib": round(kv_gib, 3),
        "kv_gb": round(kv_gb, 3),
        "fits_4090_6gib_kv": fits_4090,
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
            bf16_oom_mat[i, j] = not bf["fits_4090_6gib_kv"]
            int8_oom_mat[i, j] = not i8["fits_4090_6gib_kv"]
            grid_data.append({
                "batch_size": b,
                "ctx_len": l,
                "bf16": bf,
                "int8": i8,
                "analytical_speedup": round(sp, 3),
                "bf16_oom_on_4090_6gib": not bf["fits_4090_6gib_kv"],
                "int8_oom_on_4090_6gib": not i8["fits_4090_6gib_kv"],
            })

    crossover_active_bf16 = ACTIVE_DECODE_WEIGHT_BYTES // KV_BYTES_PER_TOK_BF16
    crossover_active_int8 = ACTIVE_DECODE_WEIGHT_BYTES // KV_BYTES_PER_TOK_INT8
    crossover_total_bf16 = OFFICIAL_TOTAL_WEIGHT_BYTES // KV_BYTES_PER_TOK_BF16

    # Check if independent ablation results exist for out-of-sample validation
    oos_validation = "Pending (run scripts/run_ablation_v0_v4.py)"
    if os.path.exists("reports/ablation_v0_v4.json"):
        with open("reports/ablation_v0_v4.json") as f:
            ablation = json.load(f)
        by_key = {(r["variant"], r["batch_size"], r["ctx_len"]): r for r in ablation if r.get("status") == "OK"}
        oos_rows = []
        for b in batches:
            for l in ctxs:
                v3 = by_key.get(("V3_bf16_triton_cg", b, l))
                v4 = by_key.get(("V4_int8_triton_cg", b, l))
                if v3 and v4:
                    p_bf = predict_decode_tpot_ms(b, l, False)["pred_tpot_ms"]
                    p_i8 = predict_decode_tpot_ms(b, l, True)["pred_tpot_ms"]
                    oos_rows.append({
                        "batch_size": b,
                        "ctx_len": l,
                        "measured_bf16_ms": v3["tpot_ms_median"],
                        "pred_bf16_ms": p_bf,
                        "bf16_rel_err_pct": round(abs(p_bf - v3["tpot_ms_median"]) / v3["tpot_ms_median"] * 100.0, 2),
                        "measured_int8_ms": v4["tpot_ms_median"],
                        "pred_int8_ms": p_i8,
                        "int8_rel_err_pct": round(abs(p_i8 - v4["tpot_ms_median"]) / v4["tpot_ms_median"] * 100.0, 2),
                        "measured_speedup": round(v3["tpot_ms_median"] / v4["tpot_ms_median"], 3),
                        "pred_speedup": round(p_bf / p_i8, 3),
                    })
        if oos_rows:
            oos_validation = oos_rows

    os.makedirs("reports", exist_ok=True)
    os.makedirs("docs/assets", exist_ok=True)

    summary = {
        "hardware": "NVIDIA GeForce RTX 4090 (24 GiB GDDR6X, 1008 GB/s decimal peak)",
        "model_weights": {
            "official_total_bytes": OFFICIAL_TOTAL_WEIGHT_BYTES,
            "official_total_gb": round(OFFICIAL_TOTAL_WEIGHT_BYTES / 1e9, 3),
            "official_total_gib": round(OFFICIAL_TOTAL_WEIGHT_BYTES / (1024**3), 3),
            "embed_tokens_bytes": EMBED_TOKENS_BYTES,
            "active_decode_bytes": ACTIVE_DECODE_WEIGHT_BYTES,
            "active_decode_gb": round(ACTIVE_DECODE_WEIGHT_BYTES / 1e9, 3),
            "active_decode_gib": round(ACTIVE_DECODE_WEIGHT_BYTES / (1024**3), 3),
        },
        "kv_per_token": {
            "bf16_bytes": KV_BYTES_PER_TOK_BF16,
            "int8_bytes_with_fp16_scale": KV_BYTES_PER_TOK_INT8,
            "compression_ratio": round(KV_BYTES_PER_TOK_BF16 / KV_BYTES_PER_TOK_INT8, 3),
        },
        "crossover_active_decode_tokens": {
            "bf16": int(crossover_active_bf16),
            "int8": int(crossover_active_int8),
            "bf16_if_including_full_embed": int(crossover_total_bf16),
        },
        "out_of_sample_validation": oos_validation,
        "grid": grid_data,
    }
    with open("reports/int8_boundary_analysis.json", "w") as f:
        json.dump(summary, f, indent=2)

    # --- Plot 1: Heatmap ---
    fig, ax = plt.subplots(figsize=(9.2, 5.5))
    im = ax.imshow(speedup_mat, cmap="YlGnBu", aspect="auto", vmin=1.0, vmax=1.55)
    ax.set_xticks(np.arange(len(ctxs)))
    ax.set_yticks(np.arange(len(batches)))
    ax.set_xticklabels([str(c) for c in ctxs])
    ax.set_yticklabels([str(b) for b in batches])
    ax.set_xlabel("Context Length (tokens)")
    ax.set_ylabel("Batch Size")
    ax.set_title(
        "Qwen3-8B Decode Analytical Speedup (INT8 vs BF16, Exact Byte Model)\n"
        "Active Decode Weights = 15.14 GB (14.10 GiB) | 24 GiB RTX 4090 (6.0 GiB KV Budget)"
    )

    for i in range(len(batches)):
        for j in range(len(ctxs)):
            sp = speedup_mat[i, j]
            if bf16_oom_mat[i, j] and not int8_oom_mat[i, j]:
                txt = f"{sp:.2f}x*\n(BF16 OOM\nINT8 OK!)"
                color = "#b91c1c"
            elif bf16_oom_mat[i, j] and int8_oom_mat[i, j]:
                txt = f"{sp:.2f}x*\n(Both OOM\non 24 GiB)"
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

    # --- Plot 2: Active Decode Weight vs KV Traffic Crossover ---
    tot_toks = np.array([1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144])
    kv_bf16_gb = tot_toks * KV_BYTES_PER_TOK_BF16 / 1e9
    kv_int8_gb = tot_toks * KV_BYTES_PER_TOK_INT8 / 1e9
    w_gb = np.full_like(kv_bf16_gb, ACTIVE_DECODE_WEIGHT_BYTES / 1e9)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(tot_toks / 1024, w_gb, "--", color="#6b7280", linewidth=2,
            label="Active Decode BF16 Weights: 15.14 GB (excl. sparse embed)")
    ax.plot(tot_toks / 1024, kv_bf16_gb, "o-", color="#ef4444", linewidth=2,
            label="BF16 KV Cache Read (147,456 B/tok)")
    ax.plot(tot_toks / 1024, kv_int8_gb, "s-", color="#2563eb", linewidth=2,
            label="INT8 KV + FP16 Scale Read (74,880 B/tok)")
    ax.axvline(crossover_active_bf16 / 1024, color="#ef4444", linestyle=":", alpha=0.7)
    ax.text(
        crossover_active_bf16 / 1024 + 4, 21,
        f"BF16 KV = Active Weights\n({crossover_active_bf16:,} tokens)",
        color="#b91c1c", fontsize=8.5, fontweight="bold",
    )
    ax.set_xlabel("Total Active KV Tokens Across Batch (B × Context Length, in K tokens)")
    ax.set_ylabel("Memory Read per Decode Step (Decimal GB)")
    ax.set_title("Qwen3-8B Decode Memory Traffic: Active Weights vs KV Cache")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("docs/assets/kv_vs_weight_traffic.png", dpi=160)
    plt.close()

    print(f"Official Weights: {OFFICIAL_TOTAL_WEIGHT_BYTES:,} B ({OFFICIAL_TOTAL_WEIGHT_BYTES/1e9:.3f} GB / {OFFICIAL_TOTAL_WEIGHT_BYTES/1024**3:.3f} GiB)")
    print(f"Active Decode Weights (excl. embed_tokens): {ACTIVE_DECODE_WEIGHT_BYTES:,} B ({ACTIVE_DECODE_WEIGHT_BYTES/1e9:.3f} GB / {ACTIVE_DECODE_WEIGHT_BYTES/1024**3:.3f} GiB)")
    print(f"Exact Crossover (BF16 KV == Active Decode Weights): {crossover_active_bf16:,} tokens")
    print(f"Exact Crossover (INT8 KV == Active Decode Weights): {crossover_active_int8:,} tokens")


if __name__ == "__main__":
    main()
