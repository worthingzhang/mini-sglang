"""Profile Qwen3-8B K/V numerical distributions, outliers, and INT8 quantization errors.

Captures post-RoPE K and V tensors across representative layers (early, middle, late)
and compares Per-tensor, Per-head, and Per-token-head symmetric INT8 quantization.
"""

from __future__ import annotations

import argparse
import json
import os

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from minisgl.attention.base import TorchSDPABackend
from minisgl.core.batch import Batch, ForwardMode
from minisgl.core.request import Request
from minisgl.config import SamplingParams
from minisgl.memory.kv_cache import PagedKVCachePool
from minisgl.models.qwen3 import Qwen3ForCausalLM


def quant_dequant_symmetric_int8(x: torch.Tensor, granularity: str) -> torch.Tensor:
    """Simulate symmetric INT8 quantization + dequantization.

    Args:
        x: [seq_len, num_kv_heads, head_dim]
        granularity: 'per_tensor' | 'per_head' | 'per_token_head'
    """
    x_f32 = x.float()
    if granularity == "per_tensor":
        amax = x_f32.abs().amax()
    elif granularity == "per_head":
        # One scale per KV head across all tokens and head_dim: [1, H, 1]
        amax = x_f32.abs().amax(dim=(0, 2), keepdim=True)
    elif granularity == "per_token_head":
        # One scale per (token, kv_head) across head_dim: [T, H, 1]
        amax = x_f32.abs().amax(dim=-1, keepdim=True)
    else:
        raise ValueError(f"Unknown granularity: {granularity}")

    scale = (amax / 127.0).clamp(min=1e-8)
    q = torch.clamp(torch.round(x_f32 / scale), -127, 127).to(torch.int8)
    return (q.float() * scale).to(x.dtype)


def tensor_metrics(ref: torch.Tensor, approx: torch.Tensor) -> dict[str, float]:
    ref_f = ref.float().reshape(-1)
    app_f = approx.float().reshape(-1)
    diff = (ref_f - app_f).abs()
    cos = F.cosine_similarity(ref_f.unsqueeze(0), app_f.unsqueeze(0)).item()
    return {
        "cos_sim": round(cos, 6),
        "mse": round(diff.pow(2).mean().item(), 7),
        "max_abs_err": round(diff.max().item(), 5),
        "rel_l2": round((diff.norm() / (ref_f.norm() + 1e-8)).item(), 6),
    }


def distribution_stats(x: torch.Tensor) -> dict[str, float]:
    xf = x.float()
    abs_x = xf.abs()
    std = xf.std().item()
    # Channel-wise max/mean ratio measures channel outliers (across head_dim)
    ch_max = abs_x.amax(dim=(0, 1))  # [head_dim]
    head_max = abs_x.amax(dim=(0, 2))  # [num_kv_heads]
    outlier_6sigma = (abs_x > 6.0 * std).float().mean().item() * 100.0
    return {
        "min": round(xf.min().item(), 4),
        "max": round(xf.max().item(), 4),
        "std": round(std, 4),
        "p99": round(torch.quantile(abs_x.reshape(-1), 0.99).item(), 4),
        "p99_9": round(torch.quantile(abs_x.reshape(-1), 0.999).item(), 4),
        "outlier_gt_6sigma_pct": round(outlier_6sigma, 4),
        "head_max_ratio": round((head_max.max() / (head_max.min() + 1e-8)).item(), 3),
        "channel_max_ratio": round((ch_max.max() / (ch_max.min() + 1e-8)).item(), 3),
    }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/data/shared/Qwen3-8B")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", default="reports/kv_outlier_profile.json")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = Qwen3ForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device=args.device)
    cfg = model.hf_config
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)

    sample_text = (
        "Large Language Model inference consists of two distinct phases: prefill and decode. "
        "During prefill, all prompt tokens are processed in parallel, making the phase compute-bound "
        "on modern GPUs. During autoregressive decode, each request generates one token per step while "
        "reading the entire historical Key-Value cache from HBM, making decode severely memory-bandwidth-bound. "
        "PagedAttention eliminates KV cache fragmentation by mapping logical token positions to non-contiguous "
        "physical pages, while RadixAttention enables prefix KV sharing across requests via a compressed radix tree. "
        "Quantizing the KV cache to INT8 halves memory footprint and HBM traffic, doubling batch capacity. "
    ) * 4
    input_ids = tokenizer.encode(sample_text)
    seq_len = len(input_ids)
    print(f"Profiling {args.model} on prompt length = {seq_len} tokens...")

    kv_pool = PagedKVCachePool(
        num_layers=cfg.num_hidden_layers,
        max_total_tokens=seq_len + 16,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=head_dim,
        dtype=torch.bfloat16,
        device=args.device,
        allocate_on_init=True,
    )
    backend = TorchSDPABackend()
    req = Request("prof-0", sample_text, input_ids, SamplingParams(max_new_tokens=1))
    slots = kv_pool.alloc(seq_len)
    batch = Batch(
        reqs=[req],
        forward_mode=ForwardMode.PREFILL,
        input_ids=torch.tensor(input_ids, dtype=torch.long, device=args.device),
        positions=torch.arange(seq_len, dtype=torch.long, device=args.device),
        seq_lens=torch.tensor([seq_len], dtype=torch.long, device=args.device),
        prefix_lens=torch.tensor([0], dtype=torch.long, device=args.device),
        out_cache_loc=slots,
        req_to_token=slots.unsqueeze(0),
    )
    _ = model.forward(batch, kv_pool, backend)

    target_layers = [0, 8, 17, 26, cfg.num_hidden_layers - 1]
    report: dict = {
        "model": args.model,
        "seq_len": seq_len,
        "num_layers": cfg.num_hidden_layers,
        "num_kv_heads": cfg.num_key_value_heads,
        "head_dim": head_dim,
        "layers": {},
    }

    granularities = ["per_tensor", "per_head", "per_token_head"]
    for lid in target_layers:
        k_buf, v_buf = kv_pool.get_kv_buffer(lid)
        k = k_buf[:seq_len]
        v = v_buf[:seq_len]

        layer_entry = {
            "K_dist": distribution_stats(k),
            "V_dist": distribution_stats(v),
            "K_quant": {g: tensor_metrics(k, quant_dequant_symmetric_int8(k, g)) for g in granularities},
            "V_quant": {g: tensor_metrics(v, quant_dequant_symmetric_int8(v, g)) for g in granularities},
        }
        report["layers"][f"layer_{lid}"] = layer_entry
        print(
            f"[Layer {lid:2d}] K outlier(>6σ)={layer_entry['K_dist']['outlier_gt_6sigma_pct']:.3f}% "
            f"(ch_ratio={layer_entry['K_dist']['channel_max_ratio']:.2f}, head_ratio={layer_entry['K_dist']['head_max_ratio']:.2f}) | "
            f"K cos: per_tensor={layer_entry['K_quant']['per_tensor']['cos_sim']:.6f}, "
            f"per_head={layer_entry['K_quant']['per_head']['cos_sim']:.6f}, "
            f"per_token_head={layer_entry['K_quant']['per_token_head']['cos_sim']:.6f}"
        )
        print(
            f"           V outlier(>6σ)={layer_entry['V_dist']['outlier_gt_6sigma_pct']:.3f}% "
            f"(ch_ratio={layer_entry['V_dist']['channel_max_ratio']:.2f}, head_ratio={layer_entry['V_dist']['head_max_ratio']:.2f}) | "
            f"V cos: per_tensor={layer_entry['V_quant']['per_tensor']['cos_sim']:.6f}, "
            f"per_head={layer_entry['V_quant']['per_head']['cos_sim']:.6f}, "
            f"per_token_head={layer_entry['V_quant']['per_token_head']['cos_sim']:.6f}"
        )

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved KV outlier profile to {args.output}")


if __name__ == "__main__":
    main()
