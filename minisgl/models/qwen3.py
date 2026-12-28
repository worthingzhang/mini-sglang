"""Qwen3ForCausalLM implementation for Mini-SGLang.

Key Qwen3 architectural details handled here:
1. Per-head QK-Norm (RMSNorm on Q and K heads BEFORE RoPE).
2. Explicit `head_dim` (in Qwen3-0.6B: head_dim=128 while hidden_size=1024, num_heads=16).
3. GQA (num_attention_heads=16, num_key_value_heads=8).
4. SwiGLU MLP + tied word embeddings (`tie_word_embeddings=True`).
5. Ragged 1D token forward pass (no batch padding).
"""

from __future__ import annotations

import glob
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig

from minisgl.attention.base import AttentionBackend
from minisgl.core.batch import Batch
from minisgl.distributed.parallel_state import ParallelState
from minisgl.layers.linear import ColumnParallelLinear, RowParallelLinear
from minisgl.layers.norm import RMSNorm
from minisgl.layers.rotary import RotaryEmbedding
from minisgl.memory.kv_cache import BaseKVCachePool
from minisgl.models.base import BaseCausalLM


def _get_rope_theta(hf_config: Any) -> float:
    if hasattr(hf_config, "rope_theta") and hf_config.rope_theta is not None:
        return float(hf_config.rope_theta)
    rope_params = getattr(hf_config, "rope_parameters", None)
    if isinstance(rope_params, dict) and "rope_theta" in rope_params:
        return float(rope_params["rope_theta"])
    return 1_000_000.0


class Qwen3Attention(nn.Module):
    def __init__(self, hf_config: Any, layer_id: int, rotary_emb: RotaryEmbedding) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.rotary_emb = rotary_emb

        tp_size = ParallelState.tp_size()
        self.hidden_size = hf_config.hidden_size
        self.total_num_heads = hf_config.num_attention_heads
        self.total_num_kv_heads = hf_config.num_key_value_heads
        self.head_dim = getattr(
            hf_config, "head_dim", self.hidden_size // self.total_num_heads
        )
        self.num_heads = self.total_num_heads // tp_size
        self.num_kv_heads = self.total_num_kv_heads // tp_size

        bias = getattr(hf_config, "attention_bias", False)
        self.q_proj = ColumnParallelLinear(
            self.hidden_size, self.total_num_heads * self.head_dim, bias=bias
        )
        self.k_proj = ColumnParallelLinear(
            self.hidden_size, self.total_num_kv_heads * self.head_dim, bias=bias
        )
        self.v_proj = ColumnParallelLinear(
            self.hidden_size, self.total_num_kv_heads * self.head_dim, bias=bias
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim, self.hidden_size, bias=bias
        )

        # Qwen3-specific per-head QK-Norm
        self.q_norm = RMSNorm(self.head_dim, eps=hf_config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=hf_config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        batch: Batch,
        kv_pool: BaseKVCachePool,
        attn_backend: AttentionBackend,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        q = self.q_proj(hidden_states).view(num_tokens, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(num_tokens, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(num_tokens, self.num_kv_heads, self.head_dim)

        # Apply QK-Norm per head BEFORE RoPE (matches HF Qwen3Attention)
        q = self.q_norm(q)
        k = self.k_norm(k)

        assert batch.positions is not None
        q, k = self.rotary_emb(batch.positions, q, k)

        if batch.is_prefill:
            attn_out = attn_backend.forward_prefill(q, k, v, self.layer_id, batch, kv_pool)
        else:
            attn_out = attn_backend.forward_decode(q, k, v, self.layer_id, batch, kv_pool)

        attn_out = attn_out.reshape(num_tokens, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)


class Qwen3MLP(nn.Module):
    def __init__(self, hf_config: Any) -> None:
        super().__init__()
        self.gate_proj = ColumnParallelLinear(
            hf_config.hidden_size, hf_config.intermediate_size, bias=False
        )
        self.up_proj = ColumnParallelLinear(
            hf_config.hidden_size, hf_config.intermediate_size, bias=False
        )
        self.down_proj = RowParallelLinear(
            hf_config.intermediate_size, hf_config.hidden_size, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, hf_config: Any, layer_id: int, rotary_emb: RotaryEmbedding) -> None:
        super().__init__()
        self.self_attn = Qwen3Attention(hf_config, layer_id, rotary_emb)
        self.mlp = Qwen3MLP(hf_config)
        self.input_layernorm = RMSNorm(hf_config.hidden_size, eps=hf_config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            hf_config.hidden_size, eps=hf_config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        batch: Batch,
        kv_pool: BaseKVCachePool,
        attn_backend: AttentionBackend,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, batch, kv_pool, attn_backend)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class Qwen3Model(nn.Module):
    def __init__(self, hf_config: Any) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(hf_config.vocab_size, hf_config.hidden_size)
        head_dim = getattr(
            hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads
        )
        self.rotary_emb = RotaryEmbedding(
            head_dim=head_dim,
            max_position_embeddings=getattr(hf_config, "max_position_embeddings", 40960),
            rope_theta=_get_rope_theta(hf_config),
        )
        self.layers = nn.ModuleList(
            [
                Qwen3DecoderLayer(hf_config, layer_id, self.rotary_emb)
                for layer_id in range(hf_config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(hf_config.hidden_size, eps=hf_config.rms_norm_eps)

    def forward(
        self,
        batch: Batch,
        kv_pool: BaseKVCachePool,
        attn_backend: AttentionBackend,
    ) -> torch.Tensor:
        assert batch.input_ids is not None
        hidden_states = self.embed_tokens(batch.input_ids)
        for layer in self.layers:
            hidden_states = layer(hidden_states, batch, kv_pool, attn_backend)
        return self.norm(hidden_states)


class Qwen3ForCausalLM(BaseCausalLM):
    """Mini-SGLang Qwen3ForCausalLM supporting safetensors loading and ragged batches."""

    def __init__(self, hf_config: Any) -> None:
        super().__init__()
        self.hf_config = hf_config
        self.model = Qwen3Model(hf_config)
        self.tie_word_embeddings = getattr(hf_config, "tie_word_embeddings", False)
        self.lm_head = nn.Linear(hf_config.hidden_size, hf_config.vocab_size, bias=False)
        if self.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda:0",
    ) -> Qwen3ForCausalLM:
        hf_config = AutoConfig.from_pretrained(model_path)
        # Fast meta-device init directly in target dtype avoids 32GB FP32 allocation
        prev_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dtype)
            with torch.device("meta"):
                model = cls(hf_config)
        finally:
            torch.set_default_dtype(prev_dtype)
        model = model.to_empty(device=device)
        # Re-materialize RoPE inv_freq buffer in fp32 on target device
        rot = model.model.rotary_emb
        rot.inv_freq = 1.0 / (
            rot.rope_theta
            ** (torch.arange(0, rot.head_dim, 2, dtype=torch.float32, device=device) / rot.head_dim)
        )
        if model.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight
        model.load_weights(model_path)
        model.eval()
        return model

    def forward(
        self,
        batch: Batch,
        kv_pool: BaseKVCachePool,
        attn_backend: AttentionBackend,
    ) -> torch.Tensor:
        hidden_states = self.model(batch, kv_pool, attn_backend)

        # Select only the last token hidden state of each request for logits projection
        if batch.is_prefill:
            assert batch.seq_lens is not None and batch.prefix_lens is not None
            extend_lens = batch.seq_lens - batch.prefix_lens
            last_indices = torch.cumsum(extend_lens, dim=0) - 1
            last_hidden = hidden_states[last_indices]
        else:
            last_hidden = hidden_states

        return self.lm_head(last_hidden)

    def load_weights(self, model_path: str) -> None:
        if os.path.isdir(model_path):
            local_dir = model_path
        else:
            try:
                local_dir = snapshot_download(model_path, local_files_only=True)
            except Exception:
                local_dir = snapshot_download(model_path)

        st_files = sorted(glob.glob(os.path.join(local_dir, "*.safetensors")))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors files found in {local_dir}")

        params_dict = dict(self.named_parameters(remove_duplicate=False))
        loaded_names: set[str] = set()

        def _map_hf_name(hf_name: str) -> str:
            # Our ColumnParallelLinear / RowParallelLinear wrap nn.Linear as `.linear`
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                if f".{proj}." in hf_name:
                    return hf_name.replace(f".{proj}.", f".{proj}.linear.")
            return hf_name

        with torch.no_grad():
            for st_file in st_files:
                with safe_open(st_file, framework="pt", device="cpu") as f:
                    for hf_name in f.keys():
                        target_name = _map_hf_name(hf_name)
                        if target_name not in params_dict:
                            raise KeyError(
                                f"Unexpected weight '{hf_name}' (mapped to '{target_name}')"
                            )
                        param = params_dict[target_name]
                        tensor = f.get_tensor(hf_name)
                        assert param.shape == tensor.shape, (
                            f"Shape mismatch for {target_name}: {param.shape} vs {tensor.shape}"
                        )
                        param.copy_(tensor.to(dtype=param.dtype, device=param.device))
                        loaded_names.add(target_name)

        if self.tie_word_embeddings and "lm_head.weight" not in loaded_names:
            self.lm_head.weight = self.model.embed_tokens.weight
            loaded_names.add("lm_head.weight")

        missing = set(params_dict.keys()) - loaded_names
        if missing:
            raise RuntimeError(f"Missing weights after loading: {sorted(missing)}")
