"""
LLaMA-style GPT model.

Architecture choices:
  - RMSNorm instead of LayerNorm
  - Rotary positional embeddings (RoPE)
  - Grouped-query attention (GQA) — set n_kv_heads == n_heads for standard MHA
  - SwiGLU feed-forward network
  - No bias in linear layers
  - PyTorch scaled_dot_product_attention for efficient causal attention
"""

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class ModelConfig:
    vocab_size: int = -1          # set from tokenizer before instantiation
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12             # query heads
    n_kv_heads: int = 12          # key/value heads; < n_heads enables GQA
    head_dim: Optional[int] = None  # defaults to dim // n_heads
    ffn_multiplier: float = 4.0   # hidden_dim ≈ dim * ffn_multiplier * 2/3
    multiple_of: int = 256        # rounds FFN hidden dim up to this multiple
    max_seq_len: int = 2048
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    weight_tying: bool = False    # tie input embedding and output projection


# ── Primitives ────────────────────────────────────────────────────────────────

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


def _precompute_freqs_cis(head_dim: int, max_seq_len: int, theta: float) -> torch.Tensor:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)  # complex64, (max_seq_len, head_dim/2)


def _apply_rotary_emb(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    def rotate(x: torch.Tensor) -> torch.Tensor:
        x_c = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        f = freqs_cis.view(1, x.shape[1], 1, freqs_cis.shape[-1])
        return torch.view_as_real(x_c * f).flatten(-2).type_as(x)
    return rotate(xq), rotate(xk)


# ── Attention ─────────────────────────────────────────────────────────────────

class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim or (cfg.dim // cfg.n_heads)
        assert cfg.n_heads % cfg.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        self.n_rep = cfg.n_heads // cfg.n_kv_heads

        self.wq = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape

        xq = self.wq(x).view(B, T, self.n_heads, self.head_dim)
        xk = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim)
        xv = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim)

        xq, xk = _apply_rotary_emb(xq, xk, freqs_cis[:T])

        # Expand KV heads to match Q heads (GQA → MHA view)
        if self.n_rep > 1:
            xk = xk.repeat_interleave(self.n_rep, dim=2)
            xv = xv.repeat_interleave(self.n_rep, dim=2)

        # (B, T, H, D) → (B, H, T, D) for SDPA
        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)

        out = F.scaled_dot_product_attention(xq, xk, xv, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(out)


# ── Feed-forward ──────────────────────────────────────────────────────────────

class FeedForward(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = int(cfg.dim * cfg.ffn_multiplier * 2 / 3)
        hidden = cfg.multiple_of * math.ceil(hidden / cfg.multiple_of)

        self.w1 = nn.Linear(cfg.dim, hidden, bias=False)   # gate
        self.w2 = nn.Linear(hidden, cfg.dim, bias=False)   # down
        self.w3 = nn.Linear(cfg.dim, hidden, bias=False)   # up

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


# ── Transformer block ─────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.ffn = FeedForward(cfg)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), freqs_cis)
        x = x + self.ffn(self.ffn_norm(x))
        return x


# ── Full model ────────────────────────────────────────────────────────────────

class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.vocab_size > 0, "Set vocab_size before instantiating GPT"
        self.cfg = cfg
        head_dim = cfg.head_dim or (cfg.dim // cfg.n_heads)

        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        if cfg.weight_tying:
            self.head.weight = self.embed.weight

        freqs_cis = _precompute_freqs_cis(head_dim, cfg.max_seq_len * 2, cfg.rope_theta)
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

        self._init_weights()

    def _init_weights(self):
        std = self.cfg.dim ** -0.5
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=std, a=-3 * std, b=3 * std)
            elif isinstance(m, nn.Embedding):
                nn.init.trunc_normal_(m.weight, std=std, a=-3 * std, b=3 * std)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        input_ids : (B, T)
        targets   : (B, T) — when provided, returns scalar CE loss; else returns logits.
        """
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x, self.freqs_cis)
        x = self.norm(x)
        logits = self.head(x)

        if targets is None:
            return logits

        return F.cross_entropy(
            logits.view(-1, logits.size(-1)).float(),
            targets.reshape(-1),
        )

    def num_params(self, exclude_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        if exclude_embedding:
            n -= self.embed.weight.numel()
            if not self.cfg.weight_tying:
                n -= self.head.weight.numel()
        return n

    @staticmethod
    def flops_per_token(cfg: ModelConfig) -> int:
        """Approximate FLOPs per token (6*params heuristic)."""
        head_dim = cfg.head_dim or (cfg.dim // cfg.n_heads)
        attn = 4 * cfg.n_heads * head_dim * cfg.dim  # Q,K,V,O projections
        hidden = int(cfg.dim * cfg.ffn_multiplier * 2 / 3)
        hidden = cfg.multiple_of * math.ceil(hidden / cfg.multiple_of)
        ffn = 3 * cfg.dim * hidden  # w1, w2, w3
        return 2 * cfg.n_layers * (attn + ffn)
