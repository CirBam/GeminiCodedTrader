"""Pure-PyTorch System 1 Transformer-SSM (Mamba-2 SSD + RoPE Attention) classifier."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class HybridSSMConfig:
    """Architecture hyperparameters serialized inside `.pt` checkpoints."""

    n_features: int = 56
    num_classes: int = 3
    d_model: int = 128
    n_heads: int = 4
    d_state: int = 32
    d_conv: int = 4
    ssm_expand: int = 2
    ffn_mult: float = 2.0
    block_pattern: tuple[str, ...] = ("ssm", "ssm", "attn", "ssm")
    dropout: float = 0.15
    input_dropout: float = 0.10
    max_seq_len: int = 512

    def __post_init__(self) -> None:
        self.block_pattern = tuple(str(b).strip().lower() for b in self.block_pattern)
        if not self.block_pattern:
            raise ValueError("block_pattern must contain at least one 'ssm' or 'attn' block.")
        for blk in self.block_pattern:
            if blk not in ("ssm", "attn"):
                raise ValueError(f"Unsupported block type '{blk}'. Expected 'ssm' or 'attn'.")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads}).")
        if (self.d_model * self.ssm_expand) % self.n_heads != 0:
            raise ValueError("d_model * ssm_expand must be divisible by n_heads.")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["block_pattern"] = list(self.block_pattern)
        return d


# ----------------------------------------------------------------------
# 1. Core Building Blocks (RMSNorm, SwiGLU, RoPE)
# ----------------------------------------------------------------------


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (fast, zero-mean-shift)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


class SwiGLU(nn.Module):
    """Gated feed-forward network used in modern hybrid SSM-Transformer models."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, hidden_dim * 2, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.drop(self.w_down(F.silu(gate) * up))


class RotaryEmbedding(nn.Module):
    """1D Rotary Positional Embeddings (RoPE) for relative intraday bar distances."""

    def __init__(self, head_dim: int, max_seq_len: int = 512, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires an even head_dim, got {head_dim}.")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)  # (L, head_dim)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, seq_len: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.shape[2]:
            self._build_cache(seq_len)
        return (
            self.cos_cached[:, :, :seq_len, :].to(dtype),
            self.sin_cached[:, :, :seq_len, :].to(dtype),
        )


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (rotated * sin)


# ----------------------------------------------------------------------
# 2. Pure-PyTorch Mamba-2 SSD Block (Windows & Blackwell Native)
# ----------------------------------------------------------------------


class Mamba2SSDMixer(nn.Module):
    """Structured State Space Duality (Mamba-2) mixer in pure batched PyTorch.

    Computes the exact causal SSM recurrence via its dual 1-semiseparable matrix form:
        y_t = sum_{s <= t} exp(sum_{k=s+1..t} dt_k * A) * <C_t, B_s> * (dt_s * x_s) + D * x_t

    Because intraday sequence lengths are compact (L = 64..256), the dual matmul
    runs directly on RTX 5060 Ti Tensor Cores with zero custom CUDA/Triton builds.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_state: int = 32,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = d_model * expand
        self.head_dim = self.d_inner // n_heads
        self.bc_dim = n_heads * d_state

        # Single fused projection -> z (gate), x, B, C, dt
        self.in_proj = nn.Linear(
            d_model,
            self.d_inner + self.d_inner + (2 * self.bc_dim) + n_heads,
            bias=False,
        )

        # Short causal depthwise conv over [x, B, C] to capture 3-4 bar candle microstructure
        conv_channels = self.d_inner + 2 * self.bc_dim
        self.conv1d = nn.Conv1d(
            in_channels=conv_channels,
            out_channels=conv_channels,
            kernel_size=d_conv,
            groups=conv_channels,
            padding=d_conv - 1,
            bias=True,
        )

        # Learnable continuous-time decay rates A < 0, step-size bias dt_bias, and skip D
        a_init = torch.linspace(0.5, 4.0, n_heads, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(a_init))

        # Initialize dt in [0.02, 0.15] via inverse-softplus for smooth multi-horizon memory
        dt_init = torch.exp(
            torch.linspace(math.log(0.02), math.log(0.15), n_heads, dtype=torch.float32)
        )
        inv_softplus_dt = dt_init + torch.log(-torch.expm1(-dt_init))
        self.dt_bias = nn.Parameter(inv_softplus_dt)

        self.D = nn.Parameter(torch.ones(n_heads, dtype=torch.float32))
        self.norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Forward pass: `u` has shape `(B, L, d_model)`."""
        bsz, seq_len, _ = u.shape
        orig_dtype = u.dtype

        proj = self.in_proj(u)
        z, x_bc, dt_raw = torch.split(
            proj,
            [self.d_inner, self.d_inner + 2 * self.bc_dim, self.n_heads],
            dim=-1,
        )

        # Strictly causal 1D depthwise convolution (slice off right padding)
        x_bc = self.conv1d(x_bc.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        x_bc = F.silu(x_bc)

        x, b_mat, c_mat = torch.split(
            x_bc, [self.d_inner, self.bc_dim, self.bc_dim], dim=-1
        )

        # Reshape to (B, H, L, dim)
        x_h = x.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        b_h = b_mat.view(bsz, seq_len, self.n_heads, self.d_state).transpose(1, 2)
        c_h = c_mat.view(bsz, seq_len, self.n_heads, self.d_state).transpose(1, 2)

        # Compute discretization and 1-semiseparable decay matrix in float32 for numerical stability
        dt = F.softplus(dt_raw.float() + self.dt_bias.float()).transpose(1, 2)  # (B, H, L)
        a_neg = -torch.exp(self.A_log.float()).view(1, self.n_heads, 1)        # (1, H, 1)
        log_decay = (dt * a_neg).clamp(min=-20.0, max=-1e-4)                   # <= 0 strictly

        cs = torch.cumsum(log_decay, dim=-1)                                   # (B, H, L)
        causal_mask = torch.tril(
            torch.ones((seq_len, seq_len), device=u.device, dtype=torch.bool)
        )
        # Replace upper triangle BEFORE exp() to prevent overflow and NaN backward gradients
        diff = (cs.unsqueeze(-1) - cs.unsqueeze(-2)).masked_fill(~causal_mask, 0.0)
        decay_mat = torch.exp(diff) * causal_mask.float()                      # (B, H, L, L)

        # Dual SSD contraction: M = (C @ B^T) * L_decay, scaled by 1/sqrt(d_state)
        cb = torch.matmul(c_h.float(), b_h.float().transpose(-1, -2)) * (
            self.d_state ** -0.5
        )
        transfer = cb * decay_mat                                              # (B, H, L, L)

        x_scaled = x_h.float() * dt.unsqueeze(-1)                              # (B, H, L, P)
        y = torch.matmul(transfer, x_scaled)                                   # (B, H, L, P)
        y = y + x_h.float() * self.D.float().view(1, self.n_heads, 1, 1)

        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_inner).to(orig_dtype)
        y = self.norm(y) * F.silu(z)
        return self.drop(self.out_proj(y))


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE and Flash/SDPA acceleration."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        dropout: float = 0.15,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = dropout

        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rope(seq_len, dtype=q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.drop(self.out_proj(attn_out))


class HybridBlock(nn.Module):
    """Pre-norm residual block pairing either Mamba2-SSD or Causal Attention with SwiGLU."""

    def __init__(self, block_type: str, cfg: HybridSSMConfig) -> None:
        super().__init__()
        self.block_type = block_type
        self.norm1 = RMSNorm(cfg.d_model)
        if block_type == "ssm":
            self.mixer: nn.Module = Mamba2SSDMixer(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                d_state=cfg.d_state,
                d_conv=cfg.d_conv,
                expand=cfg.ssm_expand,
                dropout=cfg.dropout,
            )
        else:
            self.mixer = CausalSelfAttention(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                dropout=cfg.dropout,
                max_seq_len=cfg.max_seq_len,
            )

        self.norm2 = RMSNorm(cfg.d_model)
        ffn_hidden = int(round(cfg.d_model * cfg.ffn_mult))
        self.ffn = SwiGLU(cfg.d_model, ffn_hidden, dropout=cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


# ----------------------------------------------------------------------
# 3. Complete System 1 Hybrid Classifier
# ----------------------------------------------------------------------


class HybridSSMClassifier(nn.Module):
    """System 1 intraday sequence classifier: Input -> [SSM/Attn Stack] -> Dual Pool -> 3 logits.

    Output logit order matches `{0: "DOWN", 1: "FLAT", 2: "UP"}`.
    Temperature scaling is applied externally during inference (`engines/predictor.py`)
    so raw logits stay directly compatible with `nn.CrossEntropyLoss` during training.
    """

    def __init__(self, config: Optional[HybridSSMConfig] = None) -> None:
        super().__init__()
        self.config = config or HybridSSMConfig()
        cfg = self.config

        # Feature stem projects standardized (B, L, n_features) into d_model
        self.input_proj = nn.Sequential(
            nn.Linear(cfg.n_features, cfg.d_model),
            RMSNorm(cfg.d_model),
            nn.SiLU(),
            nn.Dropout(cfg.input_dropout),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

        self.blocks = nn.ModuleList(
            [HybridBlock(blk_type, cfg) for blk_type in cfg.block_pattern]
        )
        self.final_norm = RMSNorm(cfg.d_model)

        # Temporal attention pooling over the full window, fused with exact final-bar state
        self.pool_score = nn.Linear(cfg.d_model, 1, bias=False)
        self.head = nn.Sequential(
            nn.Linear(cfg.d_model * 2, cfg.d_model),
            RMSNorm(cfg.d_model),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.num_classes),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input window `(B, L, n_features)` into contextualized states `(B, L, d_model)`."""
        h = self.input_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.final_norm(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return uncalibrated 3-class logits `(B, 3)` for `[DOWN, FLAT, UP]`."""
        h = self.encode(x)                                      # (B, L, d_model)
        last_state = h[:, -1, :]                                # Exact state at bar close
        attn_w = torch.softmax(self.pool_score(h), dim=1)       # (B, L, 1)
        pooled_state = torch.sum(h * attn_w, dim=1)             # Global window summary
        fused = torch.cat([last_state, pooled_state], dim=-1)   # (B, 2 * d_model)
        return self.head(fused)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ----------------------------------------------------------------------
# Quick Local Verification: Causality, Gradients & Latency (PyCharm)
# ----------------------------------------------------------------------

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = HybridSSMConfig(n_features=56, d_model=128, n_heads=4, d_state=32)
    model = HybridSSMClassifier(cfg).to(device)

    print(f"Device            : {device}")
    if device.type == "cuda":
        print(f"GPU               : {torch.cuda.get_device_name(0)}")
    print(f"Block pattern     : {cfg.block_pattern}")
    print(f"Trainable params  : {model.count_parameters():,}")

    # 1. Strict causality test: altering the last bar MUST NOT affect earlier hidden states.
    model.eval()
    x1 = torch.randn(2, 64, cfg.n_features, device=device)
    x2 = x1.clone()
    x2[:, -1, :] += 50.0  # Massive shock on final bar only

    with torch.inference_mode():
        h1 = model.encode(x1)
        h2 = model.encode(x2)
        max_leak = (h1[:, :-1, :] - h2[:, :-1, :]).abs().max().item()
    assert max_leak < 1e-5, f"Causality violation detected: max_leak={max_leak}"
    print(f"Causality check   : PASS (max future leak = {max_leak:.2e})")

    # 2. Training forward/backward gradient health test (with bfloat16 autocast on CUDA).
    model.train()
    x_train = torch.randn(32, 64, cfg.n_features, device=device)
    y_train = torch.randint(0, 3, (32,), device=device)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        logits = model(x_train)
        loss = F.cross_entropy(logits, y_train)
    loss.backward()
    bad_grads = [
        n for n, p in model.named_parameters()
        if p.grad is not None and not torch.isfinite(p.grad).all()
    ]
    assert not bad_grads, f"Non-finite gradients in: {bad_grads}"
    print(f"Backward check    : PASS (loss={loss.item():.4f}, amp_bf16={use_amp})")

    # 3. Single-sample System 1 inference latency benchmark.
    model.eval()
    x_live = torch.randn(1, 64, cfg.n_features, device=device)
    with torch.inference_mode():
        for _ in range(10):  # warm-up
            _ = model(x_live)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 100
        for _ in range(iters):
            _ = model(x_live)
        if device.type == "cuda":
            torch.cuda.synchronize()
        avg_ms = (time.perf_counter() - t0) * 1000.0 / iters
    print(f"System 1 latency  : {avg_ms:.2f} ms / 5m bar (seq_len=64, batch=1)")

    # 4. Verify checkpoint config round-trip matches engines/predictor.py
    rebuilt = HybridSSMClassifier(HybridSSMConfig(**cfg.to_dict())).to(device)
    rebuilt.load_state_dict(model.state_dict())
    print("Round-trip check  : PASS")