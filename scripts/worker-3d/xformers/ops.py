"""Pure-PyTorch scaled_dot_product_attention shim replacing xformers.ops."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


class _FMHAPlaceholder:
    """Minimal namespace placeholder for `from xformers.ops import fmha`."""


fmha = _FMHAPlaceholder()


def unbind(x: torch.Tensor, dim: int = 0):
    return torch.unbind(x, dim=dim)


def memory_efficient_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: Optional[torch.Tensor] = None,
    p: float = 0.0,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """
    Drop-in SDPA replacement supporting both:
      - 4D inputs: (B, N, H, D) as used by DINOv2 MemEffAttention
      - 3D inputs: (B*H, N, D) as used by Video-Depth-Anything temporal CrossAttention
    """
    if query.ndim == 4:
        # (B, N, H, D) -> (B, H, N, D)
        q = query.permute(0, 2, 1, 3)
        k = key.permute(0, 2, 1, 3)
        v = value.permute(0, 2, 1, 3)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=p, scale=scale)
        return out.permute(0, 2, 1, 3).contiguous()
    if query.ndim == 3:
        # (B, N, D) -> (B, 1, N, D)
        q = query.unsqueeze(1)
        k = key.unsqueeze(1)
        v = value.unsqueeze(1)
        mask = attn_bias.unsqueeze(1) if (attn_bias is not None and attn_bias.ndim == 3) else attn_bias
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p, scale=scale)
        return out.squeeze(1).contiguous()
    raise ValueError(f"Unsupported attention tensor rank: {query.ndim}")
