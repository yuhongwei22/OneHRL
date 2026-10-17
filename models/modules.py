"""Dual-stream attention blocks used by FeatureFusionBlock in OneHRL."""
from typing import Any, Dict, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.attention_processor import Attention
from diffusers.models.attention import FeedForward
from diffusers.models.attention_dispatch import dispatch_attention_fn

class DualStreamTransformerBlock(nn.Module):

    """Exchange information between the VIS and IR streams in FeatureFusionBlock.
    
    The historical txt_ checkpoint attributes belong to the IR branch. Their
    names remain unchanged to preserve compatibility with the trained weights.
    """
    def __init__(self, dim: int, num_attention_heads: int, attention_head_dim: int, eps: float=1e-06):
        super().__init__()
        self.dim = dim
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        self.img_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = Attention(query_dim=dim, cross_attention_dim=None, added_kv_proj_dim=dim, dim_head=attention_head_dim, heads=num_attention_heads, out_dim=dim, context_pre_only=False, bias=True, processor=DoubleStreamAttnProcessor(), qk_norm=None, eps=eps)
        self.img_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.img_mlp = FeedForward(dim=dim, dim_out=dim, activation_fn='gelu-approximate')
        self.txt_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.txt_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.txt_mlp = FeedForward(dim=dim, dim_out=dim, activation_fn='gelu-approximate')

    def _modulate(self, x, mod_params):
        """Apply learned shift and scale, and return the residual gate."""
        (shift, scale, gate) = mod_params.chunk(3, dim=-1)
        return (x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1), gate.unsqueeze(1))

    def forward(self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor, image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]]=None, joint_attention_kwargs: Optional[Dict[str, Any]]=None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update both streams using joint attention and separate feed-forward layers.
        
        hidden_states carries VIS tokens; encoder_hidden_states carries IR tokens.
        """
        img_normed = self.img_norm1(hidden_states)
        txt_normed = self.txt_norm1(encoder_hidden_states)
        joint_attention_kwargs = joint_attention_kwargs or {}
        attn_output = self.attn(hidden_states=img_normed, encoder_hidden_states=txt_normed, image_rotary_emb=image_rotary_emb, **joint_attention_kwargs)
        (img_attn_output, txt_attn_output) = attn_output
        hidden_states = hidden_states + img_attn_output
        encoder_hidden_states = encoder_hidden_states + txt_attn_output
        img_normed2 = self.img_norm2(hidden_states)
        img_mlp_output = self.img_mlp(img_normed2)
        hidden_states = hidden_states + img_mlp_output
        txt_normed2 = self.txt_norm2(encoder_hidden_states)
        txt_mlp_output = self.txt_mlp(txt_normed2)
        encoder_hidden_states = encoder_hidden_states + txt_mlp_output
        if encoder_hidden_states.dtype == torch.float16:
            encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)
        return (hidden_states, encoder_hidden_states)

def apply_rotary_emb_qwen(x: torch.Tensor, freqs_cis: Union[torch.Tensor, Tuple[torch.Tensor]], use_real: bool=True, use_real_unbind_dim: int=-1) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply real or complex rotary frequencies to a query/key tensor [B, S, H, D].
    
    Return a real-valued rotated tensor with the same shape as the input.
    """
    if use_real:
        (cos, sin) = freqs_cis
        cos = cos[None, None]
        sin = sin[None, None]
        (cos, sin) = (cos.to(x.device), sin.to(x.device))
        if use_real_unbind_dim == -1:
            (x_real, x_imag) = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
            x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
        elif use_real_unbind_dim == -2:
            (x_real, x_imag) = x.reshape(*x.shape[:-1], 2, -1).unbind(-2)
            x_rotated = torch.cat([-x_imag, x_real], dim=-1)
        else:
            raise ValueError(f'`use_real_unbind_dim={use_real_unbind_dim}` but should be -1 or -2.')
        out = (x.float() * cos + x_rotated.float() * sin).to(x.dtype)
        return out
    else:
        x_rotated = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        freqs_cis = freqs_cis.unsqueeze(1)
        x_out = torch.view_as_real(x_rotated * freqs_cis).flatten(3)
        return x_out.type_as(x)

class DoubleStreamAttnProcessor:
    """Compute joint VIS/IR attention for FeatureFusionBlock.
    
    VIS tokens use the primary projections and IR tokens use the added
    projections. Attend to their concatenation, then split the two outputs.
    """
    _attention_backend = None

    def __init__(self):
        if not hasattr(F, 'scaled_dot_product_attention'):
            raise ImportError('DoubleStreamAttnProcessor requires PyTorch 2.0, to use it, please upgrade PyTorch to 2.0.')

    def __call__(self, attn: Attention, hidden_states: torch.FloatTensor, encoder_hidden_states: torch.FloatTensor=None, attention_mask: Optional[torch.FloatTensor]=None, image_rotary_emb: Optional[torch.Tensor]=None) -> torch.FloatTensor:
        """Return attended VIS and IR tokens, using encoder_hidden_states for IR."""
        if encoder_hidden_states is None:
            raise ValueError('DoubleStreamAttnProcessor requires encoder_hidden_states for the IR stream')
        seq_txt = encoder_hidden_states.shape[1]
        img_query = attn.to_q(hidden_states)
        img_key = attn.to_k(hidden_states)
        img_value = attn.to_v(hidden_states)
        txt_query = attn.add_q_proj(encoder_hidden_states)
        txt_key = attn.add_k_proj(encoder_hidden_states)
        txt_value = attn.add_v_proj(encoder_hidden_states)
        img_query = img_query.unflatten(-1, (attn.heads, -1))
        img_key = img_key.unflatten(-1, (attn.heads, -1))
        img_value = img_value.unflatten(-1, (attn.heads, -1))
        txt_query = txt_query.unflatten(-1, (attn.heads, -1))
        txt_key = txt_key.unflatten(-1, (attn.heads, -1))
        txt_value = txt_value.unflatten(-1, (attn.heads, -1))
        if attn.norm_q is not None:
            img_query = attn.norm_q(img_query)
        if attn.norm_k is not None:
            img_key = attn.norm_k(img_key)
        if attn.norm_added_q is not None:
            txt_query = attn.norm_added_q(txt_query)
        if attn.norm_added_k is not None:
            txt_key = attn.norm_added_k(txt_key)
        if image_rotary_emb is not None:
            (img_freqs, txt_freqs) = image_rotary_emb
            img_query = apply_rotary_emb_qwen(img_query, img_freqs, use_real=False)
            img_key = apply_rotary_emb_qwen(img_key, img_freqs, use_real=False)
            txt_query = apply_rotary_emb_qwen(txt_query, txt_freqs, use_real=False)
            txt_key = apply_rotary_emb_qwen(txt_key, txt_freqs, use_real=False)
        joint_query = torch.cat([txt_query, img_query], dim=1)
        joint_key = torch.cat([txt_key, img_key], dim=1)
        joint_value = torch.cat([txt_value, img_value], dim=1)
        joint_hidden_states = dispatch_attention_fn(joint_query, joint_key, joint_value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False, backend=self._attention_backend)
        joint_hidden_states = joint_hidden_states.flatten(2, 3)
        joint_hidden_states = joint_hidden_states.to(joint_query.dtype)
        txt_attn_output = joint_hidden_states[:, :seq_txt, :]
        img_attn_output = joint_hidden_states[:, seq_txt:, :]
        img_attn_output = attn.to_out[0](img_attn_output)
        if len(attn.to_out) > 1:
            img_attn_output = attn.to_out[1](img_attn_output)
        txt_attn_output = attn.to_add_out(txt_attn_output)
        return (img_attn_output, txt_attn_output)
