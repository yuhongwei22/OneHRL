"""OneHRL core network for one-step restoration and VIS/IR image fusion."""
import functools
import math
from typing import Any, Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.utils import logging
from diffusers.models.attention import FeedForward
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.attention_processor import Attention
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import AdaLayerNormContinuous
from diffusers.models.attention_processor import Attention
logger = logging.get_logger(__name__)

def get_timestep_embedding(timesteps: torch.Tensor, embedding_dim: int, flip_sin_to_cos: bool=False, downscale_freq_shift: float=1, scale: float=1, max_period: int=10000) -> torch.Tensor:
    """Create sinusoidal timestep embeddings with shape [batch, embedding_dim]."""
    assert len(timesteps.shape) == 1, 'Timesteps should be a 1d-array'
    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(start=0, end=half_dim, dtype=torch.float32, device=timesteps.device)
    exponent = exponent / (half_dim - downscale_freq_shift)
    emb = torch.exp(exponent).to(timesteps.dtype)
    emb = timesteps[:, None].float() * emb[None, :]
    emb = scale * emb
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if flip_sin_to_cos:
        emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)
    if embedding_dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
    return emb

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

class TimestepProjEmbeddings(nn.Module):

    """Project the normalized diffusion timestep into OneHRL conditioning features."""
    def __init__(self, embedding_dim):
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0, scale=1000)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)

    def forward(self, timestep, hidden_states):
        timesteps_proj = self.time_proj(timestep)
        timesteps_emb = self.timestep_embedder(timesteps_proj.to(dtype=hidden_states.dtype))
        conditioning = timesteps_emb
        return conditioning

class EmbedRope(nn.Module):

    """Generate rotary positions for the fusion, VIS, and IR latent grids."""
    def __init__(self, theta: int, axes_dim: List[int], scale_rope=False):
        super().__init__()
        self.theta = theta
        self.axes_dim = axes_dim
        pos_index = torch.arange(4096)
        neg_index = torch.arange(4096).flip(0) * -1 - 1
        self.pos_freqs = torch.cat([self.rope_params(pos_index, self.axes_dim[0], self.theta), self.rope_params(pos_index, self.axes_dim[1], self.theta), self.rope_params(pos_index, self.axes_dim[2], self.theta)], dim=1)
        self.neg_freqs = torch.cat([self.rope_params(neg_index, self.axes_dim[0], self.theta), self.rope_params(neg_index, self.axes_dim[1], self.theta), self.rope_params(neg_index, self.axes_dim[2], self.theta)], dim=1)
        self.rope_cache = {}
        self.scale_rope = scale_rope

    def rope_params(self, index, dim, theta=10000):
        """Create complex rotary frequencies for one positional axis."""
        assert dim % 2 == 0
        freqs = torch.outer(index, 1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float32).div(dim)))
        freqs = torch.polar(torch.ones_like(freqs), freqs)
        return freqs

    def forward(self, video_fhw, device):
        """Build rotary frequencies for the concatenated latent grids on the target device.
        
        Each grid shape is represented by (frames, height, width); image inference
        uses a single frame for each of the fusion, VIS, and IR token groups.
        """
        if self.pos_freqs.device != device:
            self.pos_freqs = self.pos_freqs.to(device)
            self.neg_freqs = self.neg_freqs.to(device)
        if isinstance(video_fhw, list):
            video_fhw = video_fhw[0]
        if not isinstance(video_fhw, list):
            video_fhw = [video_fhw]
        vid_freqs = []
        max_vid_index = 0
        for (idx, fhw) in enumerate(video_fhw):
            (frame, height, width) = fhw
            rope_key = f'{idx}_{height}_{width}'
            if not torch.compiler.is_compiling():
                if rope_key not in self.rope_cache:
                    self.rope_cache[rope_key] = self._compute_video_freqs(frame, height, width, idx)
                video_freq = self.rope_cache[rope_key]
            else:
                video_freq = self._compute_video_freqs(frame, height, width, idx)
            video_freq = video_freq.to(device)
            vid_freqs.append(video_freq)
            if self.scale_rope:
                max_vid_index = max(height // 2, width // 2, max_vid_index)
            else:
                max_vid_index = max(height, width, max_vid_index)
        vid_freqs = torch.cat(vid_freqs, dim=0)
        return vid_freqs

    @functools.lru_cache(maxsize=None)
    def _compute_video_freqs(self, frame, height, width, idx=0):
        seq_lens = frame * height * width
        freqs_pos = self.pos_freqs.split([x // 2 for x in self.axes_dim], dim=1)
        freqs_neg = self.neg_freqs.split([x // 2 for x in self.axes_dim], dim=1)
        freqs_frame = freqs_pos[0][idx:idx + frame].view(frame, 1, 1, -1).expand(frame, height, width, -1)
        if self.scale_rope:
            freqs_height = torch.cat([freqs_neg[1][-(height - height // 2):], freqs_pos[1][:height // 2]], dim=0)
            freqs_height = freqs_height.view(1, height, 1, -1).expand(frame, height, width, -1)
            freqs_width = torch.cat([freqs_neg[2][-(width - width // 2):], freqs_pos[2][:width // 2]], dim=0)
            freqs_width = freqs_width.view(1, 1, width, -1).expand(frame, height, width, -1)
        else:
            freqs_height = freqs_pos[1][:height].view(1, height, 1, -1).expand(frame, height, width, -1)
            freqs_width = freqs_pos[2][:width].view(1, 1, width, -1).expand(frame, height, width, -1)
        freqs = torch.cat([freqs_frame, freqs_height, freqs_width], dim=-1).reshape(seq_lens, -1)
        return freqs.clone().contiguous()

class SingleStreamAttnProcessor:
    """Apply self-attention over the concatenated fusion, VIS, and IR latent tokens."""
    _attention_backend = None

    def __init__(self):
        if not hasattr(F, 'scaled_dot_product_attention'):
            raise ImportError('SingleStreamAttnProcessor requires PyTorch 2.0, to use it, please upgrade PyTorch to 2.0.')
        self.store_attention_map = False

    def __call__(self, attn: Attention, hidden_states: torch.FloatTensor, encoder_hidden_states: torch.FloatTensor, attention_mask: Optional[torch.FloatTensor]=None, image_rotary_emb: Optional[torch.Tensor]=None) -> torch.FloatTensor:
        """Project, rotate, and attend to the OneHRL token sequence."""
        img_query = attn.to_q(hidden_states)
        img_key = attn.to_k(hidden_states)
        img_value = attn.to_v(hidden_states)
        img_query = img_query.unflatten(-1, (attn.heads, -1))
        img_key = img_key.unflatten(-1, (attn.heads, -1))
        img_value = img_value.unflatten(-1, (attn.heads, -1))
        if attn.norm_q is not None:
            img_query = attn.norm_q(img_query)
        if attn.norm_k is not None:
            img_key = attn.norm_k(img_key)
        if image_rotary_emb is not None:
            img_freqs = image_rotary_emb
            img_query = apply_rotary_emb_qwen(img_query, img_freqs, use_real=False)
            img_key = apply_rotary_emb_qwen(img_key, img_freqs, use_real=False)
        if self.store_attention_map:
            (img_hidden_states, attn_weights) = self._compute_attention_with_map(img_query, img_key, img_value, attention_mask, attn.heads)
            self.attention_map = attn_weights
        else:
            img_hidden_states = dispatch_attention_fn(img_query, img_key, img_value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False, backend=self._attention_backend)
            self.attention_map = None
        img_hidden_states = img_hidden_states.flatten(2, 3)
        img_hidden_states = img_hidden_states.to(img_query.dtype)
        img_hidden_states = attn.to_out[0](img_hidden_states)
        if len(attn.to_out) > 1:
            img_hidden_states = attn.to_out[1](img_hidden_states)
        return img_hidden_states

    def _compute_attention_with_map(self, query, key, value, attention_mask, num_heads):
        """Compute self-attention and optionally expose its attention map.
        
        Query, key, and value have shape [B, S, H, D]. Return attended tokens with
        the same layout and attention weights with shape [B, H, S, S].
        """
        (batch_size, seq_len, num_heads, head_dim) = query.shape
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        scale = head_dim ** (-0.5)
        attn_scores = torch.matmul(query, key.transpose(-2, -1)) * scale
        if attention_mask is not None:
            attn_scores = attn_scores + attention_mask
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, value)
        attn_output = attn_output.transpose(1, 2)
        return (attn_output, attn_weights)

class ImageTransformerBlock(nn.Module):

    """OneHRL self-attention and feed-forward block conditioned on the timestep."""
    def __init__(self, dim: int, num_attention_heads: int, attention_head_dim: int, qk_norm: str='rms_norm', eps: float=1e-06):
        super().__init__()
        self.dim = dim
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        self.img_mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))
        self.img_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = Attention(query_dim=dim, cross_attention_dim=None, added_kv_proj_dim=None, dim_head=attention_head_dim, heads=num_attention_heads, out_dim=dim, context_pre_only=False, bias=True, processor=SingleStreamAttnProcessor(), qk_norm=qk_norm, eps=eps)
        self.img_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.img_mlp = FeedForward(dim=dim, dim_out=dim, activation_fn='gelu-approximate')

    def _modulate(self, x, mod_params):
        """Apply learned shift and scale, and return the residual gate."""
        (shift, scale, gate) = mod_params.chunk(3, dim=-1)
        return (x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1), gate.unsqueeze(1))

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor, image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]]=None, joint_attention_kwargs: Optional[Dict[str, Any]]=None) -> Tuple[torch.Tensor, torch.Tensor]:
        img_mod_params = self.img_mod(temb)
        (img_mod1, img_mod2) = img_mod_params.chunk(2, dim=-1)
        img_normed = self.img_norm1(hidden_states)
        (img_modulated, img_gate1) = self._modulate(img_normed, img_mod1)
        joint_attention_kwargs = joint_attention_kwargs or {}
        attn_output = self.attn(hidden_states=img_modulated, image_rotary_emb=image_rotary_emb, **joint_attention_kwargs)
        img_attn_output = attn_output
        hidden_states = hidden_states + img_gate1 * img_attn_output
        img_normed2 = self.img_norm2(hidden_states)
        (img_modulated2, img_gate2) = self._modulate(img_normed2, img_mod2)
        img_mlp_output = self.img_mlp(img_modulated2)
        hidden_states = hidden_states + img_gate2 * img_mlp_output
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)
        return hidden_states

class OneHRL(ModelMixin, ConfigMixin):

    """Predict a flow correction conditioned on fusion, VIS, and IR latent tokens.
    
    The pipeline keeps the predictions for the fusion token group and applies
    one flow update to the pre-fused state produced by FeatureFusionBlock.
    """
    @register_to_config
    def __init__(self, patch_size: int=2, in_channels: int=64, out_channels: Optional[int]=16, num_layers: int=60, attention_head_dim: int=128, num_attention_heads: int=24, axes_dims_rope: Tuple[int, int, int]=(16, 56, 56)):
        super().__init__()
        self.out_channels = out_channels or in_channels
        self.inner_dim = num_attention_heads * attention_head_dim
        self.pos_embed = EmbedRope(theta=10000, axes_dim=list(axes_dims_rope), scale_rope=True)
        self.time_text_embed = TimestepProjEmbeddings(embedding_dim=self.inner_dim)
        self.img_in = nn.Linear(in_channels, self.inner_dim)
        self.transformer_blocks = nn.ModuleList([ImageTransformerBlock(dim=self.inner_dim, num_attention_heads=num_attention_heads, attention_head_dim=attention_head_dim) for _ in range(num_layers)])
        self.norm_out = AdaLayerNormContinuous(self.inner_dim, self.inner_dim, elementwise_affine=False, eps=1e-06)
        self.proj_out = nn.Linear(self.inner_dim, patch_size * patch_size * self.out_channels, bias=True)
        self.gradient_checkpointing = False

    def forward(self, vis_img_states: torch.Tensor, ir_img_states: torch.Tensor, latent_states: torch.Tensor, timestep: torch.LongTensor=None, img_shapes: Optional[List[Tuple[int, int, int]]]=None, attention_kwargs: Optional[Dict[str, Any]]=None, return_dict: bool=True) -> Union[torch.Tensor, Transformer2DModelOutput]:
        """Return predictions for the concatenated fusion, VIS, and IR token groups.
        
        VIS and IR tokens condition the initial fusion tokens. Internal checkpoint
        attribute names are retained to preserve the serialized parameter keys.
        """
        img_fusion_states = torch.cat([vis_img_states, ir_img_states], dim=1)
        hidden_states = torch.cat([latent_states, img_fusion_states], dim=1)
        hidden_states = self.img_in(hidden_states)
        temb = self.time_text_embed(timestep, hidden_states)
        image_rotary_emb = self.pos_embed(img_shapes, hidden_states.device)
        hidden_states_all = []
        layers = len(self.transformer_blocks)
        for (index_block, block) in enumerate(self.transformer_blocks):
            hidden_states = block(hidden_states=hidden_states, temb=temb, image_rotary_emb=image_rotary_emb, joint_attention_kwargs=attention_kwargs)
        hidden_states = self.norm_out(hidden_states, temb)
        output = self.proj_out(hidden_states)
        if not return_dict:
            return (output, hidden_states_all)
        return Transformer2DModelOutput(sample=output, hidden_states=hidden_states_all)
