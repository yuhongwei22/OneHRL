"""FeatureFusionBlock: VIS/IR pre-fusion for the OneHRL inference pipeline."""
import functools
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from .modules import DualStreamTransformerBlock
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin

class QwenEmbedRope(nn.Module):

    """Generate separate rotary positions for the VIS and IR latent streams."""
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

    def _image_forward(self, video_fhw_vis, video_fhw_ir, device):
        """Build VIS and IR frequencies from their single-frame latent grid shapes."""
        if self.pos_freqs.device != device:
            self.pos_freqs = self.pos_freqs.to(device)
            self.neg_freqs = self.neg_freqs.to(device)
        if isinstance(video_fhw_vis, list):
            video_fhw_vis = video_fhw_vis[0]
        if not isinstance(video_fhw_vis, list):
            video_fhw_vis = [video_fhw_vis]
        if isinstance(video_fhw_ir, list):
            video_fhw_ir = video_fhw_ir[0]
        if not isinstance(video_fhw_ir, list):
            video_fhw_ir = [video_fhw_ir]
        vid_freqs_vis = []
        max_vid_index_vis = 0
        for (idx, fhw) in enumerate(video_fhw_vis):
            (frame, height, width) = fhw
            rope_key = f'1_{idx}_{height}_{width}'
            if not torch.compiler.is_compiling():
                if rope_key not in self.rope_cache:
                    self.rope_cache[rope_key] = self._compute_video_freqs(frame, height, width, idx)
                video_freq = self.rope_cache[rope_key]
            else:
                video_freq = self._compute_video_freqs(frame, height, width, idx)
            video_freq = video_freq.to(device)
            vid_freqs_vis.append(video_freq)
            if self.scale_rope:
                max_vid_index_vis = max(height // 2, width // 2, max_vid_index_vis)
            else:
                max_vid_index_vis = max(height, width, max_vid_index_vis)
        vid_freqs_ir = []
        max_vid_index_ir = 0
        for (idx, fhw) in enumerate(video_fhw_ir):
            (frame, height, width) = fhw
            rope_key = f'2_{idx}_{height}_{width}'
            if not torch.compiler.is_compiling():
                if rope_key not in self.rope_cache:
                    self.rope_cache[rope_key] = self._compute_video_freqs(frame, height, width, idx)
                video_freq = self.rope_cache[rope_key]
            else:
                video_freq = self._compute_video_freqs(frame, height, width, idx)
            video_freq = video_freq.to(device)
            vid_freqs_ir.append(video_freq)
            if self.scale_rope:
                max_vid_index_ir = max(height // 2, width // 2, max_vid_index_ir)
            else:
                max_vid_index_ir = max(height, width, max_vid_index_ir)
        vid_freqs_vis = torch.cat(vid_freqs_vis, dim=0)
        vid_freqs_ir = torch.cat(vid_freqs_ir, dim=0)
        return (vid_freqs_vis, vid_freqs_ir)

    def _txt_forward(self, txt_seq_lens_vis, txt_seq_lens_ir, device):
        """Build frequencies from the sequence lengths of the two streams."""
        if self.pos_freqs.device != device:
            self.pos_freqs = self.pos_freqs.to(device)
        max_len = max(txt_seq_lens_vis)
        txt_freqs_vis = self.pos_freqs[:max_len, ...].to(device)
        max_len = max(txt_seq_lens_ir)
        txt_freqs_ir = self.pos_freqs[:max_len, ...].to(device)
        return (txt_freqs_vis, txt_freqs_ir)

    def forward(self, video_fhw_vis=None, video_fhw_ir=None, txt_vis=None, txt_ir=None, device=None):
        if video_fhw_vis is not None and video_fhw_ir is not None:
            return self._image_forward(video_fhw_vis, video_fhw_ir, device)
        elif txt_vis is not None and txt_ir is not None:
            return self._txt_forward(txt_vis, txt_ir, device)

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

class FeatureFusionBlock(ModelMixin, ConfigMixin):

    """Pre-fuse VIS and IR VAE tokens into the initial latent state for OneHRL.
    
    Two-stream attention exchanges information between modalities before
    projecting their concatenated channel features into packed fusion tokens.
    """
    @register_to_config
    def __init__(self, patch_size: int=2, in_channels: int=64, out_channels: Optional[int]=16, num_layers: int=2, attention_head_dim: int=128, num_attention_heads: int=12, guidance_embeds: bool=False, axes_dims_rope: Tuple[int, int, int]=(16, 56, 56), task_embeddings: torch.Tensor=None):
        super().__init__()
        self.out_channels = out_channels or in_channels
        self.inner_dim = num_attention_heads * attention_head_dim
        self.pos_embed = QwenEmbedRope(theta=10000, axes_dim=list(axes_dims_rope), scale_rope=False)
        self.vis_in = nn.Linear(in_channels, self.inner_dim)
        self.ir_in = nn.Linear(in_channels, self.inner_dim)
        self.transformer_blocks = nn.ModuleList([DualStreamTransformerBlock(dim=self.inner_dim, num_attention_heads=num_attention_heads, attention_head_dim=attention_head_dim) for _ in range(num_layers)])
        self.out = nn.Linear(self.inner_dim * 2, self.inner_dim)
        self.norm_out = nn.LayerNorm(self.inner_dim, eps=1e-06)
        self.proj_out = nn.Linear(self.inner_dim, patch_size * patch_size * self.out_channels, bias=False)

    def forward(self, vis_states: torch.Tensor, ir_states: torch.Tensor=None, img_shapes: Optional[List[Tuple[int, int, int]]]=None, txt_lens: Optional[List[int]]=None, attention_kwargs: Optional[Dict[str, Any]]=None, return_dict: bool=True, task_embeddings: torch.Tensor=None):
        """Return pre-fused latent tokens from paired VIS and IR token sequences."""
        vis_states = self.vis_in(vis_states)
        ir_states = self.ir_in(ir_states)
        ir_states_shape = ir_states.shape
        vis_states_shape = vis_states.shape
        if img_shapes is not None:
            image_rotary_emb = self.pos_embed(video_fhw_vis=img_shapes, video_fhw_ir=img_shapes, device=vis_states.device)
        elif txt_lens is not None:
            image_rotary_emb = self.pos_embed(txt_vis=txt_lens, txt_ir=txt_lens, device=vis_states.device)
        hidden_states_all = []
        for (index_block, block) in enumerate(self.transformer_blocks):
            (vis_states, ir_states) = block(hidden_states=vis_states, encoder_hidden_states=ir_states, image_rotary_emb=image_rotary_emb)
            hidden_states_all.append(vis_states)
        fusion_states = torch.cat((ir_states, vis_states), dim=-1)
        fusion_out = self.out(fusion_states)
        fusion_out = self.norm_out(fusion_out)
        output = self.proj_out(fusion_out)
        return output
