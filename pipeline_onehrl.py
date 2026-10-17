"""OneHRL inference pipeline using FeatureFusionBlock and a pretrained image VAE."""
import torch
from typing import Optional, Union
from PIL import Image
from diffusers.pipelines.qwenimage.pipeline_output import QwenImagePipelineOutput
from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler
from diffusers.utils.torch_utils import randn_tensor
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.image_processor import VaeImageProcessor
from models.feature_fusion import FeatureFusionBlock
from models.onehrl import OneHRL

def retrieve_latents(encoder_output: torch.Tensor, generator: Optional[torch.Generator]=None, sample_mode: str='sample'):
    """Extract sampled or deterministic VAE latents from an encoder output."""
    if hasattr(encoder_output, 'latent_dist') and sample_mode == 'sample':
        return encoder_output.latent_dist.sample(generator)
    elif hasattr(encoder_output, 'latent_dist') and sample_mode == 'argmax':
        return encoder_output.latent_dist.mode()
    elif hasattr(encoder_output, 'latents'):
        return encoder_output.latents
    else:
        raise AttributeError('Could not access latents of provided encoder_output')

class OneHRLPipeline(DiffusionPipeline):

    """Restore and fuse a VIS/IR pair with FeatureFusionBlock and the OneHRL network."""
    def __init__(self, scheduler: FlowMatchEulerDiscreteScheduler, vae: AutoencoderKLQwenImage, fusion_block: FeatureFusionBlock, transformer: OneHRL):
        super().__init__()
        self.register_modules(vae=vae, fusion_block=fusion_block, transformer=transformer, scheduler=scheduler)
        self.vae_scale_factor = 2 ** len(self.vae.temperal_downsample) if getattr(self, 'vae', None) else 8
        self.latent_channels = self.vae.config.z_dim if getattr(self, 'vae', None) else 16
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor * 2)

    @staticmethod
    def _pack_latents(latents, batch_size, num_channels_latents, height, width):
        """Pack each 2x2 VAE latent patch into one transformer token."""
        latents = latents.view(batch_size, num_channels_latents, height // 2, 2, width // 2, 2)
        latents = latents.permute(0, 2, 4, 1, 3, 5)
        latents = latents.reshape(batch_size, height // 2 * (width // 2), num_channels_latents * 4)
        return latents

    @staticmethod
    def _unpack_latents(latents, height, width, vae_scale_factor):
        """Restore packed tokens to single-frame VAE latent grids."""
        (batch_size, num_patches, channels) = latents.shape
        height = 2 * (int(height) // (vae_scale_factor * 2))
        width = 2 * (int(width) // (vae_scale_factor * 2))
        latents = latents.view(batch_size, height // 2, width // 2, channels // 4, 2, 2)
        latents = latents.permute(0, 3, 1, 4, 2, 5)
        latents = latents.reshape(batch_size, channels // (2 * 2), 1, height, width)
        return latents

    def _encode_vae_image(self, image: torch.Tensor, generator: torch.Generator):
        """Encode an image deterministically and normalize its VAE latent channels."""
        if isinstance(generator, list):
            image_latents = [retrieve_latents(self.vae.encode(image[i:i + 1]), generator=generator[i], sample_mode='argmax') for i in range(image.shape[0])]
            image_latents = torch.cat(image_latents, dim=0)
        else:
            image_latents = retrieve_latents(self.vae.encode(image), generator=generator, sample_mode='argmax')
        latents_mean = torch.tensor(self.vae.config.latents_mean).view(1, self.latent_channels, 1, 1, 1).to(image_latents.device, image_latents.dtype)
        latents_std = torch.tensor(self.vae.config.latents_std).view(1, self.latent_channels, 1, 1, 1).to(image_latents.device, image_latents.dtype)
        image_latents = (image_latents - latents_mean) / latents_std
        return image_latents

    def prepare_latents(self, vis_image, ir_image, batch_size, num_channels_latents, height, width, dtype, device, generator, latents=None):
        """Encode and pack the VIS and IR streams for OneHRL.
        
        The auxiliary initial latent supplies token dimensions; FeatureFusionBlock
        provides the pre-fused state used by inference.
        """
        height = 2 * (int(height) // (self.vae_scale_factor * 2))
        width = 2 * (int(width) // (self.vae_scale_factor * 2))
        shape = (batch_size, 1, num_channels_latents, height, width)
        dtype = self.vae.dtype if dtype is None else dtype
        vis_image_latents = None
        if vis_image is not None:
            vis_image = vis_image.to(device=device, dtype=dtype)
            if vis_image.shape[1] != self.latent_channels:
                vis_image_latents = self._encode_vae_image(image=vis_image, generator=generator)
            else:
                vis_image_latents = vis_image
            if batch_size > vis_image_latents.shape[0] and batch_size % vis_image_latents.shape[0] == 0:
                additional_image_per_prompt = batch_size // vis_image_latents.shape[0]
                (_, l, f, h, w) = vis_image_latents.shape
                vis_image_latents = vis_image_latents.repeat(1, additional_image_per_prompt, 1, 1, 1)
                vis_image_latents = vis_image_latents.view(batch_size, l, f, h, w)
            elif batch_size > vis_image_latents.shape[0] and batch_size % vis_image_latents.shape[0] != 0:
                raise ValueError(f'Cannot duplicate `image` of batch size {vis_image_latents.shape[0]} to {batch_size} latent batches.')
            else:
                vis_image_latents = torch.cat([vis_image_latents], dim=0)
            (image_latent_height, image_latent_width) = vis_image_latents.shape[3:]
            vis_image_latents = self._pack_latents(vis_image_latents, batch_size, num_channels_latents, image_latent_height, image_latent_width)
        ir_image_latents = None
        if ir_image is not None:
            ir_image = ir_image.to(device=device, dtype=dtype)
            if ir_image.shape[1] != self.latent_channels:
                ir_image_latents = self._encode_vae_image(image=ir_image, generator=generator)
            else:
                ir_image_latents = ir_image
            if batch_size > ir_image_latents.shape[0] and batch_size % ir_image_latents.shape[0] == 0:
                additional_image_per_prompt = batch_size // ir_image_latents.shape[0]
                (_, l, f, h, w) = ir_image_latents.shape
                ir_image_latents = ir_image_latents.repeat(1, additional_image_per_prompt, 1, 1, 1)
                ir_image_latents = ir_image_latents.view(batch_size, l, f, h, w)
            elif batch_size > ir_image_latents.shape[0] and batch_size % ir_image_latents.shape[0] != 0:
                raise ValueError(f'Cannot duplicate `image` of batch size {ir_image_latents.shape[0]} to {batch_size} latent batches.')
            else:
                ir_image_latents = torch.cat([ir_image_latents], dim=0)
            (image_latent_height, image_latent_width) = ir_image_latents.shape[3:]
            ir_image_latents = self._pack_latents(ir_image_latents, batch_size, num_channels_latents, image_latent_height, image_latent_width)
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(f'You have passed a list of generators of length {len(generator)}, but requested an effective batch size of {batch_size}. Make sure the batch size matches the length of the generators.')
        if latents is None:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
            latents = self._pack_latents(latents, batch_size, num_channels_latents, height, width)
        else:
            latents = latents.to(device=device, dtype=dtype)
        return (latents, vis_image_latents, ir_image_latents)

    @torch.no_grad()
    def __call__(self, ir_image: Union[torch.FloatTensor, Image.Image], vis_image: Union[torch.FloatTensor, Image.Image], height: Optional[int]=None, width: Optional[int]=None, generator: Optional[torch.Generator]=None, output_type: Optional[str]='pil', return_dict: bool=True):
        """Fuse one aligned VIS/IR pair with OneHRL using one correction at t=0.999.
        
        Height and width must be positive multiples of 16. The default output is
        a PIL image; latent output returns the corrected packed fusion tokens.
        """
        if height is None or width is None:
            raise ValueError('Both height and width must be provided.')
        if height <= 0 or width <= 0 or height % 16 or width % 16:
            raise ValueError('Height and width must be positive multiples of 16.')
        if output_type not in {'pil', 'np', 'pt', 'latent'}:
            raise ValueError('output_type must be pil, np, pt, or latent.')
        multiple_of = self.vae_scale_factor * 2
        batch_size = 1
        device = self._execution_device
        if vis_image is not None and (not (isinstance(vis_image, torch.Tensor) and vis_image.size(1) == self.latent_channels)):
            vis_image = self.image_processor.resize(vis_image, height, width)
            vis_image = self.image_processor.preprocess(vis_image, height, width)
            vis_image = vis_image.unsqueeze(2)
        if ir_image is not None and (not (isinstance(ir_image, torch.Tensor) and ir_image.size(1) == self.latent_channels)):
            ir_image = self.image_processor.resize(ir_image, height, width)
            ir_image = self.image_processor.preprocess(ir_image, height, width)
            ir_image = ir_image.unsqueeze(2)
        num_channels_latents = 16
        # Encode both image streams with the pretrained VAE.
        (latents, vis_image_latents, ir_image_latents) = self.prepare_latents(vis_image, ir_image, batch_size * 1, num_channels_latents, height, width, None, device, generator, None)
        fusion_shapes = [[(1, height // self.vae_scale_factor // 2, width // self.vae_scale_factor // 2)]] * batch_size
        # FeatureFusionBlock provides the initial pre-fused latent state.
        fusion_state = self.fusion_block(vis_image_latents, ir_image_latents, fusion_shapes)
        image_shapes = [[(1, height // self.vae_scale_factor // 2, width // self.vae_scale_factor // 2), (1, height // self.vae_scale_factor // 2, width // self.vae_scale_factor // 2), (1, height // self.vae_scale_factor // 2, width // self.vae_scale_factor // 2)]] * batch_size
        # OneHRL predicts one flow correction conditioned on VIS and IR tokens.
        (noise_pred, _) = self.transformer(vis_image_latents, ir_image_latents, fusion_state, img_shapes=image_shapes, timestep=torch.tensor([999] * fusion_state.size(0)).to(fusion_state.device) / 1000, return_dict=False)
        noise_pred = noise_pred[:, :latents.size(1)]
        # Apply the one-step flow update at the fixed timestep t=0.999.
        x_denoised = fusion_state - 0.999 * noise_pred
        self._current_timestep = None
        if output_type == 'latent':
            image = x_denoised
        else:
            # Decode the corrected fusion latent back into image space.
            latents = self._unpack_latents(x_denoised, height, width, self.vae_scale_factor)
            latents = latents.to(self.vae.dtype)
            latents_mean = torch.tensor(self.vae.config.latents_mean).view(1, self.vae.config.z_dim, 1, 1, 1).to(latents.device, latents.dtype)
            latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(latents.device, latents.dtype)
            latents = latents / latents_std + latents_mean
            image = self.vae.decode(latents, return_dict=False)[0][:, :, 0]
            image = self.image_processor.postprocess(image, output_type=output_type)
        if not return_dict:
            return (image,)
        return QwenImagePipelineOutput(images=image)
