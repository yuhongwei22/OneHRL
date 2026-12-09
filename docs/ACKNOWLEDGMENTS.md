# Code and model provenance

- The OneHRL network, FeatureFusionBlock, one-step inference computation, degradation operators, and final weights were extracted from the existing Onestep research workspace. Release class names and checkpoint metadata follow the OneHRL naming convention; checkpoint tensor keys and weight values are preserved.
- The original workspace was based on [X2Edit](https://github.com/OPPO-Mente-Lab/X2Edit). Its Apache License 2.0 file is retained as [`LICENSE`](../LICENSE).
- VAE preprocessing, latent packing, decoding, scheduler infrastructure, attention utilities, and model serialization use [Hugging Face Diffusers](https://github.com/huggingface/diffusers).
- The VAE configuration identifies its pretrained source as [Qwen/Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit). The release bundles the VAE already present in the complete local pipelines; it does not bundle the full Qwen image editing model.
- The models are dataset-specific final RL pipelines for MSRS and M3FD. The full original datasets, Qwen-VL reward scorer, SAM instance extractor, teacher models, and intermediate checkpoints are not bundled.

`checkpoints/manifest.json` records the original workspace-relative source path and source SHA-256, together with the current release path, byte size, and SHA-256 for each checkpoint file. All copied checkpoint files are independent copies, without symlinks to the original workspace. Upstream code and pretrained model artifacts retain their respective license terms; this release does not replace those terms.

- Bundled demo inputs are selected from the local MSRS test images and the local M3FD source folder labelled `M3FD_only_test`. Each dataset includes 20 distinct paired source images. Degradation is generated using the release operators with their original parameters; the accompanying outputs are produced by the final dataset-specific OneHRL models. The subsets are demonstrations, not a new evaluation split.
