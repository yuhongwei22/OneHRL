<div align="center">

# OneHRL

### Hybrid Reinforcement Learning for One-step Degraded Infrared and Visible Image Fusion

**NeurIPS 2026 · Spotlight**

[Hongwei Yu](https://yuhongwei22.github.io/)<sup>*</sup>, Daoqing Zha<sup>*</sup>, Yancheng Bai, Jiawei Li, Lei Sun, Xiangxiang Chu  
<sup>*</sup> Equal contribution

[Project page](https://onehrl-research-1017.cuddlyrose11.chatgpt.site/) · [Paper](https://onehrl-research-1017.cuddlyrose11.chatgpt.site/assets/onehrl-paper.pdf) · [中文说明](README_zh.md)

</div>

OneHRL restores and fuses degraded infrared and visible images with **one transformer forward pass**. One-step distillation provides efficient generation; hybrid reinforcement learning refines global semantic coherence and object-level detail through coarse-to-fine rewards.

This repository contains the **inference implementation**, degradation generation, checkpoint configurations, and **40 paired demo cases with saved fusion outputs**. Training scripts and full-dataset evaluation tools are not included. Binary model weights are distributed separately from Git; prepare them before running inference. The repository is currently private, and the linked project page and paper require access to the project site.

## Visual results

Actual outputs of the final dataset-specific checkpoints on bundled demo inputs:

| Dataset | Degraded visible input | Degraded infrared input | OneHRL output |
| :--- | :---: | :---: | :---: |
| MSRS | ![MSRS visible input with noise followed by rain](demo/MSRS/input/vis/12_v2_i2_00730N.png) | ![MSRS infrared input with stripes followed by noise](demo/MSRS/input/ir/12_v2_i2_00730N.png) | ![OneHRL output for the MSRS example](demo/MSRS/output/12_v2_i2_00730N.png) |
| M3FD | ![M3FD visible input with noise followed by rain](demo/M3FD/input/vis/12_v2_i2_169.png) | ![M3FD infrared input with stripes followed by noise](demo/M3FD/input/ir/12_v2_i2_169.png) | ![OneHRL output for the M3FD example](demo/M3FD/output/12_v2_i2_169.png) |

More examples: [MSRS](demo/MSRS/README.md) · [M3FD](demo/M3FD/README.md) · [case selection and provenance](demo/README.md).

## Quick start

### 1. Install the environment

The reference inference environment is **Linux, Python 3.10.14, PyTorch 2.5.0 + CUDA 12.1, and Diffusers 0.35.1**. An NVIDIA GPU is recommended. CPU inference is supported, with substantially longer runtimes.

```bash
git clone https://github.com/Echo-Serein/OneHRL.git
cd OneHRL
conda env create -f environment.yml
conda activate onehrl
python -m pip check
```

Cloning a private repository requires an authorized GitHub account. With an existing Python 3.10 environment, install `python -m pip install -r requirements-lock.txt` instead. The lock captures the validated dependency environment; [requirements.txt](requirements.txt) pins only direct dependencies. The CUDA wheels provide runtime libraries, but GPU inference still requires a compatible NVIDIA driver.

### 2. Prepare the checkpoints

There are two final RL checkpoints, one for each dataset. **A Git clone contains configurations, not the six `.safetensors` weight files.** Each complete pipeline needs its own VAE, fusion block, and transformer weights:

```text
checkpoints/
├── MSRS/OneHRL/
│   ├── model_index.json
│   ├── scheduler/scheduler_config.json
│   ├── vae/{config.json,diffusion_pytorch_model.safetensors}
│   ├── fusion_block/{config.json,diffusion_pytorch_model.safetensors}
│   └── transformer/{config.json,diffusion_pytorch_model.safetensors}
├── M3FD/OneHRL/                 # same layout
└── manifest.json
```

Each complete FP32 pipeline has approximately **1.37 GB of weights**; the two together have approximately **2.74 GB**. These are file sizes, not GPU memory requirements. Follow the [checkpoint setup guide](checkpoints/README.md) to copy the private weights or point `--model-path` to an existing complete pipeline. There is no public checkpoint download in this private preparation version.

Inference loads local files only. Qwen-VL, SAM, teacher models, text prompts, and external scoring services are not required.

### 3. Fuse a bundled image pair

After preparing the MSRS checkpoint, this command runs on a real included example:

```bash
python infer.py --dataset msrs \
  --vis demo/MSRS/input/vis/12_v2_i2_00730N.png \
  --ir demo/MSRS/input/ir/12_v2_i2_00730N.png \
  --output-dir outputs/msrs-single
```

The result is saved as `outputs/msrs-single/12_v2_i2_00730N.png`. The corresponding saved reference output is in `demo/MSRS/output/`.

Run all 20 M3FD examples with the M3FD checkpoint:

```bash
python infer.py --dataset m3fd \
  --vis demo/M3FD/input/vis --ir demo/M3FD/input/ir \
  --output-dir outputs/m3fd
```

These commands use new output directories and preserve the bundled reference outputs.

## Inference on your own images

Provide either two files or two directories. Directory pairs must have **identical filenames, including extensions**. Inputs must already be spatially aligned; both modalities are resized to the selected output resolution.

| Argument | Default / behavior |
| :--- | :--- |
| `--dataset` | `msrs`; choose `msrs` or `m3fd` to select the checkpoint and resolution |
| `--vis`, `--ir` | Required paths; both files or both directories |
| `--output-dir` | Required; separate from input directories; existing same-name outputs are replaced |
| `--model-path` | Optional path to a complete local Diffusers pipeline |
| `--device` | `auto`; also accepts `cpu`, `cuda`, or `cuda:N` |
| `--height`, `--width` | MSRS: **480 × 640**; M3FD: **768 × 1024**; supply both to override |

Height and width must be positive multiples of 16. CLI inference uses FP32 and processes pairs sequentially. Output names follow VIS input names; a `.jpg` input name produces a JPEG output, so use PNG input names for lossless output. Non-image files are ignored; missing pairs and empty directories are rejected before model loading. Default checkpoint paths are relative to `infer.py`, so the script can be invoked from another directory.

### Python API

Run from the repository root with a complete checkpoint. This example uses CUDA; replace `.to("cuda")` with `.to("cpu")` for CPU execution:

```python
import torch
from PIL import Image
from pipeline_onehrl import OneHRLPipeline

pipe = OneHRLPipeline.from_pretrained(
    "checkpoints/MSRS/OneHRL",
    torch_dtype=torch.float32,
    local_files_only=True,
).to("cuda")
for module in (pipe.vae, pipe.fusion_block, pipe.transformer):
    module.eval()

with Image.open("demo/MSRS/input/vis/12_v2_i2_00730N.png") as vis, \
     Image.open("demo/MSRS/input/ir/12_v2_i2_00730N.png") as ir:
    fused = pipe(
        vis_image=vis.convert("RGB"),
        ir_image=ir.convert("RGB"),
        height=480,
        width=640,
    ).images[0]
fused.save("fused.png")
```

## Method

The training pipeline has three stages: feature fusion block pretraining, one-step distillation, and hybrid reinforcement learning. At inference, the VAE encodes both inputs, the FeatureFusionBlock produces a fused representation, the OneHRL transformer predicts one correction at `t = 0.999`, and the VAE decodes the corrected result. “One-step” refers to the transformer generation step, not to the number of preprocessing or VAE operations.

![One-step distillation framework](assets/one-step-distillation.webp)
*Figure 2 of the paper: one-step distillation of the restoration and fusion generator.*

<details>
<summary>Hybrid reinforcement learning</summary>

![Hybrid reinforcement learning framework](assets/hybrid-rl.webp)
*Figure 3 of the paper: Flow-GRPO provides semantic guidance, while the SAM-based instance scorer refines local detail. These reward models are used during training, not inference.*

</details>

The checkpoint components contain approximately 126.89 M VAE, 52.67 M fusion block, and 163.06 M transformer parameters. The repository provides the final inference models' architecture and configurations; it does not include the training stages shown in these diagrams.

## Generate degraded data

Generate all level 0/1/2 variants from the included MSRS pairs:

```bash
python make_degraded_images.py \
  --vis-dir demo/MSRS/input/vis --ir-dir demo/MSRS/input/ir \
  --output-dir outputs/degraded --levels 0 1 2 --seed 42
```

The bundled inputs may already be degraded; this command applies the selected operations to those inputs. Use clean, aligned source pairs when constructing a degradation benchmark.

| Modality | Available operations | Variants per source image: level 0 / 1 / 2 |
| :--- | :--- | :--- |
| Visible | `blur2`, `blur4`, `noise`, `haze`, `rain` | 1 / 5 / 20 |
| Infrared | `noise`, `stripe_noise` | 1 / 2 / 2 |

A level counts operations, **not severity**. Level 2 applies two different operations in order: `noise_rain` and `rain_noise` are distinct variants. All levels produce 26 VIS images and 5 IR images per source pair, saved in modality/level/operator directories. Optional `--file-list split.txt` selects a filename subset. The supported formats are PNG, JPG/JPEG, BMP, and TIF/TIFF.

For degradation-only work, install `python -m pip install -r requirements-degradation.txt`; PyTorch, CUDA, and checkpoints are unnecessary. See [degradation parameters and reproducibility](docs/DEGRADATIONS.md) for the exact operators, directory layout, seed behavior, and file-list rules.

## Validation and troubleshooting

Run the six included input/degradation regressions:

```bash
python -m unittest discover -s tests -v
```

These tests need the degradation dependencies but not PyTorch or model weights. The existing [validation record](VALIDATION.md) documents the reference environment, checkpoint integrity checks, selected-sample inference equivalence checks, and bundled demo provenance. These records are not a fresh performance benchmark or a full-dataset evaluation. Per-case operations and hashes are in `demo/{MSRS,M3FD}/cases.json`; generation commands and weight hashes are in the corresponding `run.json`.

| Problem | What to check |
| :--- | :--- |
| Missing checkpoint or weights | Copy all three weight files and configs for the selected dataset; copying only the transformer is insufficient |
| Unpaired images | Match VIS and IR filenames exactly, including extensions |
| Invalid dimensions | Supply `--height` and `--width` together, both positive multiples of 16 |
| CUDA out of memory | Use an available GPU or reduce both dimensions; memory use depends on resolution |
| CUDA unavailable | Check the driver/PyTorch installation, or use `--device cpu` |
| Outputs unexpectedly overwritten | Choose a new `--output-dir`; output names follow VIS names |

## Repository layout

```text
infer.py                    # single-pair and directory inference CLI
pipeline_onehrl.py          # local Diffusers pipeline
models/                     # OneHRL, FeatureFusionBlock, attention modules
degradation/                # image degradation operators
make_degraded_images.py     # reproducible degradation generation
checkpoints/                # pipeline configs, setup guide, integrity manifest
demo/                       # 20 paired cases and saved outputs per dataset
tests/                      # six lightweight regression tests
assets/                     # method figures from the paper
VALIDATION.md               # existing release validation record
ACKNOWLEDGMENTS.md           # upstream code, model, and demo provenance
```

## Citation

```bibtex
@inproceedings{yu2026onehrl,
  title     = {Hybrid Reinforcement Learning for One-step Degraded
               Infrared and Visible Image Fusion},
  author    = {Yu, Hongwei and Zha, Daoqing and Bai, Yancheng and
               Li, Jiawei and Sun, Lei and Chu, Xiangxiang},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Acknowledgments and license

The implementation builds on [X2Edit](https://github.com/OPPO-Mente-Lab/X2Edit), [Diffusers](https://github.com/huggingface/diffusers), and the VAE from [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit). The upstream Apache-2.0 license is retained in [LICENSE](LICENSE); upstream models and datasets retain their respective terms. See [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) for detailed provenance.
