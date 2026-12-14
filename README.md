<div align="center">

# Hybrid Reinforcement Learning for One-step Degraded Infrared and Visible Image Fusion

**NeurIPS 2026 · Spotlight**

[Hongwei Yu](https://yuhongwei22.github.io/)<sup>1,2,*</sup>, Daoqing Zha<sup>1,*</sup>, Jiawei Li<sup>1,†</sup>, Yancheng Bai<sup>2,†,‡</sup>, Lei Sun<sup>2</sup>, Xiangxiang Chu<sup>2</sup><br>
<sup>1</sup> University of Science and Technology Beijing &nbsp; <sup>2</sup> Amap, Alibaba Group<br>
<sup>*</sup> Equal contribution &nbsp; <sup>†</sup> Corresponding authors &nbsp; <sup>‡</sup> Project lead

[📄 Paper](https://arxiv.org/abs/2611.33857) · [🌐 Project Page](https://yuhongwei22.github.io/onehrl-site/) · [🪧 NeurIPS Poster](https://neurips.cc/virtual/2026/poster/148710) · [🤗 Model](https://huggingface.co/EchoSerein/OneHRL) · [🇨🇳 中文](README_zh.md)

[Method](#method) · [Results](#results) · [Getting Started](#getting-started) · [Inference](#inference) · [Citation](#citation)

</div>

**OneHRL** restores and fuses degraded infrared and visible images in a single generation step. It combines one-step distillation with hybrid reinforcement learning, using coarse-to-fine rewards to preserve global semantic coherence and object-level details.

## 🔥 News

- 🎉 Our paper has been accepted to **NeurIPS 2026** as a **Spotlight**.
- 🚀 Inference code and checkpoints for **OneHRL** are released.

<a id="method"></a>
## 🧠 Method Overview

One-step distillation transfers diffusion restoration priors into an efficient fusion generator. Hybrid reinforcement learning then combines Flow-GRPO semantic guidance with a SAM-based instance reward to refine image naturalness and fine-grained structure.

![OneHRL one-step distillation framework](assets/one-step-distillation.webp)
*One-step fusion distillation.*

![OneHRL hybrid reinforcement learning framework](assets/hybrid-rl.webp)
*Hybrid reinforcement learning with coarse-to-fine rewards.*

<a id="results"></a>
## 🖼️ Qualitative Results

| Dataset | Visible | Infrared | OneHRL |
| :--- | :---: | :---: | :---: |
| MSRS | ![MSRS visible input](demo/MSRS/input/vis/12_v2_i2_00730N.png) | ![MSRS infrared input](demo/MSRS/input/ir/12_v2_i2_00730N.png) | ![MSRS fusion result](demo/MSRS/output/12_v2_i2_00730N.png) |
| M3FD | ![M3FD visible input](demo/M3FD/input/vis/12_v2_i2_169.png) | ![M3FD infrared input](demo/M3FD/input/ir/12_v2_i2_169.png) | ![M3FD fusion result](demo/M3FD/output/12_v2_i2_169.png) |

[More MSRS results](demo/MSRS/README.md) · [More M3FD results](demo/M3FD/README.md)

<a id="getting-started"></a>
## 🚀 Getting Started

### Installation

Python **3.10**, PyTorch **2.5.0**, CUDA **12.1**, and Diffusers **0.35.1**.

```bash
git clone https://github.com/yuhongwei22/OneHRL.git
cd OneHRL
conda env create -f environment.yml
conda activate onehrl
```

### Checkpoint Preparation

Download the MSRS and M3FD checkpoints from [Hugging Face](https://huggingface.co/EchoSerein/OneHRL) into `checkpoints/`:

```bash
pip install -U huggingface_hub
hf download EchoSerein/OneHRL --include "*/OneHRL/*" --local-dir checkpoints
```

This creates `checkpoints/MSRS/OneHRL/` and `checkpoints/M3FD/OneHRL/`, the default paths used by `infer.py`. See the [checkpoint preparation guide](checkpoints/README.md) for the file layout and custom locations.

### Repository Structure

```text
OneHRL/
├── infer.py                  # inference CLI
├── make_degraded_images.py   # degraded-input generator (docs/DEGRADATIONS.md)
├── pipeline_onehrl.py        # OneHRLPipeline (Diffusers)
├── image_io.py               # paired VIS/IR file handling
├── models/                   # OneHRL network and FeatureFusionBlock
├── degradation/              # degradation operators
├── checkpoints/              # model configs; weights are placed here
├── demo/                     # bundled MSRS / M3FD examples and outputs
├── docs/                     # degradation, validation, and acknowledgment notes
├── tests/                    # regression tests
├── requirements/             # degradation-only and locked dependency lists
├── requirements.txt
└── environment.yml
```

<a id="inference"></a>
## ⚙️ Inference

```text
data/
├── vis/test.png
└── ir/test.png
```

```bash
# MSRS
python infer.py --dataset msrs \
  --vis data/vis/test.png \
  --ir data/ir/test.png \
  --output-dir outputs/msrs \
  --device auto \
  --height 480 --width 640

# M3FD
python infer.py --dataset m3fd \
  --vis data/vis/test.png \
  --ir data/ir/test.png \
  --output-dir outputs/m3fd \
  --device auto \
  --height 768 --width 1024
```

<a id="citation"></a>
## 📚 Citation

```bibtex
@inproceedings{yu2026onehrl,
  title     = {Hybrid Reinforcement Learning for One-step Degraded
               Infrared and Visible Image Fusion},
  author    = {Yu, Hongwei and Zha, Daoqing and Li, Jiawei and
               Bai, Yancheng and Sun, Lei and Chu, Xiangxiang},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## 🙏 Acknowledgements

We thank [X2Edit](https://github.com/OPPO-Mente-Lab/X2Edit), [Diffusers](https://github.com/huggingface/diffusers), and [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) for their work. See [docs/ACKNOWLEDGMENTS.md](docs/ACKNOWLEDGMENTS.md) for the component sources.

## 📄 License

[Apache License 2.0](LICENSE).
