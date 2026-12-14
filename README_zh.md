<div align="center">

# Hybrid Reinforcement Learning for One-step Degraded Infrared and Visible Image Fusion

**NeurIPS 2026 · Spotlight**

[Hongwei Yu](https://yuhongwei22.github.io/)<sup>1,2,*</sup>, Daoqing Zha<sup>1,*</sup>, Jiawei Li<sup>1,†</sup>, Yancheng Bai<sup>2,†,‡</sup>, Lei Sun<sup>2</sup>, Xiangxiang Chu<sup>2</sup><br>
<sup>1</sup> University of Science and Technology Beijing &nbsp; <sup>2</sup> Amap, Alibaba Group<br>
<sup>*</sup> 共同贡献 &nbsp; <sup>†</sup> 通讯作者 &nbsp; <sup>‡</sup> 项目负责人

[📄 论文](https://arxiv.org/abs/2611.33857) · [🌐 项目主页](https://yuhongwei22.github.io/onehrl-site/) · [🪧 NeurIPS 海报](https://neurips.cc/virtual/2026/poster/148710) · [🤗 模型](https://huggingface.co/EchoSerein/OneHRL) · [🇬🇧 English](README.md)

[方法](#method) · [效果](#results) · [环境准备](#getting-started) · [推理](#inference) · [引用](#citation)

</div>

**OneHRL** 面向退化条件下的红外与可见光图像融合，通过单步蒸馏和混合强化学习，在一次生成步骤中完成图像恢复与融合。由粗到细的奖励同时优化全局语义一致性和目标级细节。

## 🔥 News

- 🎉 论文被 **NeurIPS 2026** 接收为 **Spotlight**。
- 🚀 **OneHRL** 推理代码与模型权重已发布。

<a id="method"></a>
## 🧠 方法概览

单步蒸馏将扩散模型的恢复先验迁移到高效融合生成器中。混合强化学习进一步结合 Flow-GRPO 的全局语义引导和基于 SAM 的实例奖励，优化图像自然度与精细结构。

![OneHRL 单步蒸馏框架](assets/one-step-distillation.webp)
*单步融合蒸馏。*

![OneHRL 混合强化学习框架](assets/hybrid-rl.webp)
*由粗到细的混合强化学习。*

<a id="results"></a>
## 🖼️ 效果展示

| 数据集 | 可见光 | 红外 | OneHRL |
| :--- | :---: | :---: | :---: |
| MSRS | ![MSRS 可见光输入](demo/MSRS/input/vis/12_v2_i2_00730N.png) | ![MSRS 红外输入](demo/MSRS/input/ir/12_v2_i2_00730N.png) | ![MSRS 融合结果](demo/MSRS/output/12_v2_i2_00730N.png) |
| M3FD | ![M3FD 可见光输入](demo/M3FD/input/vis/12_v2_i2_169.png) | ![M3FD 红外输入](demo/M3FD/input/ir/12_v2_i2_169.png) | ![M3FD 融合结果](demo/M3FD/output/12_v2_i2_169.png) |

[更多 MSRS 结果](demo/MSRS/README.md) · [更多 M3FD 结果](demo/M3FD/README.md)

<a id="getting-started"></a>
## 🚀 环境准备

### 安装

Python **3.10**、PyTorch **2.5.0**、CUDA **12.1**、Diffusers **0.35.1**。

```bash
git clone https://github.com/yuhongwei22/OneHRL.git
cd OneHRL
conda env create -f environment.yml
conda activate onehrl
```

### 权重准备

从 [Hugging Face](https://huggingface.co/EchoSerein/OneHRL) 下载 MSRS 和 M3FD 权重到 `checkpoints/`：

```bash
pip install -U huggingface_hub
hf download EchoSerein/OneHRL --include "*/OneHRL/*" --local-dir checkpoints
```

下载后得到 `checkpoints/MSRS/OneHRL/` 和 `checkpoints/M3FD/OneHRL/`，即 `infer.py` 的默认路径。文件结构和自定义路径见[权重准备说明](checkpoints/README.md)。

### 目录结构

```text
OneHRL/
├── infer.py                  # 推理入口
├── make_degraded_images.py   # 退化图像生成（见 docs/DEGRADATIONS.md）
├── pipeline_onehrl.py        # OneHRLPipeline（Diffusers）
├── image_io.py               # VIS/IR 成对文件读取
├── models/                   # OneHRL 网络与 FeatureFusionBlock
├── degradation/              # 退化算子
├── checkpoints/              # 模型配置，权重放在这里
├── demo/                     # MSRS / M3FD 示例输入与结果
├── docs/                     # 退化、验证与致谢说明
├── tests/                    # 回归测试
├── requirements/             # 退化依赖与锁定的完整依赖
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
## 📚 引用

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

## 🙏 致谢

感谢 [X2Edit](https://github.com/OPPO-Mente-Lab/X2Edit)、[Diffusers](https://github.com/huggingface/diffusers) 和 [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) 的工作。组件来源见 [docs/ACKNOWLEDGMENTS.md](docs/ACKNOWLEDGMENTS.md)。

## 📄 许可

[Apache License 2.0](LICENSE)。
