<div align="center">

# OneHRL

### Hybrid Reinforcement Learning for One-step Degraded Infrared and Visible Image Fusion

**NeurIPS 2026 · Spotlight**

[Hongwei Yu](https://yuhongwei22.github.io/)<sup>*</sup>, Daoqing Zha<sup>*</sup>, Yancheng Bai, Jiawei Li, Lei Sun, Xiangxiang Chu  
<sup>*</sup> 共同贡献

[项目主页](https://onehrl-research-1017.cuddlyrose11.chatgpt.site/) · [论文](https://onehrl-research-1017.cuddlyrose11.chatgpt.site/assets/onehrl-paper.pdf) · [English](README.md)

</div>

OneHRL 面向退化条件下的红外与可见光图像融合，通过**一次 Transformer 前向传播**完成生成。单步蒸馏提高推理效率，混合强化学习利用由粗到细的奖励，进一步优化全局语义一致性和目标级细节。

本仓库包含**推理实现**、退化数据生成工具、模型配置，以及 **40 对 demo 输入和对应的融合结果**，不包含训练脚本或完整数据集评测工具。模型二进制权重单独保存，运行推理前需要准备权重。目前仓库为私有，项目主页和论文链接也需要对应的网站访问权限。

## 效果展示

以下结果由最终的数据集专用 checkpoint 对内置 demo 实际生成：

| 数据集 | 退化可见光输入 | 退化红外输入 | OneHRL 输出 |
| :--- | :---: | :---: | :---: |
| MSRS | ![MSRS 可见光图像，依次添加噪声和雨](demo/MSRS/input/vis/12_v2_i2_00730N.png) | ![MSRS 红外图像，依次添加条纹和噪声](demo/MSRS/input/ir/12_v2_i2_00730N.png) | ![MSRS 示例的 OneHRL 融合结果](demo/MSRS/output/12_v2_i2_00730N.png) |
| M3FD | ![M3FD 可见光图像，依次添加噪声和雨](demo/M3FD/input/vis/12_v2_i2_169.png) | ![M3FD 红外图像，依次添加条纹和噪声](demo/M3FD/input/ir/12_v2_i2_169.png) | ![M3FD 示例的 OneHRL 融合结果](demo/M3FD/output/12_v2_i2_169.png) |

更多案例：[MSRS](demo/MSRS/README.md) · [M3FD](demo/M3FD/README.md) · [样本选择与来源](demo/README.md)。

## 快速开始

### 1. 安装环境

参考推理环境为 **Linux、Python 3.10.14、PyTorch 2.5.0 + CUDA 12.1、Diffusers 0.35.1**。建议使用 NVIDIA GPU；CPU 也可以运行，但耗时明显更长。

```bash
git clone https://github.com/Echo-Serein/OneHRL.git
cd OneHRL
conda env create -f environment.yml
conda activate onehrl
python -m pip check
```

克隆私有仓库需要有权限的 GitHub 账号。已有 Python 3.10 环境时，可改用 `python -m pip install -r requirements-lock.txt`。锁定文件记录经过验证的完整依赖版本；[requirements.txt](requirements.txt) 仅固定直接依赖。CUDA wheel 自带运行库，GPU 推理仍需要兼容的 NVIDIA 驱动。

### 2. 准备权重

MSRS 和 M3FD 分别使用各自的最终 RL checkpoint。**Git 仓库仅包含配置，不包含六个 `.safetensors` 权重文件。** 每套完整模型都需要 VAE、融合模块和主网络的权重及配置：

```text
checkpoints/
├── MSRS/OneHRL/
│   ├── model_index.json
│   ├── scheduler/scheduler_config.json
│   ├── vae/{config.json,diffusion_pytorch_model.safetensors}
│   ├── fusion_block/{config.json,diffusion_pytorch_model.safetensors}
│   └── transformer/{config.json,diffusion_pytorch_model.safetensors}
├── M3FD/OneHRL/                 # 相同目录结构
└── manifest.json
```

单套 FP32 权重约 **1.37 GB**，两套共约 **2.74 GB**。这些数字是文件大小，不是显存需求。按照[权重准备说明](checkpoints/README.md)复制私有权重，或用 `--model-path` 指向已有的完整模型目录。目前私有准备版本尚未提供公开权重下载。

推理仅加载本地文件，不需要 Qwen-VL、SAM、teacher、文本提示词或外部评分服务。

### 3. 运行内置示例

准备好 MSRS 权重后，直接运行这组仓库内已有的输入：

```bash
python infer.py --dataset msrs \
  --vis demo/MSRS/input/vis/12_v2_i2_00730N.png \
  --ir demo/MSRS/input/ir/12_v2_i2_00730N.png \
  --output-dir outputs/msrs-single
```

结果保存到 `outputs/msrs-single/12_v2_i2_00730N.png`，对应的已保存参考结果位于 `demo/MSRS/output/`。

准备好 M3FD 权重后，可批量处理其全部 20 组示例：

```bash
python infer.py --dataset m3fd \
  --vis demo/M3FD/input/vis --ir demo/M3FD/input/ir \
  --output-dir outputs/m3fd
```

上述命令使用新的输出目录，不会覆盖仓库自带的参考输出。

## 处理自己的图像

输入可以是两张图片，也可以是两个目录。目录输入按照**完整文件名配对，包括扩展名**。两种模态应提前完成空间配准；程序会将它们缩放到指定输出尺寸。

| 参数 | 默认值或行为 |
| :--- | :--- |
| `--dataset` | 默认 `msrs`；可选 `msrs`、`m3fd`，决定模型和默认尺寸 |
| `--vis`、`--ir` | 必填；必须同时为文件，或同时为目录 |
| `--output-dir` | 必填；须与输入目录分开，同名输出会被覆盖 |
| `--model-path` | 可选，指向另一套完整的本地 Diffusers 模型目录 |
| `--device` | 默认 `auto`；也支持 `cpu`、`cuda`、`cuda:N` |
| `--height`、`--width` | MSRS 默认高×宽 **480×640**，M3FD 为 **768×1024**；覆盖时须同时提供 |

高宽必须是正数且为 16 的倍数。CLI 使用 FP32 并逐对推理。输出沿用 VIS 文件名，因此 `.jpg` 文件名会产生 JPEG 输出；需要无损结果时使用 PNG 文件名。非图像文件会被忽略，空目录或缺失配对会在加载模型前报错。默认权重路径相对于 `infer.py` 定位，也支持从其他目录调用该脚本。

### Python API

准备完整权重后，在仓库根目录运行。下面使用 CUDA；CPU 运行时将 `.to("cuda")` 改为 `.to("cpu")`：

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

## 方法概览

训练流程包含特征融合模块预训练、单步蒸馏和混合强化学习三个阶段。推理时，VAE 分别编码两种输入，FeatureFusionBlock 生成初始融合表示，OneHRL 主网络在 `t=0.999` 预测一次修正，再由 VAE 解码。“单步”指 Transformer 的生成步骤，不代表整个处理过程只包含一个预处理或 VAE 操作。

![OneHRL 单步蒸馏框架](assets/one-step-distillation.webp)
*论文图 2：通过单步蒸馏学习恢复与融合生成器。*

<details>
<summary>混合强化学习阶段</summary>

![OneHRL 混合强化学习框架](assets/hybrid-rl.webp)
*论文图 3：Flow-GRPO 提供全局语义引导，基于 SAM 的实例评分器优化局部细节。这些奖励模型用于训练，不参与推理。*

</details>

VAE、融合模块和主网络分别约有 126.89 M、52.67 M 和 163.06 M 参数。本仓库提供最终推理模型的结构与配置，不包含图中所示的训练入口。

## 生成退化数据

下面的命令对仓库内的 MSRS 输入生成全部 level 0/1/2 变体：

```bash
python make_degraded_images.py \
  --vis-dir demo/MSRS/input/vis --ir-dir demo/MSRS/input/ir \
  --output-dir outputs/degraded --levels 0 1 2 --seed 42
```

内置输入可能已经包含退化，该命令会在这些输入上继续施加操作。构建退化评测数据时，应使用干净、已配准的源图。

| 模态 | 可用操作 | 每张源图的 level 0 / 1 / 2 数量 |
| :--- | :--- | :--- |
| 可见光 | `blur2`、`blur4`、`noise`、`haze`、`rain` | 1 / 5 / 20 |
| 红外 | `noise`、`stripe_noise` | 1 / 2 / 2 |

level 表示**操作数量，不表示强度**。level 2 按顺序施加两个不同操作，`noise_rain` 和 `rain_noise` 是不同变体。全部级别每对源图生成 26 张 VIS 和 5 张 IR 图像，按模态、level 和操作名分目录保存。`--file-list split.txt` 可选定文件子集，支持 PNG、JPG/JPEG、BMP、TIF/TIFF。

只生成退化数据时，安装 `python -m pip install -r requirements-degradation.txt` 即可，不需要 PyTorch、CUDA 或权重。完整参数、输出目录、随机种子与列表规则见[退化生成说明](docs/DEGRADATIONS.md)。

## 验证与常见问题

运行已有的六项输入与退化回归测试：

```bash
python -m unittest discover -s tests -v
```

这些测试只需退化生成依赖，不需要 PyTorch 或模型权重。原有[验证记录](VALIDATION.md)列出了参考环境、权重完整性、选定样本的推理等价性及 demo 来源；它不是本次重新运行的性能测试，也不等同于完整数据集评测。各样本的操作与哈希见 `demo/{MSRS,M3FD}/cases.json`，生成命令和权重哈希见对应的 `run.json`。

| 问题 | 检查方法 |
| :--- | :--- |
| 找不到模型或权重 | 复制所选数据集的三组权重及配置，只复制主网络不够 |
| 图像无法配对 | VIS 和 IR 文件名必须完全相同，包括扩展名 |
| 尺寸不合法 | 同时提供高宽，均须为正数且为 16 的倍数 |
| CUDA 显存不足 | 使用空闲 GPU，或同时减小高宽；显存占用取决于尺寸 |
| CUDA 不可用 | 检查驱动及 PyTorch，或指定 `--device cpu` |
| 输出被覆盖 | 指定新的 `--output-dir`；输出文件名沿用 VIS 文件名 |

## 目录结构

```text
infer.py                    # 单图与目录推理入口
pipeline_onehrl.py          # 本地 Diffusers 推理管线
models/                     # OneHRL、融合模块与注意力实现
degradation/                # 退化操作
make_degraded_images.py     # 可复现的退化数据生成
checkpoints/                # 模型配置、权重准备指南与完整性清单
demo/                       # 每个数据集 20 对输入及对应结果
tests/                      # 六项轻量回归测试
assets/                     # 论文中的方法框图
VALIDATION.md               # 已有发布验证记录
ACKNOWLEDGMENTS.md           # 上游代码、模型与 demo 来源
```

## 引用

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

## 致谢与许可

实现基于 [X2Edit](https://github.com/OPPO-Mente-Lab/X2Edit)、[Diffusers](https://github.com/huggingface/diffusers) 及 [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) 的 VAE。仓库保留上游 Apache-2.0 [LICENSE](LICENSE)，上游模型和数据集仍遵循各自条款。具体来源见 [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md)。
