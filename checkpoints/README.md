# Checkpoint Preparation

Download the MSRS and M3FD weights from [Hugging Face](https://huggingface.co/EchoSerein/OneHRL). From the repository root:

```bash
pip install -U huggingface_hub
hf download EchoSerein/OneHRL --include "*/OneHRL/*" --local-dir checkpoints
```

The files are placed in the following directories, which `infer.py` uses by default:

```text
checkpoints/
├── MSRS/OneHRL/
│   ├── model_index.json
│   ├── scheduler/scheduler_config.json
│   ├── vae/
│   │   ├── config.json
│   │   └── diffusion_pytorch_model.safetensors
│   ├── fusion_block/
│   │   ├── config.json
│   │   └── diffusion_pytorch_model.safetensors
│   └── transformer/
│       ├── config.json
│       └── diffusion_pytorch_model.safetensors
└── M3FD/OneHRL/                 # same component layout
```

For checkpoints in another location, pass the complete pipeline directory with `--model-path`:

```bash
python infer.py --dataset msrs \
  --model-path /path/to/MSRS/OneHRL \
  --vis data/vis/test.png \
  --ir data/ir/test.png \
  --output-dir outputs/msrs
```

File sizes and SHA-256 digests are listed in [manifest.json](manifest.json).
