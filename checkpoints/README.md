# Checkpoint Preparation

Place the MSRS and M3FD model files in the following directories:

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
