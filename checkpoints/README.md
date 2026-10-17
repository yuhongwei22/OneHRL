# Checkpoint setup

The Git repository tracks checkpoint configurations and the integrity manifest. The binary weights are kept outside Git. A fresh clone cannot run inference until the weights are copied into place, or `--model-path` points to a complete pipeline.

## Current private workspace

`zeus3` is the SSH host alias used in the prepared workspace. Configure the corresponding hostname, account, and SSH credentials first, or replace it with an accessible `user@hostname`.

The complete final models are available in the author's prepared workspace at `/share/public-nfs/OneHRL/checkpoints` on `zeus3`. From a machine with access to that SSH host, run these commands **at the root of your cloned repository**:

```bash
scp -r zeus3:/share/public-nfs/OneHRL/checkpoints/MSRS/OneHRL checkpoints/MSRS/
scp -r zeus3:/share/public-nfs/OneHRL/checkpoints/M3FD/OneHRL checkpoints/M3FD/
```

This copies the complete dataset-specific pipeline directories, including their configurations. You may copy only the dataset you need. If you are already working in `/share/public-nfs/OneHRL` on `zeus3`, its complete checkpoints are already in the default locations and no copy is necessary. If you do not have server access, obtain the complete pipelines from the authors; this private version has no public download link.

Alternatively, point inference at an existing complete directory:

```bash
python infer.py --dataset msrs \
  --model-path /share/public-nfs/OneHRL/checkpoints/MSRS/OneHRL \
  --vis demo/MSRS/input/vis/12_v2_i2_00730N.png \
  --ir demo/MSRS/input/ir/12_v2_i2_00730N.png \
  --output-dir outputs/msrs
```

The absolute path in this example is for the current server; use the location on your own machine when running elsewhere.

## Files and sizes

Each dataset-specific pipeline contains:

| File | Bytes |
| :--- | ---: |
| `vae/diffusion_pytorch_model.safetensors` | 507,591,892 |
| `fusion_block/diffusion_pytorch_model.safetensors` | 210,675,744 |
| `transformer/diffusion_pytorch_model.safetensors` | 652,260,280 |

Together these are 1,370,527,916 bytes per dataset (about 1.37 GB / 1.28 GiB), or 2,741,055,832 bytes for both. Keep `model_index.json`, each component's `config.json`, and `scheduler/scheduler_config.json` alongside the weights. Both datasets have the same architecture but have dataset-specific learned components; do not mix their files.

[manifest.json](manifest.json) contains release paths, byte sizes, SHA-256 digests, and original provenance. Weight files preserve the prepared release's binary contents. Inference uses `local_files_only=True`, so missing files are not fetched automatically. Git ignores binary weight formats; the server's original files are retained.
