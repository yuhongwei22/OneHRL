# Release validation

> Scope: the historical sections below describe validation of the complete prepared server bundle, including binary weights. The Git repository excludes those weights. The private [checkpoint setup guide](../checkpoints/README.md), added during documentation preparation, intentionally records the server location; the earlier private-path check predates that guide. Runtime code resolves its default checkpoints relative to the source directory.

## Environment

Validation used Linux, Python 3.10.14, NVIDIA A800 80 GB, and NVIDIA driver 535.179. A new Python virtual environment was created with system site-packages disabled. Dependencies were installed from `requirements.txt`; the resulting full package snapshot is preserved in `requirements/lock.txt`.

| Direct dependency | Verified version |
| --- | --- |
| torch | 2.5.0+cu121 |
| torchvision | 0.20.0+cu121 |
| diffusers | 0.35.1 |
| transformers | 4.56.1 |
| accelerate | 1.10.0 |
| peft | 0.17.0 |
| safetensors | 0.6.2 |
| huggingface-hub | 0.34.4 |
| numpy | 1.24.1 |
| Pillow | 11.3.0 |
| opencv-python-headless | 4.10.0.84 |
| tqdm | 4.67.1 |

`python -m pip check` passed. Both final models loaded on CPU with offline mode enabled in this independent environment.

## Checkpoint integrity and inference equivalence

Every original checkpoint copy was verified against its source using SHA-256. Source and destination files have distinct inodes. Class and module naming metadata was subsequently updated for OneHRL. The manifest records the release-file digest in `sha256` and the original digest in `source_sha256`; binary weight files are unchanged. The loaded VAE, fusion block, and transformer state dictionaries exactly match their checkpoint tensor names and shapes for both datasets.

The original and release pipelines were run on the same CUDA device, in FP32, using identical inputs and output dimensions. Output tensors were compared after postprocessing and before image encoding:

| Model | Test input | Width × height | Maximum absolute error | Transformer calls |
| --- | --- | --- | ---: | ---: |
| MSRS final RL | 00004N.png, VIS blur2 + IR noise | 640 × 480 | 0.0 | 1 |
| M3FD final RL | 10.png, original VIS/IR pair | 1024 × 768 | 0.0 | 1 |

In the independent environment, the release CLI was called from outside the project directory with offline model loading enabled. MSRS single-pair inference and M3FD batch inference both succeeded. The saved PNG pixels matched the original pipeline output exactly. The batch check produced two named outputs and verified both.

These are regression checks on selected samples, not a full-dataset quality evaluation or a performance benchmark. Both models passed CPU loading. An additional 64×64 CPU inference check verified PIL output and finite fusion-latent output; full-resolution inference comparisons used CUDA.

## Degradation and input checks

All 31 level 0/1/2 variants (26 VIS and 5 IR) were compared with the original degradation implementation under the same NumPy seed. Every output pixel matched exactly.

The included six regression tests cover:

- Sorted image pairing, missing pairs, subset lists, and duplicate filenames in lists.
- Empty directories, mixed file/directory inputs, and single-file inputs.
- Protection of input directories from output writes.
- Dataset resolution presets and rejection of incomplete or invalid dimensions and devices.
- All-level output counts, ordered degradation combinations, level 0 identity, and byte-identical repeatability for the same seed.
- Selecting individual levels and rejecting invalid seeds.

The tests passed in the original reference environment and in the clean inference environment. CLI checks also confirmed that invalid dimensions and missing pairs are rejected before loading a model.

A second independent environment was installed using only `requirements/degradation.txt`, without PyTorch. The six regression tests passed there as well. The complete dependency lock passed a pip installation dry run, and the Conda configuration was parsed and checked against this lock. The release directory was also checked for invalid Python syntax, private absolute server paths, symlinks, and incomplete checkpoint manifests; all checks passed.

The full original datasets and the original baseline implementation are not included. The bundled demo examples and outputs are documented below.

## Intentional release API changes

The release pipeline removes unused training and text-prompt functions and unused inference-step arguments. The model structure, weights, and default PIL inference computation are preserved. The optional `output_type="latent"` branch now returns the corrected fusion latent, fixing the original branch that returned unused initial noise. Output dimensions are validated rather than silently rounded down.

## OneHRL naming verification

The release names are `OneHRL` for the core network, `OneHRLPipeline` for inference, and `FeatureFusionBlock` for pre-fusion. Their modules are `models.onehrl`, `pipeline_onehrl`, and `models.feature_fusion`. Both complete model directories are named `checkpoints/{MSRS,M3FD}/OneHRL`.

Python comments and docstrings were updated to describe the actual VIS/IR token streams and one-step correction. The executable AST, after normalizing the approved names and descriptions, matched the pre-renaming implementation. All six binary weight hashes remained unchanged; the checkpoint class/import metadata and manifest digests were updated. Original provenance paths and digests are retained separately in the manifest.

Both renamed models loaded with the expected classes and modules, and every loaded tensor name and shape matched its checkpoint. Full-resolution FP32 inference was repeated for MSRS (640 x 480) and M3FD (1024 x 768); maximum absolute error against the original workspace pipeline was 0.0 for both. All six input/degradation regression tests passed after renaming.

The renamed CLI was also invoked from outside the release directory with its default MSRS checkpoint path; 64 x 64 inference completed successfully.

## Bundled demo validation

Both datasets include 20 paired VIS/IR inputs from 20 distinct source images, and 20 fusion outputs generated by the final OneHRL checkpoint through the release `infer.py` CLI. The runs used FP32 with offline local checkpoint loading enabled.

| Dataset | Input pairs | Outputs | Output width x height | VIS level 0 / 1 / 2 | IR level 0 / 1 / 2 |
| --- | ---: | ---: | --- | --- | --- |
| MSRS | 20 | 20 | 640 x 480 | 4 / 8 / 8 | 4 / 10 / 6 |
| M3FD | 20 | 20 | 1024 x 768 | 4 / 8 / 8 | 4 / 10 / 6 |

Each set covers all five VIS degradation types and both IR types, with ordered two-operation combinations and mixed VIS/IR levels. MSRS uses 10 filenames from each D/N group. Source selection uses seed 42; individual degradation seeds and operation order are recorded in `demo/{MSRS,M3FD}/cases.json`.

All 80 input images and 40 outputs were checked against their recorded SHA-256 hashes. Every file is RGB, every output has the expected dimensions, and every output contains nonconstant image content. The actual inference command, model weight hashes, package version, device, timestamps, and success status are recorded in each dataset's `run.json`.

The level-2 VIS/IR case 12 from each dataset was visually inspected alongside its output as a basic scene-correspondence check. The Markdown links to all inputs, outputs, records, and previews were checked. These examples are demonstrations rather than a full-dataset quality evaluation.

## Documentation and private-repository preparation — 2026-10-17

The documentation update was checked on macOS with Python 3.12.14, NumPy 2.3.5, Pillow 12.3.0, OpenCV 4.10.0, and tqdm 4.67.1. These checks do not replace the Linux/CUDA reference validation above.

- All six existing input/degradation regression tests passed.
- All 120 bundled demo image files (80 inputs and 40 outputs) matched the SHA-256 records in `cases.json`.
- Local Markdown links were checked, and both README Python snippets parsed successfully.
- A fresh-reader review checked installation, private weight setup, actual demo paths, CLI/API behavior, and the distinction between inference and training support.
- No full-resolution GPU inference or new performance benchmark was run during this documentation update. Binary weights remain in the prepared server workspace and are not tracked by Git.
