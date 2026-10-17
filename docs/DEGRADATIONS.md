# Degradation generation

The generator applies the operators in `degradation/functions.py` to paired, spatially aligned source images. No learned model is involved.

## Operators

| Modality | Operation | Parameters / behavior |
| :--- | :--- | :--- |
| VIS | `blur2`, `blur4` | Gaussian blur with sigma 1, bicubic downsampling by 2× or 4×, then bicubic resizing to the original dimensions |
| VIS | `noise` | Gaussian noise with standard deviation 10, followed by Poisson noise with a randomly sampled scale from 70 to 90 |
| VIS | `haze` | Blend the image with white at a ratio of 0.5 |
| VIS | `rain` | Synthetic rain: `alpha=0.9`, `beta=0.6`, `value=500`, `length=50`, `angle=-30`, `w=3` |
| IR | `noise` | Grayscale conversion; Gaussian noise with standard deviation 20; Poisson noise with scale 80; salt-and-pepper probabilities 0.000003 and 0.000001; repeat to three channels |
| IR | `stripe_noise` | Gaussian noise with sampled standard deviation 3–5, plus column noise with sampled standard deviation 3–8 |

Input images should be at least 4×4 pixels when using 4× downsampling. Operations preserve the original spatial dimensions.

## Levels and ordering

| Level | Meaning | VIS variants | IR variants |
| :--- | :--- | ---: | ---: |
| 0 | Copy the source image | 1 | 1 |
| 1 | Apply one operation | 5 | 2 |
| 2 | Apply two different operations in order | 20 | 2 |

All levels yield 26 VIS and 5 IR images per source pair. `noise_rain` applies noise before rain; `rain_noise` is a different variant. Levels count operations, not severity.

## Inputs and output layout

Run `python make_degraded_images.py --help` for arguments. `--vis-dir` and `--ir-dir` must be directories whose image filenames match exactly, including extensions. Supported formats are PNG, JPG/JPEG, BMP, and TIF/TIFF, with case-insensitive extensions. Non-image files are ignored.

An optional `--file-list split.txt` contains one filename or path per nonempty line. Only each path's basename is used. Duplicates and missing selected files are errors. Without a file list, every paired image is processed in sorted filename order. The output directory must be separate from both input directories; overlapping parent/child directories are rejected. Repeated runs replace same-name generated images.

```text
outputs/degraded/
├── vis/level_0/example.png
├── vis/level_1/blur2/example.png
├── vis/level_2/noise_rain/example.png
├── ir/level_0/example.png
├── ir/level_1/noise/example.png
└── ir/level_2/noise_stripe_noise/example.png
```

The generator preserves filenames. A JPEG filename therefore produces JPEG-encoded generated images; PNG source names avoid additional lossy encoding. Level 0 copies the source image content but saving lossy formats can change encoded pixels.

## Reproducibility

`--seed` initializes Python and NumPy randomness and must be between 0 and 2³²−1; the default is 42. Identical source pixels, file selection, levels, dependency versions, and seed produce repeatable outputs. Changing the image list or selected levels changes random-number consumption. Existing degraded inputs receive additional degradations; use clean source pairs for a controlled benchmark.
