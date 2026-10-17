"""Generate the level 0/1/2 VIS and IR degradation datasets used by OneHRL."""
import argparse
from itertools import permutations
from pathlib import Path
import random

import numpy as np
from PIL import Image
from tqdm import tqdm

from degradation.functions import (
    blur_and_downsamp2x, blur_and_downsamp4x, add_random_noise,
    add_haze_to_image, add_rain_to_image, add_ir_random_noise, add_stripe,
)
from image_io import paired_images, separate_output

VIS_OPERATORS = {
    "blur2": blur_and_downsamp2x,
    "blur4": blur_and_downsamp4x,
    "noise": add_random_noise,
    "haze": add_haze_to_image,
    "rain": add_rain_to_image,
}
IR_OPERATORS = {"noise": add_ir_random_noise, "stripe_noise": add_stripe}


def variants(operators, level):
    if level == 0:
        return [()]
    if level == 1:
        return [(name,) for name in operators]
    if level == 2:
        return list(permutations(operators, 2))
    raise ValueError("Supported degradation levels are 0, 1, and 2.")


def save_all_degraded_images(vis_image_dir, ir_image_dir, output_base_dir,
                             file_list=None, levels=(0, 1, 2), seed=42):
    levels = sorted(set(levels))
    if not levels or any(level not in (0, 1, 2) for level in levels):
        raise ValueError("Choose at least one of levels 0, 1, and 2.")
    if not 0 <= seed < 2**32:
        raise ValueError("The seed must be between 0 and 2**32 - 1.")
    if not Path(vis_image_dir).is_dir() or not Path(ir_image_dir).is_dir():
        raise ValueError("--vis-dir and --ir-dir must be existing directories.")
    pairs = paired_images(vis_image_dir, ir_image_dir, file_list)
    output = separate_output(output_base_dir, [vis_image_dir, ir_image_dir])
    random.seed(seed)
    np.random.seed(seed)
    counts = {"vis": 0, "ir": 0}
    for vis_path, ir_path in tqdm(pairs, desc="Degrading"):
        with Image.open(vis_path) as vis_file, Image.open(ir_path) as ir_file:
            originals = {"vis": vis_file.convert("RGB"), "ir": ir_file.convert("RGB")}
        for modality, operators in (("vis", VIS_OPERATORS), ("ir", IR_OPERATORS)):
            for level in levels:
                for combination in variants(operators, level):
                    target = output / modality / f"level_{level}"
                    if combination:
                        target = target / "_".join(combination)
                    target.mkdir(parents=True, exist_ok=True)
                    image = originals[modality].copy()
                    for name in combination:
                        image = operators[name](image)
                    image.save(target / vis_path.name)
                    counts[modality] += 1
    print(f"Saved {counts['vis']} VIS and {counts['ir']} IR images to {output}; seed={seed}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vis-dir", required=True, type=Path)
    parser.add_argument("--ir-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--file-list", type=Path, help="Optional list of filenames or paths; basenames are used.")
    parser.add_argument("--levels", type=int, choices=(0, 1, 2), nargs="+", default=[0, 1, 2])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        save_all_degraded_images(args.vis_dir, args.ir_dir, args.output_dir,
                                 args.file_list, args.levels, args.seed)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
