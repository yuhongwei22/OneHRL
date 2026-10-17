"""Run the final OneHRL models on one VIS/IR pair or paired directories."""
import argparse
from pathlib import Path

from image_io import paired_images, separate_output

ROOT = Path(__file__).resolve().parent
PRESETS = {"msrs": (480, 640), "m3fd": (768, 1024)}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PRESETS, default="msrs", help="Checkpoint and default resolution preset.")
    parser.add_argument("--model-path", type=Path, help="Override the complete local Diffusers checkpoint directory.")
    parser.add_argument("--vis", required=True, type=Path, help="VIS image file or directory.")
    parser.add_argument("--ir", required=True, type=Path, help="IR image file or directory.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N.")
    parser.add_argument("--height", type=int)
    parser.add_argument("--width", type=int)
    args = parser.parse_args(argv)
    if (args.height is None) != (args.width is None):
        parser.error("--height and --width must be supplied together.")
    if args.height is None:
        args.height, args.width = PRESETS[args.dataset]
    if args.height <= 0 or args.width <= 0 or args.height % 16 or args.width % 16:
        parser.error("--height and --width must be positive multiples of 16.")
    if args.device not in {"auto", "cpu", "cuda"} and not (
        args.device.startswith("cuda:") and args.device[5:].isdigit()
    ):
        parser.error("--device must be auto, cpu, cuda, or cuda:N.")
    return args


def run(args):
    pairs = paired_images(args.vis, args.ir)
    output = separate_output(args.output_dir, [args.vis, args.ir])
    model_path = args.model_path or ROOT / "checkpoints" / args.dataset.upper() / "OneHRL"
    if not (model_path / "model_index.json").is_file():
        raise ValueError(f"No complete checkpoint found at {model_path}.")
    # Imports are deferred so --help and input validation do not initialize PyTorch.
    import torch
    from PIL import Image
    from tqdm import tqdm
    from pipeline_onehrl import OneHRLPipeline

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available; use --device cpu.")
    pipe = OneHRLPipeline.from_pretrained(
        str(model_path), torch_dtype=torch.float32, local_files_only=True,
    ).to(device)
    for module in (pipe.vae, pipe.fusion_block, pipe.transformer):
        module.eval()
    output.mkdir(parents=True, exist_ok=True)
    print(f"Model: {model_path}\nDevice: {device}; FP32; size: {args.width}x{args.height}")
    for vis_path, ir_path in tqdm(pairs, desc="Fusing"):
        with Image.open(vis_path) as vis_file, Image.open(ir_path) as ir_file:
            vis_image, ir_image = vis_file.convert("RGB"), ir_file.convert("RGB")
        with torch.inference_mode():
            image = pipe(vis_image=vis_image, ir_image=ir_image, height=args.height, width=args.width).images[0]
        image.save(output / vis_path.name)
    print(f"Saved {len(pairs)} fused image(s) to {output}")


def main():
    args = parse_args()
    try:
        run(args)
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"Error: {exc}") from exc


if __name__ == "__main__":
    main()
