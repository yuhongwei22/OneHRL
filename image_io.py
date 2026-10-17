"""Image pairing and output validation for OneHRL, without a PyTorch dependency."""
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def paired_images(vis, ir, file_list=None):
    """Return sorted pairs; require identical filenames for directory inputs."""
    vis, ir = Path(vis), Path(ir)
    if vis.is_file() and ir.is_file():
        if file_list is not None:
            raise ValueError("--file-list requires directory inputs.")
        if vis.suffix.lower() not in IMAGE_SUFFIXES or ir.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError("Input files must use a supported image extension.")
        return [(vis, ir)]
    if not vis.is_dir() or not ir.is_dir():
        raise ValueError("VIS and IR must both be existing files or both be existing directories.")
    vis_names = {p.name for p in vis.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}
    ir_names = {p.name for p in ir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}
    if file_list is not None:
        names = [Path(line.strip()).name for line in Path(file_list).read_text().splitlines() if line.strip()]
        if len(names) != len(set(names)):
            raise ValueError("The file list contains duplicate filenames.")
        requested = set(names)
        missing_vis, missing_ir = requested - vis_names, requested - ir_names
    else:
        requested = vis_names | ir_names
        missing_vis, missing_ir = ir_names - vis_names, vis_names - ir_names
    if missing_vis or missing_ir:
        details = []
        if missing_vis:
            details.append("missing VIS: " + ", ".join(sorted(missing_vis)[:10]))
        if missing_ir:
            details.append("missing IR: " + ", ".join(sorted(missing_ir)[:10]))
        raise ValueError("Unpaired images (" + "; ".join(details) + ").")
    if not requested:
        raise ValueError("No image pairs found.")
    return [(vis / name, ir / name) for name in sorted(requested)]


def separate_output(output, inputs):
    """Protect input folders from being overwritten by generated output."""
    output = Path(output).resolve()
    for path in inputs:
        path = Path(path).resolve()
        folder = path if path.is_dir() else path.parent
        overlaps = output == folder
        if path.is_dir():
            overlaps = overlaps or folder in output.parents or output in folder.parents
        if overlaps:
            raise ValueError("The output directory must be separate from the input directories.")
    return output
