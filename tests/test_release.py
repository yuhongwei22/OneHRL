"""OneHRL input and degradation regressions; no checkpoints or PyTorch required."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from image_io import paired_images, separate_output
from infer import parse_args
from make_degraded_images import save_all_degraded_images


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.vis, self.ir = self.root / "vis", self.root / "ir"
        self.vis.mkdir()
        self.ir.mkdir()
        pixels = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
        for name in ("b.png", "a.png"):
            Image.fromarray(pixels).save(self.vis / name)
            Image.fromarray(pixels[:, ::-1]).save(self.ir / name)

    def test_strict_pairs_and_file_list(self):
        self.assertEqual([v.name for v, _ in paired_images(self.vis, self.ir)], ["a.png", "b.png"])
        (self.ir / "b.png").unlink()
        with self.assertRaisesRegex(ValueError, "missing IR"):
            paired_images(self.vis, self.ir)
        file_list = self.root / "list.txt"
        file_list.write_text("example/a.png\n")
        self.assertEqual(len(paired_images(self.vis, self.ir, file_list)), 1)
        file_list.write_text("a.png\na.png\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            paired_images(self.vis, self.ir, file_list)

    def test_empty_and_mixed_inputs(self):
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaisesRegex(ValueError, "No image pairs"):
            paired_images(empty, empty)
        with self.assertRaisesRegex(ValueError, "both"):
            paired_images(self.vis / "a.png", self.ir)
        self.assertEqual(len(paired_images(self.vis / "a.png", self.ir / "b.png")), 1)

    def test_output_protection(self):
        with self.assertRaisesRegex(ValueError, "separate"):
            separate_output(self.vis, [self.vis, self.ir])
        with self.assertRaisesRegex(ValueError, "separate"):
            separate_output(self.vis / "generated", [self.vis, self.ir])
        # Single-file inputs can safely write to a new child folder.
        self.assertEqual(
            separate_output(self.vis / "generated", [self.vis / "a.png", self.ir / "a.png"]),
            (self.vis / "generated").resolve(),
        )
        with self.assertRaisesRegex(ValueError, "separate"):
            separate_output(self.vis, [self.vis / "a.png", self.ir / "a.png"])

    def test_resolution_arguments(self):
        base = ["--vis", "v", "--ir", "i", "--output-dir", "o"]
        self.assertEqual((parse_args(base).height, parse_args(base).width), (480, 640))
        args = parse_args(base + ["--dataset", "m3fd"])
        self.assertEqual((args.height, args.width), (768, 1024))
        for extra in (["--height", "64"], ["--height", "65", "--width", "64"],
                      ["--height", "0", "--width", "64"], ["--device", "bad"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(base + extra)

    def test_degradation_counts_order_and_repeatability(self):
        first, second = self.root / "first", self.root / "second"
        with contextlib.redirect_stdout(io.StringIO()):
            counts = save_all_degraded_images(self.vis, self.ir, first, seed=42)
            save_all_degraded_images(self.vis, self.ir, second, seed=42)
        self.assertEqual(counts, {"vis": 52, "ir": 10})
        self.assertEqual(len(list((first / "vis" / "level_2").iterdir())), 20)
        self.assertEqual(len(list((first / "ir" / "level_2").iterdir())), 2)
        with Image.open(first / "vis/level_2/noise_rain/a.png") as a, Image.open(first / "vis/level_2/rain_noise/a.png") as b:
            self.assertFalse(np.array_equal(np.array(a), np.array(b)))
        for f in first.rglob("*.png"):
            self.assertEqual(f.read_bytes(), (second / f.relative_to(first)).read_bytes())
        with Image.open(first / "vis/level_0/a.png") as a, Image.open(self.vis / "a.png") as b:
            np.testing.assert_array_equal(np.array(a), np.array(b))

    def test_level_selection_and_seed_validation(self):
        with contextlib.redirect_stdout(io.StringIO()):
            counts = save_all_degraded_images(self.vis, self.ir, self.root / "selected", levels=[1], seed=5)
        self.assertEqual(counts, {"vis": 10, "ir": 4})
        with self.assertRaisesRegex(ValueError, "seed"):
            save_all_degraded_images(self.vis, self.ir, self.root / "bad", seed=-1)


if __name__ == "__main__":
    unittest.main()
