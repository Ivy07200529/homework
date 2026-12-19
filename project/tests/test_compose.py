"""Exercise the local photo-to-post handoff with synthetic images."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageFont

from src.compose import compose
from src.modules.layout import MARGIN, WIDTH, layout_rows


class ComposeTest(unittest.TestCase):
    def test_variable_count_order_geometry_and_margins(self):
        for n in range(1, 10):
            sizes = ([(600, 400), (300, 500), (500, 500)] * 3)[:n]
            boxes = layout_rows(sizes)
            self.assertEqual(len(boxes), n)
            right, bottom = 0, 0
            for (w, h), (x, y, rw, rh) in zip(sizes, boxes):
                self.assertLess(abs(rw - rh * w / h), 2)
                if y < bottom:
                    self.assertGreater(x, right)
                    self.assertEqual(y + rh, bottom)
                elif bottom:
                    self.assertEqual(right, WIDTH - MARGIN)
                    self.assertGreater(y, bottom)
                right, bottom = x + rw, y + rh
            self.assertEqual(right, WIDTH - MARGIN)

    def test_photo_order_orientation_and_separate_copy(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            exif = Image.Exif()
            exif[274] = 6
            Image.new("RGB", (200, 100), "red").save(root / "a.jpg", exif=exif)
            Image.new("RGB", (100, 100), "blue").save(root / "b.png")
            data = {"selected_images": ["B", "A"],
                    "aesthetic_results": [{"image_id": "A", "image_path": "a.jpg"},
                                          {"image_id": "B", "image_path": "b.png"}],
                    "text_by_id": {"A": ["red"], "B": ["blue"]},
                    "draft": {"caption": "Blue, then red.", "evidence": ["B", "A"]}}
            with patch("src.modules.layout._font", return_value=ImageFont.load_default()):
                result = compose(data, root, base_dir=root, layout="flow")
            with Image.open(root / "collage.png") as grid, Image.open(root / "post.png") as post:
                self.assertGreater(post.height, grid.height)
                self.assertEqual(post.getpixel((50, 50)), (0, 0, 255))
                x, y, w, h = result["layout"]["A"]
                self.assertAlmostEqual(w / h, 0.5, places=2)
                self.assertGreater(grid.getpixel((x + w // 2, y + h // 2))[0], 250)
            self.assertEqual((root / "caption.txt").read_text(encoding="utf8").strip(),
                             data["draft"]["caption"])

    def test_text_alone_does_not_create_a_fake_collage(self):
        with self.assertRaisesRegex(ValueError, "路径"):
            compose({"selected_images": ["x"], "aesthetic_results": [],
                     "text_by_id": {"x": "umbrella"}}, ".", layout="flow")

    def test_grid_and_tiles_follow_selection_not_input_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = []
            for i in range(9):
                name = f"{i}.png"
                image = Image.new("RGB", (90, 30), "white")
                image.paste((i * 25, 40, 60), (30, 0, 60, 30))
                image.save(root / name)
                rows.append({"image_id": str(i), "image_path": name, "status": "score_only"})
            order = list("836041725")
            data = {"selected_images": order, "aesthetic_results": rows,
                    "text_by_id": {i: ["天空", i] for i in order}}
            with patch("src.modules.layout._font", return_value=ImageFont.load_default()):
                result = compose(data, root, base_dir=root)
            self.assertIn("天空", result["caption"])
            with Image.open(root / "collage.png") as grid:
                self.assertEqual(grid.size, (1080, 1080))
                for i, key in enumerate(order):
                    x, y, w, h = result["layout"][key]
                    self.assertEqual((x, y, w, h), (36 + i % 3 * 340, 36 + i // 3 * 340, 328, 328))
                    self.assertEqual(grid.getpixel((x + 100, y + 100))[0], int(key) * 25)
                    with Image.open(root / "tiles" / f"{i+1:02d}.jpg") as tile:
                        self.assertEqual(tile.size, (1080, 1080))
                        self.assertAlmostEqual(tile.getpixel((100, 100))[0], int(key) * 25, delta=3)
            with patch("src.modules.layout._font", return_value=ImageFont.load_default()):
                compose(rows, root, base_dir=root, fit="contain", caption="Night sky.")
            with Image.open(root / "collage.png") as grid:
                self.assertEqual(grid.getpixel((60, 60)), grid.getpixel((0, 0)))
                self.assertEqual(grid.getpixel((200, 200)), (0, 40, 60))

    def test_group_portrait_keeps_both_edges(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            frame = Image.new("RGB",(120,60),"white")
            frame.paste("red",(0,0,12,60))
            frame.paste("blue",(108,0,120,60))
            frame.save(root/"group.png")
            ids=list("123456789")
            data={"selected_images":ids,"preserve_frame":["5"],
                  "aesthetic_results":[{"image_id":i,"image_path":"group.png"} for i in ids]}
            with patch("src.modules.layout._font", return_value=ImageFont.load_default()):
                compose(data,root,base_dir=root,caption="Friends")
            with Image.open(root/"tiles/05.jpg") as tile:
                self.assertGreater(tile.getpixel((30,540))[0],240)
                self.assertLess(tile.getpixel((30,540))[2],10)
                self.assertGreater(tile.getpixel((1050,540))[2],240)
                self.assertLess(tile.getpixel((1050,540))[0],10)

    def test_no_silent_grid_padding_or_truncation(self):
        for n in (8, 10):
            with self.assertRaisesRegex(ValueError, "恰好 9"):
                compose([{"image_id": str(i)} for i in range(n)], ".")
