"""A visual grouping stays inside one nine-photo post."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from src.models.moment_writer import write_drafts, VisionConfig
from src.modules.album import choose_draft, plan_moment
from src.moment import make_moment, read_input


class MomentTest(unittest.TestCase):
    ids = list("abcdefghi")
    text = np.eye(9)

    def test_one_order_and_one_caption(self):
        cues = {key: {"opening": True} for key in "ghi"}
        cues.update(a={"pivot": True}, b={"closing": True})
        line = "A line that can exceed the old forty-character limit."
        drafts = [
            {"caption": "stale", "evidence": ["a"], "adjacent": ["a", "unknown"]},
            {"caption": "bad number", "evidence": ["a"], "positions": {"a": 3}},
            {"caption": line, "evidence": ["a", "b"], "positions": {"a": 5},
             "first_row": list("ghi"), "last": "b"},
            {"caption": "fallback", "evidence": ["b"]},
        ]
        plan = plan_moment(self.ids, self.text, observations=cues, drafts=drafts)
        self.assertCountEqual(plan["order"], self.ids)
        self.assertEqual(sum(plan["rows"], []), plan["order"])
        self.assertEqual(plan["caption"], line)
        self.assertEqual(plan["order"][4], "a")
        self.assertEqual(plan["order"][-1], "b")

    def test_groups_can_cross_a_row(self):
        for sizes in ([5, 4], [3, 2, 4], [3, 3, 3], [9]):
            labels = np.repeat(np.arange(len(sizes)), sizes)
            matrix = np.equal.outer(labels, labels).astype(float)
            post = plan_moment(self.ids, matrix)
            self.assertCountEqual([len(g) for g in post["groups"]], sizes)
            self.assertEqual(sum(post["groups"], []), post["order"])
            self.assertEqual([len(row) for row in post["rows"]], [3, 3, 3])

    def test_numbered_copy_is_invalid_after_reordering(self):
        draft = {"caption": "图五和第8张", "evidence": ["e", "h"], "positions": {"e": 5, "h": 8}}
        self.assertIsNotNone(choose_draft(self.ids, [draft]))
        self.assertIsNone(choose_draft(self.ids[::-1], [draft]))
        self.assertIsNone(choose_draft(self.ids, [{**draft, "positions": {"e": 5}}]))
        self.assertIsNone(choose_draft(self.ids, [{**draft, "evidence": ["e"]}]))

    def test_focus_comes_from_two_tags_out_of_nine(self):
        rows = {k: [k, "黄伞"] if k in "ai" else [k] for k in self.ids}
        state = {"selected_images": self.ids, "text_by_id": rows}
        result = make_moment(state, encoder=None)
        self.assertIn("黄伞", result["caption"])
        self.assertCountEqual(result["evidence"], ["a", "i"])
        self.assertEqual(result["source"], "local")
        self.assertCountEqual(result["order"], self.ids)

    def test_tsv_and_no_overlap(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "set.txt"
            path.write_text("\n".join(k + "\t" + k for k in self.ids), encoding="utf-8-sig")
            post = make_moment(read_input(path), encoder=None)
            self.assertEqual(post["evidence"], [post["order"][4]])
            self.assertIsNone(post["focus"])
            path.write_text("a\tone\na\ttwo", encoding="utf8")
            with self.assertRaises(ValueError):
                read_input(path)

    @patch("src.models.moment_writer.VisionConfig.read", return_value=VisionConfig("test"))
    @patch("src.models.moment_writer.requests.post")
    def test_optional_writer_receives_only_text(self, send, config):
        drafts = [{"caption": "图三", "evidence": [10]},
                  {"caption": "图三", "evidence": [2]},
                  {"caption": "图二", "evidence": [2]}]
        part = {"type": "output_text", "text": json.dumps({"drafts": drafts})}
        send.return_value.status_code = 200
        send.return_value.json.return_value = {
            "status": "completed", "output": [{"type": "message", "content": [part]}]}
        rows = [{"image_id": k, "image_path": "secret.png", "description": k,
                 "explanation": "secret", "aesthetic_score": 7} for k in self.ids]
        state = {"selected_images": self.ids, "aesthetic_results": rows}
        post = make_moment(state, encoder=None, writer=write_drafts)
        self.assertEqual(post["caption"], "图二")
        self.assertEqual(post["source"], "writer")
        self.assertEqual(post["evidence"], [post["order"][1]])
        material = send.call_args.kwargs["json"]["input"]
        self.assertNotIn("secret", material)
        self.assertNotIn("image_id", material)
        self.assertNotIn("aesthetic_score", material)

    def test_preferred_draft_skips_model(self):
        writer = Mock()
        state = {"selected_images": self.ids, "text_by_id": dict(zip(self.ids, self.ids)),
                 "drafts": [{"caption": "只写一处。", "evidence": ["i"]}]}
        post = make_moment(state, encoder=None, writer=writer)
        self.assertEqual(post["source"], "draft")
        writer.assert_not_called()

    def test_bad_input(self):
        for ids in (self.ids[:-1], self.ids + ["j"], self.ids[:-1] + ["a"]):
            with self.assertRaises(ValueError):
                plan_moment(ids, self.text)
        with self.assertRaises(ValueError):
            plan_moment(self.ids, self.text, np.ones(9))
