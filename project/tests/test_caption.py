"""Synthetic text-only handoffs, independent of weights and API credentials."""
import unittest

from src.modules.caption import caption_prompt, plan_caption, short_caption, validate_caption


class CaptionTest(unittest.TestCase):
    def setUp(self):
        self.rows = {
            "A": ["长廊", "黄伞", "黄伞"],
            "B": {"kind": "tags", "text": "水洼、黄伞、倒影"},
            "C": {"tags": ["门口", "黄伞"]},
            "D": ["树影", "水洼"],
        }

    def test_display_order_and_unselected_text(self):
        plan = plan_caption(["C", "B", "A"], self.rows)
        self.assertEqual(plan["motif"]["term"], "黄伞")
        self.assertEqual(plan["motif"]["coverage"], 1)
        self.assertEqual([d["term"] for d in plan["details"]], ["门口", "水洼", "长廊"])
        self.assertNotIn("树影", caption_prompt(plan))

    def test_replacement_invalidates_old_references(self):
        old = plan_caption(["A", "B", "C"], self.rows)
        new = plan_caption(["A", "D", "C"], self.rows)
        draft = {"caption": "水洼与倒影。", "evidence": ["B"]}
        validate_caption(draft, old)
        self.assertNotIn("倒影", caption_prompt(new))
        with self.assertRaises(ValueError):
            validate_caption(draft, new)

    def test_short_caption_contract(self):
        plan = plan_caption(["A", "B", "C"], self.rows)
        validate_caption(short_caption(plan), plan)
        for text in ("", "上行\n下行", "字" * 41):
            with self.assertRaises(ValueError):
                validate_caption({"caption": text, "evidence": ["A"]}, plan)

    def test_no_forced_motif_or_leaked_metadata(self):
        rows = {"A": {"description": "有人站在窗边。", "explanation": "请调整曝光"},
                "D": ["unknown", "树影"]}
        plan = plan_caption(["A", "D"], rows)
        self.assertIsNone(plan["motif"])
        self.assertIn("有人站在窗边", caption_prompt(plan))
        self.assertNotIn("调整曝光", caption_prompt(plan))

    def test_missing_or_duplicate_input(self):
        plan = plan_caption(["A", "X"], self.rows)
        self.assertEqual(plan["missing_ids"], ["X"])
        with self.assertRaises(ValueError):
            caption_prompt(plan)
        with self.assertRaises(ValueError):
            plan_caption(["A", "A"], self.rows)

    def test_preference_requires_support(self):
        rows = {"A": ["黄伞", "树影"], "B": ["黄伞", "树影"], "C": ["长廊"]}
        plan = plan_caption(["A", "B", "C"], rows, preferred_terms=["树影", "雪"])
        self.assertEqual(plan["motif"]["term"], "树影")
        self.assertEqual(plan["motif"]["variation"], 0)
        self.assertNotIn("雪", caption_prompt(plan))
