"""Nine-photo handoff, follow-up edits and export, without network or weights."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from src.agent import workflow
from src.agent.planner import Job
from src.agent.writing import caption_limit, generate
from src.models.vlm_model import VisionConfig
from src.modules.album import bind_references
from src.moment import _visual_affinity


class MomentWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(TemporaryDirectory()))
        descriptions = ["窗台", "花束", "剧院", "海边", "街角的黄伞", "树影", "舞台", "黄伞倒影", "剪影"]
        self.rows = [{"image_id": f"private-{i}", "image_path": str(self.out / f"{i}.jpg"),
                      "description": desc, "status": "ok", "aesthetic_score": 9-i}
                     for i, desc in enumerate(descriptions, 1)]
        self.s = dict(job=Job(request={"count": 9}, order="selection"),
                      planning={}, ordered=self.rows, out=self.out, notes=[], offline=True, previous={})
        self.enterContext(patch("src.agent.writing.VisionConfig.read", return_value=VisionConfig("test")))
        self.reply = self.enterContext(patch("src.agent.writing.respond"))

    def answer(self, line, evidence):
        data = json.dumps({"caption": line, "evidence": evidence})
        self.reply.return_value = {"status": "completed", "output": [
            {"type": "message", "content": [{"type": "output_text", "text": data}]}]}

    def test_story_to_numbered_writer_and_export(self):
        self.s.update(workflow.arrange(self.s))
        self.s["offline"] = False
        line = "图五的黄伞，走到第8张就只剩倒影了。" + "这一小段路，走得比想象中慢，连水洼里的一点颜色都想留下来。"
        self.assertGreater(len(line), 40)
        self.answer(line, ["5", "8"])
        self.s.update(workflow.write(self.s))
        self.assertEqual(self.s["caption"]["positions"], {"private-5": 5, "private-8": 8})
        prompt = self.reply.call_args.args[1]["input"]
        self.assertNotIn("private-", prompt)
        self.assertNotIn("40 字", prompt)
        material = json.loads(prompt.split("\n", 1)[1])
        self.assertEqual(material["story"]["focus"], {"term": "黄伞", "evidence": ["5", "8"]})
        self.assertEqual(sum(material["story"]["groups"], []), list("123456789"))
        for row in self.rows:
            Image.new("RGB", (32, 32), "red").save(row["image_path"])
        workflow.render(self.s)
        self.assertEqual((self.out / "post/caption.txt").read_text(encoding="utf8").strip(), line)
        self.assertEqual(len(list((self.out / "post/tiles").glob("*.jpg"))), 9)

    def test_swap_remaps_numbers_without_reranking_or_model(self):
        current = self.rows.copy()
        current[4], current[7] = current[7], current[4]
        old = {"caption": "图五和第8张", "evidence": ["private-5", "private-8"],
               "positions": {"private-5": 5, "private-8": 8}, "source": "writer"}
        self.s.update(previous={"ordered": self.rows, "caption": old}, ordered=current)
        self.s["job"].action, self.s["job"].order, self.s["job"].swap = "layout", "auto", [5, 8]
        self.s.update(workflow.arrange(self.s))
        self.assertEqual(self.s["ordered"], current)
        result = workflow.write(self.s)["caption"]
        self.assertEqual(result["caption"], "图八和第5张")
        self.assertEqual(result["positions"], {"private-5": 8, "private-8": 5})
        self.reply.assert_not_called()

    def test_rewrite_reuses_story_and_respects_bans(self):
        self.s.update(workflow.arrange(self.s))
        old = workflow.write(self.s)["caption"]
        self.assertEqual(set(old["evidence"]), {"private-5", "private-8"})
        self.s["previous"] = dict(ordered=self.rows, story=self.s["story"], caption=old)
        self.s["job"].action = "caption"
        self.s["job"].tone = "不要图号，最多六个字"
        with patch("src.agent.workflow.make_moment", side_effect=AssertionError):
            self.s.update(workflow.arrange(self.s))
        result = workflow.write(self.s)["caption"]
        self.assertLessEqual(len(result["caption"]), 6)
        self.assertNotIn("图", result["caption"])
        self.reply.assert_not_called()

    def test_missing_evidence_or_replaced_photo(self):
        self.answer("图五和图八", ["5"])
        result = generate(self.rows, "轻松", False)
        self.assertEqual(result["source"], "local")
        self.assertNotIn("图八", result["caption"])
        before = [r["image_id"] for r in self.rows]
        after = before.copy()
        after[4] = "new"
        with self.assertRaises(ValueError):
            bind_references(after, {"caption": "图五", "evidence": [before[4]]}, previous_order=before)

    def test_optional_limits_and_visual_cues(self):
        self.assertIsNone(caption_limit("随意"))
        self.assertEqual(caption_limit("最多 500 字"), 500)
        self.answer("长" * 51, ["1"])
        result = generate(self.rows, "最多50字", False)
        self.assertLessEqual(len(result["caption"]), 50)
        self.assertEqual(result["source"], "local")
        self.assertFalse(_visual_affinity(self.rows).any())
        for r in self.rows[:2]:
            r["attributes"] = {"dominant_colors": ["blue"], "shot_type": "unknown"}
        affinity = _visual_affinity(self.rows)
        self.assertGreater(affinity[0, 1], affinity[0, 2])
