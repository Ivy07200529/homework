"""Offline contract tests. Neither model weights nor an API key are needed."""

import io
import json
import tempfile
import unittest
from base64 import b64decode
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src import ROOT
from src.models import vlm_model
from src.modules import assessment


class AssessmentTest(unittest.TestCase):
    def setUp(self):
        local = ROOT / ".local"
        local.mkdir(exist_ok=True)
        temp = self.enterContext(tempfile.TemporaryDirectory(dir=local))
        self.path = Path(temp) / "照片.jpg"
        Image.new("RGB", (1600, 800), "red").save(self.path)
        self.enterContext(patch.object(assessment, "CACHE", Path(temp) / "cache"))
        self.score = self.enterContext(
            patch.object(assessment.aesthetic_model, "predict", return_value=4.1234)
        )
        self.post = self.enterContext(patch.object(vlm_model.requests, "post"))
        self.config = self.enterContext(patch.object(vlm_model.VisionConfig, "read"))
        self.config.return_value = vlm_model.VisionConfig("test-only")
        self.post.return_value.status_code = 200
        self.details = {
            "attributes": {
                "composition": "unknown",
                "color_style": "unknown",
                "lighting": "unknown",
                "scene": "unknown",
                "mood": "unknown",
                "subject": "unknown",
                "objects": [],
                "people_count": None,
                "has_visible_face": None,
                "scene_types": ["unknown"],
                "photography_style": ["unknown"],
                "shot_type": "unknown",
                "environment": "unknown",
                "time_of_day": "unknown",
                "visual_elements": ["unknown"],
            },
            "description": "红色画面",
            "explanation": "红色覆盖整个画面，色调统一。",
        }
        self.reply = {
            "status": "completed",
            "output": [
                {"type": "reasoning"},
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": json.dumps(self.details)}],
                },
            ],
            "usage": {"input_tokens": 120, "output_tokens": 40},
        }
        self.post.return_value.json.return_value = self.reply

    def test_concurrent_requests_keep_order_and_deduplicate(self):
        from threading import Barrier

        from src.modules.vision_batch import analyze_batch

        other = self.path.with_name("other.jpg")
        Image.new("RGB", (20, 20), "blue").save(other)
        barrier = Barrier(2, timeout=5)

        def reply(*args, **kwargs):
            barrier.wait()
            return self.post.return_value

        self.post.side_effect = reply
        rows, report = analyze_batch([other, self.path, other], workers=2)
        self.assertEqual(report["peak"], 2)
        self.assertEqual(self.post.call_count, 2)
        self.assertEqual([r["image_path"] for r in rows], list(map(str, [other, self.path, other])))
        self.assertTrue(rows[2]["cache_hit"]["vision"])
        self.assertIsNone(rows[2]["usage"])
        self.assertEqual(analyze_batch([other, self.path])[1]["pending"], 0)

    def test_failed_batch_retries_only_transient_errors(self):
        from src.modules.vision_batch import prepare

        with (
            patch("src.modules.vision_batch.time.sleep"),
            patch.object(
                vlm_model, "analyze", side_effect=[vlm_model.VisionError("HTTP 503"), self.details]
            ) as call,
        ):
            result = prepare([self.path], workers=1, progress=None)
            self.assertEqual(call.call_count, 2)
            self.assertEqual(result["errors"], 0)
        with self.assertRaises(ValueError):
            prepare([self.path], workers=25)

    def test_auth_failure_stops_new_calls(self):
        from src.modules.vision_batch import prepare

        other = self.path.with_name("other.jpg")
        Image.new("RGB", (20, 20), "blue").save(other)
        self.post.return_value.status_code = 401
        result = prepare([self.path, other], workers=1, progress=None)
        self.assertEqual(result["errors"], 2)
        self.post.assert_called_once()

    def test_batch_order_invalid_file_and_reuse(self):
        bad = self.path.with_name("broken.jpg")
        bad.write_bytes(b"broken")
        rows = assessment.assess_photos([bad, self.path, self.path])
        self.assertEqual([r["status"] for r in rows], ["error", "score_only", "score_only"])
        self.assertTrue(rows[2]["cache_hit"]["score"])
        self.score.assert_called_once()
        self.post.assert_not_called()
        self.config.assert_not_called()

    def test_empty_key_preserves_score(self):
        self.config.return_value = vlm_model.VisionConfig("")
        row = assessment.assess_photos([self.path], vision=True)[0]
        self.assertEqual(row["status"], "partial")
        self.assertEqual(row["aesthetic_score"], 4.1234)
        self.post.assert_not_called()

    def test_full_contract_and_cache(self):
        first, second = assessment.assess_photos([self.path, self.path], vision=True)
        self.assertEqual(first["status"], "ok")
        self.assertEqual(first["description"], self.details["description"])
        self.assertEqual(first["usage"]["input_tokens"], 120)
        self.assertTrue(second["cache_hit"]["vision"])
        self.assertIsNone(second["usage"])
        self.post.assert_called_once()
        self.assertEqual(self.post.call_args.args[0], "https://api.openai.com/v1/responses")
        body = self.post.call_args.kwargs["json"]
        self.assertEqual(body["model"], "gpt-6-luna")
        self.assertNotIn("aesthetic_score", json.dumps(body))
        fmt = body["text"]["format"]
        self.assertTrue(fmt["strict"])
        self.assertFalse(fmt["schema"]["$defs"]["Attributes"]["additionalProperties"])
        url = body["input"][0]["content"][1]["image_url"]
        with Image.open(io.BytesIO(b64decode(url.split(",")[1]))) as img:
            self.assertEqual(img.size, (1280, 640))

    def test_http_failure_only_retries_vision(self):
        self.post.return_value.status_code = 429
        row = assessment.assess_photos([self.path], vision=True)[0]
        self.assertIn("429", row["error"])
        self.post.return_value.status_code = 200
        row = assessment.assess_photos([self.path], vision=True)[0]
        self.assertEqual(row["status"], "ok")
        self.score.assert_called_once()

    def test_invalid_api_output_not_cached(self):
        part = self.reply["output"][1]["content"][0]
        for text in [
            "broken",
            "{}",
            json.dumps({**self.details, "description": "  "}),
            json.dumps({**self.details, "aesthetic_score": 10}),
        ]:
            part["text"] = text
            row = assessment.assess_photos([self.path], vision=True)[0]
            self.assertEqual(row["status"], "partial")
            self.assertEqual(row["aesthetic_score"], 4.1234)
        self.assertEqual(self.post.call_count, 4)
