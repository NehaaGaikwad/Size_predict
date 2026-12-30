"""Backend tests. Run:  .venv\\Scripts\\python.exe -m unittest discover tests -v

No trained VisionFit model exists in this repository, so nothing here says
anything about measurement accuracy. The pipeline test uses random weights in
a temporary folder purely to prove the code runs; its numbers are meaningless.
"""
import io
import os
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["VISIONFIT_NO_MESH"] = "1"  # keep API tests fast; see test_mesh.py

from fastapi.testclient import TestClient

import server
from src.utils import recommend_size

SAMPLE = ROOT / "assets" / "image.png"  # photo shipped with the repository


def encode(image, fmt="PNG", **kwargs):
    buf = io.BytesIO()
    image.save(buf, fmt, **kwargs)
    return buf.getvalue()


class SizeChartTests(unittest.TestCase):
    def test_matching_bands(self):
        sizes = recommend_size({"chest_cm": 94, "waist_cm": 78})
        self.assertEqual(sizes["Generic International"], "M")

    def test_mismatched_bands_take_larger_not_xxl(self):
        for chest, waist in ((94, 70), (86, 78)):
            sizes = recommend_size({"chest_cm": chest, "waist_cm": waist})
            self.assertEqual(sizes["Generic International"], "M")

    def test_extremes(self):
        self.assertEqual(set(recommend_size({"chest_cm": 60, "waist_cm": 50}).values()), {"XS"})
        self.assertEqual(set(recommend_size({"chest_cm": 140, "waist_cm": 120}).values()), {"XXL"})

    def test_missing_measurement_is_an_error(self):
        with self.assertRaises(KeyError):
            recommend_size({})


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(server.app)
        cls.client.__enter__()
        cls.photo = Image.open(SAMPLE).convert("RGB")

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def post(self, data, name="photo.png"):
        return self.client.post("/predict", files={"file": (name, data)})

    def assert_error(self, response, status, text):
        self.assertEqual(response.status_code, status, response.text)
        self.assertIn(text, response.json()["detail"])

    def test_status_reports_model_state(self):
        body = self.client.get("/").json()
        self.assertEqual(body["model_loaded"], server.predictor is not None)

    def test_rejects_non_image(self):
        self.assert_error(self.post(b"hello"), 400, "not a readable image")

    def test_rejects_empty(self):
        self.assert_error(self.post(b""), 400, "empty")

    def test_rejects_other_format(self):
        self.assert_error(self.post(encode(self.photo, "GIF"), "a.gif"), 415, "JPEG and PNG")

    def test_rejects_too_large(self):
        self.assert_error(self.post(b"0" * (server.MAX_UPLOAD_BYTES + 1)), 413, "10 MB")

    def test_blank_image_has_no_person(self):
        blank = Image.new("RGB", (600, 800), "gray")
        self.assert_error(self.post(encode(blank)), 422, "No person")

    def test_cropped_body_is_rejected(self):
        w, h = self.photo.size
        upper = self.photo.crop((0, 0, w, h // 2))
        self.assert_error(self.post(encode(upper)), 422, "Not clearly visible")

    def test_full_body_without_model_returns_503(self):
        if server.predictor is not None:
            self.skipTest("a real model is installed")
        self.assert_error(self.post(encode(self.photo)), 503, "passed the pose check")

    def test_exif_rotation_is_applied(self):
        if server.predictor is not None:
            self.skipTest("a real model is installed")
        sideways = self.photo.rotate(90, expand=True)
        exif = Image.Exif()
        exif[0x0112] = 6  # "rotate 90 degrees clockwise to display"
        data = encode(sideways, "JPEG", exif=exif)
        self.assert_error(self.post(data, "a.jpg"), 503, "passed the pose check")


class PipelineSmokeTest(unittest.TestCase):
    """Code path only, with random weights. The outputs mean nothing."""

    def test_predictor_runs_and_rejects_no_person(self):
        import torch
        from sklearn.preprocessing import StandardScaler
        from src.model import VisionFitModel
        from src.predictor import VisionFitPredictor
        from src.utils import PoseError

        lm_cols = ["shoulder_w_norm", "hip_w_norm", "leg_torso_ratio"]
        targets = ["chest_cm", "waist_cm"]
        rng = np.random.default_rng(0)
        meta = {
            "lm_scaler": StandardScaler().fit(rng.random((5, len(lm_cols)))),
            "target_scaler": StandardScaler().fit(rng.random((5, len(targets)))),
            "landmark_cols": lm_cols,
            "target_cols": targets,
        }
        with tempfile.TemporaryDirectory() as tmp:
            model_path, scaler_path = Path(tmp, "m.pth"), Path(tmp, "s.pkl")
            torch.save(VisionFitModel(len(lm_cols), len(targets)).state_dict(), model_path)
            scaler_path.write_bytes(pickle.dumps(meta))
            predictor = VisionFitPredictor(str(model_path), str(scaler_path))

        result = predictor.predict(str(SAMPLE))
        self.assertEqual(set(result["measurements"]), set(targets))
        self.assertEqual(len(result["sizes"]), 5)
        self.assertTrue(result["pose_detected"])
        with self.assertRaises(PoseError):
            predictor.predict(Image.new("RGB", (400, 600), "gray"))


if __name__ == "__main__":
    unittest.main()
