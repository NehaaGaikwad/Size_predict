"""Tests for the alternative engine. The second class needs the downloaded model."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.mesh_predictor import CHECKPOINT, MeshPredictor
from src.utils import PoseError


@unittest.skipUnless(CHECKPOINT.is_file(), "run scripts/download_model.py first")
class MeshPredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = MeshPredictor()
        cls.photo = cv2.imread(str(ROOT / "assets" / "image.png"))

    def test_measurements_are_plausible(self):
        m = self.predictor.predict(self.photo)["measurements"]
        for key, low, high in (("chest_cm", 65, 130), ("waist_cm", 50, 120),
                               ("hip_cm", 70, 140), ("shoulder_cm", 28, 50)):
            self.assertTrue(low < m[key] < high, (key, m[key]))

    def test_no_person(self):
        with self.assertRaises(PoseError):
            self.predictor.predict(np.full((600, 400, 3), 128, np.uint8))


if __name__ == "__main__":
    unittest.main()
