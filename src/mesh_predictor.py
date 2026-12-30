"""Alternative engine: Multi-HMR 2 (NAVER) predicts a 3D body from one photo,
which is then measured. Used because the original VisionFit weights are missing.

Licence of the Multi-HMR 2 code and weights: NON-COMMERCIAL use only.
"""
import argparse
import time
import warnings
from pathlib import Path

import cv2
import mediapipe as mp
import torch

from .utils import PoseError, extract_mediapipe_features, recommend_size

CHECKPOINT = Path(__file__).resolve().parent.parent / "checkpoints" / "multihmr2.pt"


class MeshPredictor:
    name = "Multi-HMR 2 + Anny"

    def __init__(self, checkpoint: Path = CHECKPOINT):
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(
                f"{checkpoint} not found. Run scripts/download_model.py")
        warnings.filterwarnings("ignore", category=DeprecationWarning, module="anny")

        from multihmr2.datasets.itw_image import ImagePreproc
        from multihmr2.models.detr_root_relative.multi_hmr import (
            DETR_Root_Relative, DETRConfig)
        from .mesh_measure import MeshMeasurer

        # weights_only=True: the file cannot run code while loading
        # (argparse.Namespace only holds the training settings stored in the file)
        with torch.serialization.safe_globals([argparse.Namespace]):
            state = torch.load(checkpoint, map_location="cpu", weights_only=True,
                               mmap=True)["model_state_dict"]
        self.model = DETR_Root_Relative(DETRConfig())
        wanted = self.model.state_dict()
        result = self.model.load_state_dict(
            {k: v for k, v in state.items() if k in wanted}, strict=False)
        unloaded = [k for k, _ in self.model.named_parameters()
                    if k in result.missing_keys]
        if unloaded:
            raise RuntimeError(f"Checkpoint lacks {len(unloaded)} weights, e.g. {unloaded[:3]}")
        self.model.eval()

        body = self.model.full_body_decoder.body_model
        self.measure = MeshMeasurer(body)
        self.phenotypes = body.phenotype_labels
        self.preprocess = ImagePreproc(self.model.img_size, self.model.patch_size)
        self.pose = mp.solutions.pose.Pose(
            static_image_mode=True, model_complexity=2,
            min_detection_confidence=0.5)

    def predict(self, bgr) -> dict:
        t0 = time.time()
        if extract_mediapipe_features(bgr, [], self.pose) is None:
            raise PoseError("No person detected. Use a clear, well-lit, "
                            "front-facing full-body photo.")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with torch.inference_mode():
            people = self.model(self.preprocess(rgb).unsqueeze(0))[0]
        if len(people) == 0:
            raise PoseError("The body model could not find a person in this photo.")

        notes = []
        boxes = people.persons.j2d
        sizes_px = (boxes.amax(dim=1) - boxes.amin(dim=1)).prod(dim=-1)
        main = int(sizes_px.argmax())
        if len(people) > 1:
            notes.append("Several people found; the largest one was measured.")

        shape = people.persons.shape[main].float()
        phenotypes = {k: shape[i:i + 1] for i, k in enumerate(self.phenotypes)}
        measurements = self.measure(phenotypes)

        measurements = {k: round(v, 1) for k, v in measurements.items()}
        sizes = recommend_size(measurements)

        return {
            "measurements": measurements,
            "sizes": sizes,
            "inference_ms": round((time.time() - t0) * 1000),
            "pose_detected": True,
            "engine": self.name,
            "notes": notes,
        }
