from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageOps
import io
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from src.predictor import VisionFitPredictor
from src.mesh_predictor import MeshPredictor
from src.utils import PoseError, extract_mediapipe_features

MODELS_DIR = Path(__file__).resolve().parent / "models"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_FORMATS = {"JPEG", "MPO", "PNG"}  # MPO: multi-frame JPEG from some phones

# Initialize Predictor
predictor = None        # original VisionFit model, preferred when valid
mesh_predictor = None   # alternative engine, used when the original is missing
lock = threading.Lock()  # one prediction at a time (MediaPipe is not thread-safe)
model_error = None
pose_checker = None  # used to vet photos while no model is loaded

@asynccontextmanager
async def lifespan(app):
    global predictor, mesh_predictor, model_error, pose_checker
    try:
        predictor = VisionFitPredictor(
            model_path=str(MODELS_DIR / "visionfit_model.pth"),
            scaler_path=str(MODELS_DIR / "scalers.pkl")
        )
        print("VisionFit Model Loaded Successfully")
    except Exception as e:
        model_error = f"{type(e).__name__}: {str(e).strip().splitlines()[0]}"
        print(f"Original VisionFit model not usable: {model_error}")
        if os.environ.get("VISIONFIT_NO_MESH") != "1":
            try:
                print("Loading Multi-HMR 2 (this takes a while)...")
                mesh_predictor = MeshPredictor()
                print("Multi-HMR 2 loaded (non-commercial licence)")
            except Exception as mesh_error:
                print(f"Multi-HMR 2 not usable: {type(mesh_error).__name__}: {mesh_error}")
        pose_checker = mp.solutions.pose.Pose(
            static_image_mode=True, model_complexity=2,
            min_detection_confidence=0.5)
    yield

app = FastAPI(title="VisionFit API", lifespan=lifespan)

# Enable CORS for the local React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"status": "online", "model": "VisionFit-V1",
            "model_loaded": predictor is not None or mesh_predictor is not None,
            "engine": ("VisionFit" if predictor else
                       mesh_predictor.name if mesh_predictor else None),
            "model_error": model_error}

def decode_upload(contents: bytes) -> np.ndarray:
    """Validate an uploaded file and return it as an upright BGR array."""
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 10 MB.")
    try:
        image = Image.open(io.BytesIO(contents))
        if image.format not in ALLOWED_FORMATS:
            raise HTTPException(status_code=415, detail="Only JPEG and PNG images are supported.")
        # Phone photos are often stored sideways with a rotation tag
        image = ImageOps.exif_transpose(image).convert("RGB")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="The file is not a readable image.")
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

@app.post("/predict")
def predict_body(file: UploadFile = File(...)):
    bgr_img = decode_upload(file.file.read(MAX_UPLOAD_BYTES + 1))

    try:
        with lock:
            if predictor is not None:
                result = predictor.predict(bgr_img)
            elif mesh_predictor is not None:
                result = mesh_predictor.predict(bgr_img)
            else:
                if extract_mediapipe_features(bgr_img, [], pose_checker) is None:
                    raise PoseError("No person detected. Use a clear, well-lit, "
                                    "front-facing full-body photo.")
                raise HTTPException(status_code=503, detail=(
                    "Your photo passed the pose check, but no measurements can be "
                    "made: no usable model is installed."))
    except PoseError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        print(f"Prediction failed: {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed. See the server log.")

    # We don't want to send the BGR image back as-is in JSON
    # Clean up the result for API response
    return {
        "measurements": result["measurements"],
        "sizes": result["sizes"],
        "inference_ms": result["inference_ms"],
        "pose_detected": result["pose_detected"],
        "engine": result.get("engine", "VisionFit"),
        "notes": result.get("notes", []),
    }

if __name__ == "__main__":
    # Local only: uploaded photos are not reachable from the network
    uvicorn.run(app, host="127.0.0.1", port=8000)
