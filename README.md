# VisionFit: body measurements from one photo (local setup)

Upload a full-body photo and get estimated body measurements and clothing size
labels. Runs on a Windows laptop, CPU only.

This is a copy of [ravikrishnaj25/VisionFit](https://github.com/ravikrishnaj25/VisionFit),
made to run locally. The original application, user interface and model design
are that author's work.

> **Important**
>
> - The original trained model is **not** in the upstream repository: its two
>   model files are one identical, untrained file from a different kind of model.
> - Measurements therefore come from **Multi-HMR 2** with the **Anny** body
>   model (NAVER). Multi-HMR 2 is licensed for **non-commercial use only**.
> - The results are **estimates that have not been checked against tape
>   measurements**. Height is guessed from the photo, and size labels come from
>   generic adult charts.

## How it works

1. **MediaPipe Pose** checks that the photo shows a whole, front-facing body.
2. **Multi-HMR 2** estimates a 3D body shape from the photo.
3. **Anny** builds that body, and `src/mesh_measure.py` measures it (chest,
   waist, hip, shoulder, torso, arms, legs, height).
4. Fixed **size charts** turn chest and waist into size labels.

If valid original model files are placed in `models/`, the app uses the original
MobileNetV2 + MLP model instead.

## Quick start (Windows PowerShell)

Needs Python 3.11, Node.js 24, git and about 3 GB of free disk.

```powershell
git clone https://github.com/NehaaGaikwad/Size_predict.git VisionFit
cd VisionFit
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
cd frontend
npm ci
cd ..
.venv\Scripts\python.exe scripts\download_model.py   # 1.6 GB, about an hour or more
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

Then open http://localhost:5173. Full details and troubleshooting are in
[LOCAL_SETUP.md](LOCAL_SETUP.md).

## What is used

| Part | Tool | Version | Licence |
|---|---|---|---|
| 3D body estimation | [Multi-HMR 2](https://github.com/naver/multi-hmr2) | commit f066532 | Non-commercial |
| Body model | [Anny](https://github.com/naver/anny) | 0.6.0 | Apache 2.0 |
| Image backbone code | [DINOv3](https://github.com/facebookresearch/dinov3), fetched on first start | latest | DINOv3 licence |
| Pose check | MediaPipe | 0.10.21 | Apache 2.0 |
| Deep learning | PyTorch / TorchVision | 2.8.0 / 0.23.0 | BSD |
| Image handling | OpenCV, Pillow, NumPy | 4.11.0 / 11.3.0 / 1.26.4 | see each project |
| Backend | FastAPI, Uvicorn | 0.170.5 / 0.58.0 | MIT, BSD |
| Frontend | React, TypeScript, Vite, axios, lucide-react | 19.2 / 6.0 / 8.4 / 1.23 / 1.11 | see each project |

Model weights are not stored in this repository.

## Project layout

| Path | Purpose |
|---|---|
| `server.py` | API: upload checks and engine selection |
| `src/mesh_predictor.py`, `src/mesh_measure.py` | Multi-HMR 2 engine and measuring |
| `src/predictor.py`, `src/model.py`, `src/utils.py` | Original pipeline, pose features, size charts |
| `frontend/` | React website |
| `scripts/` | Weight download and model file check |
| `tests/` | `python -m unittest discover tests` |
| `start.ps1` | Starts backend and frontend |
| [IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md) | What was broken, what changed, what was tested |

## Licence

The upstream README shows an MIT badge, but the upstream repository contains no
licence file. Third-party components keep their own licences. Because of
Multi-HMR 2, **this setup as a whole is for non-commercial use**.
