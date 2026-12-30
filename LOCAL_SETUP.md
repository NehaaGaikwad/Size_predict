# VisionFit: local setup (Windows 11)

> **Read this first.** The original VisionFit weights are missing from the
> repository, so measurements come from a different model: NAVER's **Multi-HMR 2**
> with the **Anny** body model. Its code and weights are licensed for
> **non-commercial use only**. The numbers are estimates that have not been
> checked against tape measurements.

## Requirements

| Item | Tested with |
|---|---|
| OS | Windows 11 |
| CPU | Intel Core Ultra 5 225H |
| GPU | Intel Arc 130T (not used) |
| Python | 3.11.9 |
| Node.js / npm | 24.19.0 / 11.17.0 |
| Disk | About 3 GB free (model weights are 1.6 GB) |
| Internet | Needed for installation, the weights and the first backend start |

## Dependency versions

Exact Python pins are in `requirements-windows.txt`. `requirements.txt` is the
original, unpinned file and is kept unchanged.

| Package | Version | Note |
|---|---|---|
| torch / torchvision | 2.8.0 / 0.23.0 | CPU build, no CUDA |
| mediapipe | 0.10.21 | Provides the `mp.solutions.pose` API this code uses; some newer releases drop it |
| numpy | 1.26.4 | MediaPipe 0.10.21 requires numpy below 2 |
| opencv-contrib-python | 4.11.0.86 | Installed by MediaPipe; supplies `cv2`. Do not also install `opencv-python` |
| scikit-learn | 1.7.2 | May need to match the version that created `scalers.pkl` |
| fastapi / uvicorn | 0.170.5 / 0.58.0 | |
| multihmr2 | commit f066532 (from GitHub) | Needs git to install |
| anny | 0.6.0 | 3D body model, Apache 2.0 |

Frontend versions are locked in `frontend/package-lock.json` (React 19.2.5,
Vite 8.4.6, axios 1.23.0). Use npm; `pnpm-lock.yaml` is out of date.

## Installation

Run in PowerShell from the `VisionFit` folder:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
cd frontend
npm ci
cd ..
.venv\Scripts\python.exe scripts\download_model.py
```

The last step downloads 1.6 GB. NAVER's server limits each connection to about
25 KB/s, so the script uses 16 at once; it took about 70 minutes here. Re-run it
to resume if interrupted.

## Running

Open the `VisionFit` folder in VS Code, open a terminal, then:

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

This opens one window for the backend, one for the frontend, then the website.
Loading the model takes 1 to 3 minutes.
Press Ctrl+C in each window to stop.

To start them by hand, use two terminals:

```powershell
# Terminal 1, from VisionFit
.venv\Scripts\python.exe server.py

# Terminal 2, from VisionFit\frontend
npm run dev
```

| What | URL |
|---|---|
| Website | http://localhost:5173 |
| Backend status | http://127.0.0.1:8000/ (shows `model_loaded`) |
| API docs | http://127.0.0.1:8000/docs |

The frontend expects the backend on port 8000 and the backend accepts browser
requests only from port 5173.

## Model files

The backend uses the first of these that loads:

1. **Original VisionFit** (`models/visionfit_model.pth` and `models/scalers.pkl`).
   The repository's files are not these: both are the same untrained Keras/HDF5
   LSTM from what appears to be another project. If the owner
   (`ravikrishnaj25`) supplies real ones, check them with
   `.venv\Scripts\python.exe scripts\verify_model_files.py`. Loading a `.pkl`
   file can run code, so use only files you trust.
2. **Multi-HMR 2** (`checkpoints/multihmr2.pt`), fetched by
   `scripts/download_model.py`. SHA-256 of the file tested here:
   `fd2d9ab7010a5f590a3db2480f5f476fd3ec6afbbde80babbec0d821ba9763d6`
   (recorded after download; NAVER publishes no checksum to compare).

On its first start the backend also downloads the DINOv3 network code (not
weights) from `github.com/facebookresearch/dinov3` into
`%USERPROFILE%\.cache\torch\hub`. That code has its own licence and is not
pinned to a version.

The line `Original VisionFit model not usable` at startup is expected.

## Using the app

Use a JPEG or PNG up to 10 MB: one person, facing the camera, whole body from
head to feet, arms visible and slightly away from the body, in close-fitting
clothes. No height is asked for, so the model guesses the size of the body.
Only photograph or upload people who have agreed to it.

With the Multi-HMR 2 engine, the model estimates a 3D body shape, and the app
measures that body standing in a neutral pose (`src/mesh_measure.py`):

| Value | How it is measured |
|---|---|
| Chest | Largest tape length round the upper torso, arms excluded |
| Waist | Anny's own waist line |
| Hip | Largest tape length round the hips |
| Shoulder | Straight line between the two shoulder joints (narrower than a tailor's shoulder width) |
| Arms, legs, torso | Distances between joints |

## Responses from `/predict`

| Status | Meaning |
|---|---|
| 200 | Measurements and sizes |
| 400 | Empty file or not a readable image |
| 413 | Over 10 MB |
| 415 | Not JPEG or PNG |
| 422 | No person, body parts not visible, or turned side-on |
| 500 | Unexpected error; see the backend window |
| 503 | Photo passed the pose check, but no model is loaded |

## Common problems

| Symptom | Fix |
|---|---|
| `Original VisionFit model not usable` | Expected. See Model files |
| `Multi-HMR 2 not usable: FileNotFoundError` | Run `scripts\download_model.py` |
| First prediction or startup is slow | Normal: the model is large and runs on the CPU |
| "running scripts is disabled" | Use the `-ExecutionPolicy Bypass` command above |
| Port 8000 or 5173 already in use | Close the earlier VisionFit windows |
| `module 'mediapipe' has no attribute 'solutions'` | Install the pinned `mediapipe==0.10.21` |
| First start fails while downloading `pose_landmark_heavy.tflite` | Connect to the internet and start again |
| "Error connecting to the VisionFit API" on the website | The backend is not running; check its window |
| Red MediaPipe/absl warnings in the backend window | Normal log messages |

## Tests

```powershell
.venv\Scripts\python.exe -m unittest discover tests -v
```

The tests cover upload validation, pose rejection, size-chart logic, and both
prediction code paths. The Multi-HMR 2 tests are skipped if
the weights are absent. They do **not** measure accuracy.

## Hardware and inference

CPU only, on the Core Ultra 5 225H:

| Step | Time observed |
|---|---|
| Model load at startup | about 110 s on first load |
| One photo, model run directly | about 3 s |
| One photo, through the website | 4 to 15 s |

Intel Arc acceleration was not installed or tested; the code uses `cuda` or
`cpu`.

## Known limitations

- **Accuracy is unknown.** No tape-measured data was available.
- One photo cannot give true scale. Height is guessed, and if it is wrong all
  measurements and sizes are wrong in proportion.
- The model's age and body-type guess can be wrong. It read the adult in the
  sample photo as about 11 years old, which affects body proportions.
- Size labels come from generic adult charts, whoever is in the photo. They are
  not real brand charts, not gender-specific, and do not predict garment fit.
- Loose clothing, camera angle and posture change the result.
- Left and right limbs are always reported as equal.
- With several people, only the largest is measured.
- Pose thresholds are untuned; the side-on rule is untested on a real side view.
- "Click or drag" on the upload box: only clicking is implemented.
- `npm run lint` reports one existing `any` type error; the build succeeds.

