# VisionFit implementation report (30 December 2026)

## Outcome

A photograph now produces estimated measurements and size labels on this laptop.
This is **not** with the original VisionFit model, whose weights are missing, but
with NAVER's Multi-HMR 2 and the Anny body model (**non-commercial licence**).
Accuracy has not been verified.

## 1. What was already working

- The React frontend installs and builds without source changes.
- The model definition, feature extraction and prediction code are consistent
  with each other (17 landmark ratios feed the network).
- The FastAPI server starts, although with no model loaded.

## 2. What was broken

| Problem | Effect |
|---|---|
| `visionfit_model.pth` and `scalers.pkl` are one identical, untrained Keras LSTM file | Model cannot load |
| No release assets, no other copy in branches or in the one fork checked | Cannot be recovered from GitHub |
| No training script or dataset anywhere in Git history (only feature preparation, later deleted) | Cannot be retrained from the repository |
| Failed pose detection fed zeros to the model and still returned measurements | Misleading output |
| "Generic International" size fell back to XXL when chest and waist bands differed | Wrong size |
| Phone photo rotation (EXIF) ignored | Sideways photos analysed |
| No upload type or size checks; raw exception text returned | Poor errors |
| Server listened on all network interfaces and allowed any web origin | Unnecessary exposure of an app that handles body photos |
| Model paths depended on the current folder | Fails when started elsewhere |
| Frontend lock file had 23 npm advisories (2 critical) | Security risk |

README inconsistencies: it describes a Streamlit dashboard and `app.py` (since
removed), a different repository name, and accuracy, latency and dataset figures
for which the repository holds no evidence. Its demo screenshot
(`assets/girl.png`) shows sizes such as "S / M" and "4 / 6", which this code
cannot produce.

## 3. What changed

The original model architecture and feature calculations are unchanged.

A second engine was added because the original cannot run. Options considered:
SHAPY (needs Linux, CUDA and registration-only files), FitMirrors (width times a
fixed depth ratio, with an empty validation table) and Multi-HMR 2 (trained
model, CPU capable, no registration). New files: `src/mesh_predictor.py`,
`src/mesh_measure.py`, `scripts/download_model.py`, `tests/test_mesh.py`. The
website shows the engine name and notes. A height field was added, then removed
at the user's request.

| File | Change |
|---|---|
| `src/utils.py` | Reject hidden, cut-off or side-on bodies; take the larger size when chest and waist differ; error instead of assuming 0 for a missing measurement |
| `src/predictor.py` | Raise an error when no pose is found |
| `server.py` | Upload validation, EXIF rotation, clear status codes, model status on `/`, pose check even without a model, localhost only, paths relative to the file |
| `frontend/package-lock.json` | `npm audit fix` within existing version ranges |
| New | `requirements-windows.txt`, `start.ps1`, `scripts/verify_model_files.py`, `tests/test_app.py`, `.gitignore`, `LOCAL_SETUP.md`, this report |

The size rule "take the larger" is a judgement call, not something the original
author specified.

## 4. What runs successfully

- `start.ps1` starts both servers with Multi-HMR 2 loaded.
- 16 of 16 tests pass.
- `npm run build` passes; `npm audit` reported 0 vulnerabilities.
- Upload through the website in Microsoft Edge, with no page errors.

## 5. What could not be verified

- Accuracy of any measurement or size, for either engine.
- The README's 1.72 cm MAE and 92% size accuracy.
- Photos of the user, loose clothing, several people or real poor lighting.
- The side-on rejection rule on a real side view.

## 6. Actual results

These runs were made while the app still had a height field. It now behaves like
the "none" row.

All use the repository's sample photo `assets/image.png`, which has a skeleton
drawn on it, or edits of it. There is no ground truth, so these show behaviour,
not correctness.

| Input | Height | Chest / waist / hip (cm) | Generic / US size |
|---|---|---|---|
| Full body | 165 | 83.6 / 77.6 / 92.3 | M / XS |
| Darkened | 165 | 83.5 / 77.6 / 92.4 | M / XS |
| Brightened | 165 | 83.3 / 77.9 / 92.8 | M / XS |
| Mirrored | 165 | 84.3 / 78.7 / 93.3 | M / S |
| Full body | none | 86.5 / 80.3 / 95.4 (height guessed 170.7) | M / S |

The 165 cm is an arbitrary test value, not this person's known height. The waist
looks large for the person pictured, which suggests a bias, but this cannot be
confirmed. Variation between edited copies was about 1 cm; that measures
consistency only. Cropped bodies, an empty image and a height of 900 were
rejected.

The model estimated this adult's age at about 11. An age filter built on that
was removed at the user's request, and adult size charts are now always applied.

## 7. Next steps

- Compare the output with real tape measurements of chest, waist and hip.
- For commercial use, replace Multi-HMR 2 or obtain a licence from NAVER.
- To return to the original VisionFit model, obtain its two trained files from
  the repository owner.
