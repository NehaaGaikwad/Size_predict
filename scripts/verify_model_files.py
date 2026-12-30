"""Check that models/visionfit_model.pth and models/scalers.pkl are usable.

Run:  .venv\\Scripts\\python.exe scripts\\verify_model_files.py

WARNING: scalers.pkl is a pickle, and loading a pickle can run arbitrary code.
Only run this on files that come from a source you trust.
"""
import hashlib
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL = ROOT / "models" / "visionfit_model.pth"
SCALERS = ROOT / "models" / "scalers.pkl"

failures = []


def check(ok, message):
    print(("  PASS  " if ok else "  FAIL  ") + message)
    if not ok:
        failures.append(message)
    return ok


def kind(path):
    head = path.read_bytes()[:8]
    if head.startswith(b"\x89HDF"):
        return "HDF5 (Keras/TensorFlow format, not PyTorch or pickle)"
    if head.startswith(b"PK"):
        return "zip (normal for torch.save)"
    if head.startswith(b"\x80"):
        return "pickle"
    if head.startswith(b"version "):
        return "Git LFS pointer (real file not downloaded)"
    return f"unknown, starts with {head!r}"


def main():
    print("Files")
    for p in (MODEL, SCALERS):
        if check(p.is_file(), f"{p.name} exists"):
            print(f"        {p.stat().st_size:,} bytes, {kind(p)}")
    if failures:
        return
    digests = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (MODEL, SCALERS)]
    check(digests[0] != digests[1], "model and scaler files are different files")

    print("\nScalers")
    meta = None
    try:
        with open(SCALERS, "rb") as f:
            meta = pickle.load(f)
        check(True, "scalers.pkl deserializes")
    except Exception as e:
        check(False, f"scalers.pkl deserializes ({type(e).__name__}: {e})")

    if meta is not None:
        keys = ("lm_scaler", "target_scaler", "landmark_cols", "target_cols")
        if check(all(k in meta for k in keys), f"contains {', '.join(keys)}"):
            n_lm, n_t = len(meta["landmark_cols"]), len(meta["target_cols"])
            print(f"        features ({n_lm}): {meta['landmark_cols']}")
            print(f"        targets  ({n_t}): {meta['target_cols']}")
            check(getattr(meta["lm_scaler"], "n_features_in_", None) == n_lm,
                  "landmark scaler size matches feature list")
            check(getattr(meta["target_scaler"], "n_features_in_", None) == n_t,
                  "target scaler size matches target list")
            check({"chest_cm", "waist_cm"} <= set(meta["target_cols"]),
                  "targets include chest_cm and waist_cm (needed for sizing)")

    print("\nCheckpoint")
    import torch

    state = None
    try:
        state = torch.load(MODEL, map_location="cpu", weights_only=True)
        check(True, "checkpoint loads")
    except Exception as e:
        first = str(e).strip().splitlines()[0]
        check(False, f"checkpoint loads ({type(e).__name__}: {first})")

    if state is None or meta is None:
        print("        shape and trained-weight checks skipped")
        return

    from src.model import VisionFitModel

    model = VisionFitModel(len(meta["landmark_cols"]), len(meta["target_cols"]))
    try:
        model.load_state_dict(state)
        check(True, "parameter names and shapes match VisionFitModel")
    except Exception as e:
        check(False, f"parameter names and shapes match ({e})")
        return

    # A heuristic: BatchNorm counts training batches, and fresh layers have
    # running_mean == 0. It cannot prove the model is accurate.
    batches = max(int(v) for k, v in state.items() if k.endswith("num_batches_tracked"))
    moved = bool(state["head.1.running_mean"].abs().sum() > 0)
    check(batches > 0 and moved, f"weights look trained ({batches} batches tracked)")


if __name__ == "__main__":
    main()
    print(f"\n{'Model files are NOT usable.' if failures else 'All checks passed.'}")
    sys.exit(1 if failures else 0)
