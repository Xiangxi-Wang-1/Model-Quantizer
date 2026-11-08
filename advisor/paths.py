from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARTIFACT = ROOT / "predictor" / "artifacts" / "model.pkl"
