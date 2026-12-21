"""Project paths. Importing this module puts the project root on sys.path.

Saved model pipelines point to code inside `src/` (src.preprocessing, src.features_e04), so the
project root MUST be importable before any model is loaded (see MODELS_README.md).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"
MODELS = ROOT / "models"
TEMP_MODELS = MODELS / "temp"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
ASSETS = ROOT / "assets"
