"""
Shared paths, reproducibility seed, and evaluation constants for all
peak-finding models (scipy.find_peaks, Logistic Regression, Random Forest,
1D U-Net).
"""
import sys
from pathlib import Path

SEED = 2026

# Shared target & metric settings (aligned across RF, LR, and U-Net)
MIN_SIGNIFICANCE = 7.0
SIGNIFICANCE = 7
ALLOWED_PEAK_TYPES = (0, 1, 2)  # 0: fullEnergy, 1: singleEscape, 2: doubleEscape

# MIN_SIGNIFICANCE = 15.0
# SIGNIFICANCE = 15
# ALLOWED_PEAK_TYPES = (0, 1, 2, 3, 4)  # 0: fullEnergy, 1: singleEscape, 2: doubleEscape
LABELS = ALLOWED_PEAK_TYPES
FBETA = 0.5     # Precision weighted 2x over recall
BETA = FBETA

# Anchored paths
CODE_DIR = Path(__file__).resolve().parent   # Project3/Code
PROJECT_DIR = CODE_DIR.parent               # Project3
SIMULATOR_DIR = CODE_DIR / "oscarSimulator"
DATASETS_DIR = SIMULATOR_DIR / "data" / "datasets" / f"seed{SEED}"

# Shared output directories
RESULTS_DIR = PROJECT_DIR / "Results"
WEIGHTS_DIR = RESULTS_DIR / "Weights"
METRICS_DIR = RESULTS_DIR / "Metrics"
FIGURES_DIR = PROJECT_DIR / "Figures"

for d in (RESULTS_DIR, WEIGHTS_DIR, METRICS_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)

for p in (str(CODE_DIR), str(SIMULATOR_DIR)):
    if p not in sys.path:
        sys.path.append(p)