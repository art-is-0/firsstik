"""
Paths, reproducibility seed, and shared evaluation settings for Random
Forest peak finding.
"""

import sys
from pathlib import Path

SEED = 2026

# Shared target/metric settings
# NOTE! align with others' code before the final test run
MIN_SIGNIFICANCE = 3.0
# None = all 5 peak types (0:FE, 1:SE, 2:DE, 3:La138, 4:511); set to (0, 1, 2)
# to match spectrum_loader.py
ALLOWED_PEAK_TYPES = None
FBETA = 0.5     # Matches Cost.py / Trainer.py FBetaLoss(beta=0.5): weights
                # precision 2x over recall

# Paths anchored to this file
RF_DIR = Path(__file__).resolve().parent    # Project3/Code/randomForest
CODE_DIR = RF_DIR.parent                    # Project3/Code
PROJECT_DIR = CODE_DIR.parent               # Project3
SIMULATOR_DIR = CODE_DIR / "oscarSimulator" # Project3/Code/oscarSimulator
DATASETS_DIR = SIMULATOR_DIR / "data" / "datasets" / f"seed{SEED}"

# Outputs
RESULTS_DIR = PROJECT_DIR / "Results" / "randomForest"
FIGURES_DIR = PROJECT_DIR / "Figures" / "randomForest"
METRICS_DIR = PROJECT_DIR / "Results" / "Metrics"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

if str(SIMULATOR_DIR) not in sys.path:
    sys.path.insert(0, str(SIMULATOR_DIR))