"""
RF wrapper around evaluateModel.py for validation, held-out test.npz, and
real measured OSCAR spectra.

Usage
-----
    python evaluateFinalRf.py --split validation --threshold 0.65
    python evaluateFinalRf.py --split test --threshold 0.65
    python evaluateFinalRf.py --real-file path/to/measured.npy --threshold 0.65

LLM-assisted
------------
Tool: Gemini (December 2026)
Role: Adjusted to create modular final evaluation script supporting validation,
      one-time held-out test evaluation, and real measured OSCAR spectra.
"""
# ==============================================================================
#       Imports
# ==============================================================================

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

RF_DIR = Path(__file__).resolve().parent
GEN_DIR = RF_DIR.parent
CODE_DIR = GEN_DIR.parent
SIMULATOR_DIR = CODE_DIR / "oscarSimulator"
if str(GEN_DIR) not in sys.path:
    sys.path.insert(0, str(GEN_DIR))
if str(CODE_DIR) not in sys.path:
    sys.path.append(str(CODE_DIR))

from config import FIGURES_DIR, METRICS_DIR, PROJECT_DIR, RESULTS_DIR, WEIGHTS_DIR
from data.datasets import loadSimulatedSplit
from evaluateModel import evaluateSavedProbs, plotRealMeasuredComparison
from tabularUtils import predictTabularSplit

RF_RESULTS_DIR = RESULTS_DIR / "randomForest"
RF_FIGURES_DIR = FIGURES_DIR / "randomForest"
RF_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RF_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================

def loadFinalRfModel(modelPath=None):
    """
    Load winning RF model (prefers rf_winner_trNone.joblib, else newest Weights run).
    """
    if modelPath is not None:
        p = Path(modelPath)
    elif (RESULTS_DIR / "rf_winner_trNone.joblib").exists():
        p = RESULTS_DIR / "rf_winner_trNone.joblib"
    else:
        weightsRoot = PROJECT_DIR / "Results" / "Weights"
        p = sorted(weightsRoot.glob("RandomForest_*"))[-1] / "trained_model.joblib"
    
    print(f"Loading Random Forest model from: {p}")
    obj = joblib.load(p)
    if isinstance(obj, dict) and "model" in obj:
        return obj["model"], obj.get("label", "Random Forest")
    return obj, "Random Forest"


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate final Random Forest on validation, test, or real spectra."
    )
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--threshold", type=float, default=0.65, help="Frozen validation probThreshold.")
    parser.add_argument("--model-path", type=str, default=None, help="Optional explicit .joblib model path.")
    parser.add_argument("--real-file", type=str, default=None, help="Optional .npy/.npz measured spectrum file.")
    args = parser.parse_args()
    
    rfModel, modelLabel = loadFinalRfModel(args.model_path)
    
    if args.real_file is not None:
        p = Path(args.real_file)
        raw = np.load(p)
        counts = np.atleast_2d(raw["counts"] if isinstance(raw, np.lib.npyio.NpzFile) else raw)
        probs = predictTabularSplit(rfModel, counts, isClassifier=False)
        for i in range(counts.shape[0]):
            plotRealMeasuredComparison(
                counts[i], [(modelLabel, probs[i], args.threshold)],
                spectrumName=f"Measured ({p.stem} #{i})",
                savePath=RF_FIGURES_DIR / f"RF-real_{p.stem}_{i}.pdf"
            )
    else:
        data = loadSimulatedSplit(args.split)
        probs = predictTabularSplit(
            rfModel, data["counts"],
            cachePath=RF_RESULTS_DIR / f"rf_{args.split}_probs.npy",
            isClassifier=False
        )
        evaluateSavedProbs(
            probs,
            modelName="Random Forest",
            split=args.split,
            probThreshold=args.threshold,
            complexity=f"{rfModel.n_estimators} trees",
            savePrefix="rf"
        )

if __name__ == "__main__":
    main()