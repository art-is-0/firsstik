"""
L2-regularized Logistic Regression baseline on the shared 36 physics features.

Sweeps inverse regularization strength C on validation.npz, tunes probThreshold
for F0.5, saves `Results/logististicRegression/lr_validation_probs.npy` (and
`lr_test_probs.npy` when run with `--split test`), and plots feature weights.

Usage
-----
    python logisticRegression.py --split validation
    python logisticRegression.py --split test --threshold 0.55

LLM-assisted
------------
Tool: Gemini (December 2026)
Role: Built L2-regularized Logistic Regression baseline sharing the exact same
    36 features, target labels, and evaluation pipeline as Random Forest and
    U-Net.
"""
# ==============================================================================
#   Imports & Paths
# ==============================================================================

import argparse
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

GEN_DIR = Path(__file__).resolve().parent
CODE_DIR = GEN_DIR.parent
if str(GEN_DIR) not in sys.path:
    sys.path.insert(0, str(GEN_DIR))
if str(CODE_DIR) not in sys.path:
    sys.path.append(str(CODE_DIR))

import plotParams
from config import FIGURES_DIR, LABELS, RESULTS_DIR, METRICS_DIR, SEED, SIGNIFICANCE, WEIGHTS_DIR
from data.datasets import loadSimulatedSplit
from data.features import getFeatureNames
from evaluateModel import evaluateSavedProbs, sweepValidationThreshold
from models.evaluation import evaluatePeakFinder
from models.peakFinder import ExternalProbaPeakFinder
from spectrum_loader import load_dataset
from tabularUtils import buildTabularDataset, extractArrays, predictTabularSplit

LR_RESULTS_DIR = RESULTS_DIR / "logisticRegression"
LR_FIGURES_DIR = FIGURES_DIR / "logisticRegression"
LR_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LR_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================

def trainAndTuneLogisticRegression(cGrid=(1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
                                   maxTrainSpectra=None):
    """
    Sweep L2 regularization C on validation Peak AP, save best model & val probs.
    """
    print(f"Loading dataset (labels={LABELS}, significance > {SIGNIFICANCE})...")
    trainLoader, valLoader, _ = load_dataset(LABELS, SIGNIFICANCE)
    trainCounts, trainSoft = extractArrays(trainLoader, maxSpectra=maxTrainSpectra)
    valCounts, _ = extractArrays(valLoader, maxSpectra=None)
    valData = loadSimulatedSplit("validation")
    
    rng = np.random.default_rng(SEED)
    xTrain, _, yTrainBin = buildTabularDataset(trainCounts, trainSoft, rng)
    print(f"Buildt tabular training set: X={xTrain.shape}, posRate={100 * yTrainBin.mean():.1f}%")
    
    bestAp, bestC, bestModel, bestValProbs, bestFitTime = -1.0, None, None, None, np.nan
    sweepRows = []
    
    print(f"\n{'C':>8s} | {'Fit (s)':>8s} | {'Peak AP':>8s} | {'F0.5 (0.5)':>10s} | {'MAE':>6s}")
    print("-" * 52)
    for cVal in cGrid:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=float(cVal), max_iter=500, random_state=SEED)),
        ])
        t0 = time.perf_counter()
        pipe.fit(xTrain, yTrainBin)
        fitTime = time.perf_counter() - t0

        valProbs = predictTabularSplit(pipe, valCounts, isClassifier=True)
        adp = ExternalProbaPeakFinder(valProbs, name=f"LR (C={cVal})", probThreshold=0.50)
        res = evaluatePeakFinder(
            adp, valData,
            minSignificance=float(SIGNIFICANCE), allowedPeakTypes=LABELS, computeChannelCurves=False,
        )
        print(f"{cVal:8.3g} | {fitTime:8.2f} | {res['peakAp']:8.4f} | {res['meanFBeta']:10.4f} | {res['maeChannels']:6.2f}")
        sweepRows.append({"C": float(cVal), "peak_AP": res["peakAp"], "peak_F0.5": res["meanFBeta"], "mae": res["maeChannels"]})

        if res["peakAp"] > bestAp:
            bestAp, bestC, bestModel, bestValProbs, bestFitTime = res["peakAp"], cVal, pipe, valProbs, fitTime

    print(f"\nBest Logistic Regression: C = {bestC} (val Peak AP = {bestAp:.4f}, fit = {bestFitTime:.1f}s)")
    
    # Save best model & validation probabilities
    modelPath = WEIGHTS_DIR / "LogisticRegression_best.joblib"
    joblib.dump({"model": bestModel, "C": bestC, "fitTimeSeconds": bestFitTime},
                modelPath, compress=3)
    np.save(LR_RESULTS_DIR / "lr_validation_probs.npy", bestValProbs)
    print(f"Saved model -> {modelPath}")
    
    # Sweep threshold & run full validation evaluation
    bestThr, _ = sweepValidationThreshold(
        bestValProbs, valData, 
        thresholds=np.linspace(0.05, 0.85, 20),
        modelName="Logistic Regression"
    )
    evaluateSavedProbs(
        bestValProbs,
        modelName="Logistic Regression",
        split="validation",
        probThreshold=bestThr,
        complexity=f"37 linear weights (L2, C={bestC})",
        fitTimeSeconds=bestFitTime,
        savePrefix="lr"
    )
    
    # Plot top standardized feature weights (linear interpretability)
    coefs = bestModel.named_steps["clf"].coef_[0]
    featNames = getFeatureNames()
    topIdx = np.argsort(np.abs(coefs))[::-1][:12][::-1]
    colors = ["steelblue" if c > 0 else "indianred" for c in coefs[topIdx]]
    
    fig, ax = plt.subplots(figsize=(plotParams.COL_WIDTH, 0.85 * plotParams.COL_WIDTH))
    ax.barh([featNames[i] for i in topIdx], coefs[topIdx], color=colors)
    ax.axvline(0.0, color="0.3", lw=0.7)
    ax.set_xlabel("Standardized coefficient")
    ax.set_title(f"Logistic Regression weights (C={bestC})")
    fig.savefig(LR_FIGURES_DIR / "LR-feature_weights.pdf", bbox_inches="tight")
    plt.show()
    return bestModel, bestThr


def main():
    parser = argparse.ArgumentParser(
        description="Train/evaluate L2 Logistic Regression baseline."
    )
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--threshold", type=float, default=None, help="Frozen validation threshold for test.")
    args = parser.parse_args()
    
    if args.split == "validation":
        trainAndTuneLogisticRegression()
    else:
        if args.threshold is None:
            raise ValueError("Pass --threshold <val_best_thr> when running --split test!")
        bundle = joblib.load(WEIGHTS_DIR / "LogisticRegression_best.joblib")
        testData = loadSimulatedSplit("test")
        testProbs = predictTabularSplit(
            bundle["model"], testData["counts"],
            cachePath=LR_RESULTS_DIR / "lr_test_probs.npy",
            isClassifier=True
        )
        evaluateSavedProbs(
            testProbs,
            modelName="Logistic Regression",
            split="test",
            probThreshold=args.threshold,
            complexity=f"37 linear weight (L2, C={bundle['C']})",
            fitTimeSeconds=bundle["fitTimeSeconds"],
            savePrefix="lr"
        )


if __name__ == "__main__":
    main()