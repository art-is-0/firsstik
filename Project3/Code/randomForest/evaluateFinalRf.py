"""
Final evaluation for the winning Random Forest model on:
    1) validation.npz (threshold sweep + summary)
    2) held-out test.npz (single frozen-threshold evaluation)
    3) real measured OSCAR spectra (channel detection + optional ground-truth
       match)

Usage
-----
    python evaluateFinalRf.py --split validation
    python evaluateFinalRf.py --split test --threshold 0.65
    python evaluateFinalRf.py --real-file path/to/measured_spectrum.npy --threshold 0.65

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
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np

RF_DIR = Path(__file__).resolve().parent
CODE_DIR = RF_DIR.parent
SIMULATOR_DIR = CODE_DIR / "oscarSimulator"
if str(RF_DIR) not in sys.path:
    sys.path.insert(0, str(RF_DIR))
for p in (str(CODE_DIR), str(RF_DIR)):
    if p not in sys.path:
        sys.path.append(p)

import plotParams
from config import FIGURES_DIR, METRICS_DIR, PROJECT_DIR, RESULTS_DIR
from data.datasets import loadSimulatedSplit
from data.features import extractChannelFeatures
from models.evaluation import evaluatePeakFinder, saveEvaluationSummary
from models.peakFinder import (
    ExternalProbaPeakFinder,
    ScipyFindPeaksBaseline,
    extractPeaksFromProbabilities
)
from randomForestSearch import LABELS, SIGNIFICANCE, plotSpectrumComparison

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


def predictSplitProbs(rfModel, countsArray, cachePath=None):
    """
    Predict (N, 8192) peak probabilities for a split, with optional .npy cache.
    """
    if cachePath is not None and Path(cachePath).exists():
        print(f"Loading cached predictions from: {cachePath}")
        return np.load(cachePath)

    nSpectra, nChannels = countsArray.shape
    preds = np.empty((nSpectra, nChannels), dtype=np.float32)
    t0 = time.perf_counter()
    for i in range(nSpectra):
        feats = extractChannelFeatures(countsArray[i])
        preds[i] = np.clip(rfModel.predict(feats), 0.0, 1.0)
    print(f"Predicted {nSpectra} spectra in {time.perf_counter() - t0:.1f}s")
    
    if cachePath is not None:
        np.save(cachePath, preds)
        print(f"Cached predictions -> {cachePath}")
    return preds


def evaluateSimulatedSplit(rfModel, modelLabel, split="validation", probThreshold=0.65):
    """Evaluate RF vs. scipy.find_peaks on 'validation' or held-out 'test'."""
    data = loadSimulatedSplit(split)
    probsCache = RESULTS_DIR / f"rf_{split}_probs.npy"
    probs = predictSplitProbs(rfModel, data["counts"], cachePath=probsCache)
    
    if split == "validation" and probThreshold is None:
        thresholds = np.linspace(0.30, 0.85, 12)
        f05Vals = []
        for thr in thresholds:
            adp = ExternalProbaPeakFinder(probs, name="RF-val", probThreshold=float(thr))
            r = evaluatePeakFinder(
                adp, data, minSignificance=float(SIGNIFICANCE),
                allowedPeakTypes=LABELS, computeChannelCurves=False
            )
            f05Vals.append(r["meanFBeta"])
        probThreshold = float(thresholds[int(np.argmax(f05Vals))])
        print(f"Selected validation threshold (max F0.5): {probThreshold:.2f}")
    
    rfAdapter = ExternalProbaPeakFinder(
        probs, name="Random Forest", probThreshold=float(probThreshold),
        complexity=f"{rfModel.n_estimators} trees"
    )
    findPeaksBase = ScipyFindPeaksBaseline(prominenceSigma=3.5, heightSigma=3.0)
    
    results = {}
    print(f"\n=== {split.upper()} SET EVALUATION (probThreshold = {probThreshold:.2f}) ===")
    print(f"{'Model':<18s} | {'Peak P':>11s} | {'Peak R':>11s} | {'F0.5':>11s} | "
          f"{'F1':>11s} | {'P@3':>6s} | {'Cal≥3':.7s} | {'AP':>6s} | {'MAE':>5s}")
    print("-" * 110)
    
    for model in [findPeaksBase, rfAdapter]:
        res = evaluatePeakFinder(
            model, data, minSignificance=float(SIGNIFICANCE),
            allowedPeakTypes=LABELS, computeChannelCurves=True
        )
        results[model.name] = res
        print(
            f"{res['name']:<18s} | "
            f"{res['meanPrecision']:.3f}±{res['sePrecision']:.3f} | "
            f"{res['meanRecall']:.3f}±{res['seRecall']:.3f} | "
            f"{res['meanFBeta']:.3f}±{res['seFBeta']:.3f} | "
            f"{res['meanF1']:.3f}±{res['seF1']:.3f} | "
            f"{res['precisionAt3']:6.3f} | {100 * res['calReadyRate']:6.1f}% | "
            f"{res['peakAp']:6.3f} | {res['maeChannels']:5.2f}"
        )
    
    outJson = METRICS_DIR / f"{split}_rf_summary.json"
    saveEvaluationSummary(results, outJson)
    print(f"Saved summary -> {outJson}")
    
    plotSpectrumComparison(
        data["counts"][0],
        [(modelLabel, probs[0], float(probThreshold))],
        data,
        spectrumIndex=0,
        savePath=FIGURES_DIR / f"RF-{split}_example0.pdf",
        printTable=True
    )
    return results, probs


def evaluateOnRealSpectra(
    rfModel,
    countsArray,
    spectrumNames=None,
    probThreshold=0.65,
    referenceChannelsList=None,
    savePrefix="RF-real"
):
    """
    Run trained RF on real measured OSCAR 8192-channel spectra.
    
    Parameters
    ----------
    countsArray : 1D (8192,) or 2D (N, 8192) array of measured counts
    referenceChannelsList : optional list of 1D arrays of known calibration
        peak channels
    """
    counts2d = np.atleast_2d(np.asarray(countsArray, dtype=np.float32))
    nSpectra = counts2d.shape[0]
    if spectrumNames is None:
        spectrumNames = [f"Measured #{i}" for i in range(nSpectra)]
    
    outputs = []
    for i in range(nSpectra):
        counts = counts2d[i]
        feats = extractChannelFeatures(counts)
        probs = np.clip(rfModel.predict(feats, 0.0, 1.0))
        predCh, predScores = extractPeaksFromProbabilities(probs, probThreshold=float(probThreshold))
        
        order = np.argsort(predScores)[::-1]
        print(f"\n=== {spectrumNames[i]}: detected {predCh.size} peaks (thr={probThreshold:.2f}) ===")
        for rank, j in enumerate(order, start=1):
            print(f"  #{rank:2d} | channel = {predCh[j]:8.2f} | score = {predScores[j]:.3f}")
        
        # Plot measured spectrum + predicted peak curve
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(plotParams.FULL_WIDTH, 4.4), sharex=True,
            gridspec_kw={"height_ratios": [1.05, 1.0]},
        )
        ax1.plot(counts, "k", lw=0.7)
        ax1.set_yscale("log")
        ax1.set_ylabel("Counts")
        for ch in predCh:
            ax1.axvline(ch, color="steelblue", ls="--", alpha=0.35, lw=0.9)
        ax1.text(
            0.98, 0.92, spectrumNames[i],
            transform=ax1.transAxes, ha="right", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.75", alpha=0.85),
        )

        ax2.plot(probs, color="steelblue", lw=1.1, label="RF prediction")
        ax2.axhline(probThreshold, color="0.5", ls=":", lw=0.8, label=f"Thr={probThreshold:.2f}")
        ax2.vlines(predCh, 0.0, 1.0, colors="steelblue", ls="--", alpha=0.6, lw=1.0,
                   label=f"Detected ({predCh.size})")

        if referenceChannelsList is not None and referenceChannelsList[i] is not None:
            refCh = np.asarray(referenceChannelsList[i], dtype=float)
            ax1.vlines(refCh, *ax1.get_ylim(), colors="mediumseagreen", alpha=0.25, lw=0.9)
            ax2.vlines(refCh, 0.0, 1.0, colors="mediumseagreen", alpha=0.65, lw=1.2,
                       label=f"Known peaks ({refCh.size})")

        ax2.set_ylim(-0.04, 1.14)
        ax2.set_xlabel("Channel")
        ax2.set_ylabel("P(peak)")
        ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False, fontsize=8)

        savePath = FIGURES_DIR / f"{savePrefix}_{i}.pdf"
        fig.savefig(savePath, bbox_inches="tight")
        print(f"Saved real-spectrum plot -> {savePath}")
        plt.show()
        outputs.append({"name": spectrumNames[i], "probs": probs, "predChannels": predCh, "predScores": predScores})
    return outputs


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
        counts = raw["counts"] if isinstance(raw, np.lib.npyio.NpzFile) else raw
        evaluateOnRealSpectra(rfModel, counts, probThreshold=args.threshold, savePrefix=f"RF-real_{p.stem}")
    else:
        evaluateSimulatedSplit(rfModel, modelLabel, split=args.split, probThreshold=args.threshold)


if __name__ == "__main__":
    main()