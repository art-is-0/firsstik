"""
Evaluation functions for any peak-finding model (Random Forest, Logistic 
Regression, 1D U-Net, scipy.find_peaks) on validation.npz, test.npz, or real 
measured OSCAR spectra.

LLM-assisted
------------
Tool: Gemini (December 2026)
Role: Extended Random Forest threshold tuning, simulated split evaluation, and
    measured OSCAR spectrum evaluation to be generalized for all models used.
"""
# ==============================================================================
#   Imports
# ==============================================================================

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import plotParams
from config import FIGURES_DIR, LABELS, METRICS_DIR, SIGNIFICANCE
from data.datasets import loadSimulatedSplit
from models.evaluation import evaluatePeakFinder, saveEvaluationSummary
from models.peakFinder import(
    ExternalProbaPeakFinder,
    ScipyFindPeaksBaseline,
    extractPeaksFromProbabilities
)
from plotting import plotSpectrumComparison

# ==============================================================================

def sweepValidationThreshold(valProbs, valData, thresholds=None, modelName="Model"):
    """Sweep probThreshold on validation.npz and return (bestThr, curveDict)."""
    if thresholds is None:
        thresholds = np.linspace(0.30, 0.85, 12)
    
    pList, rList, f05List, f1List, calList = [], [], [], [], []
    print(f"\n[{modelName}] Validation threshold sweep:")
    print(f"{'Thr':>5s} | {'Precision':>11s} | {'Recall':>11s} | {'F0.5':>11s} | {'F1':>11s} | {'Cal≥3':>7s}")
    print("-" * 70)
    for thr in thresholds:
        adp = ExternalProbaPeakFinder(valProbs, name=modelName, probThreshold=float(thr))
        r = evaluatePeakFinder(
            adp, valData,
            minSignificance=float(SIGNIFICANCE), allowedPeakTypes=LABELS, computeChannelCurves=False,
        )
        pList.append(r["meanPrecision"]); rList.append(r["meanRecall"])
        f05List.append(r["meanFBeta"]); f1List.append(r["meanF1"])
        calList.append(r["calReadyRate"])
        print(
            f"{thr:5.2f} | {r['meanPrecision']:.3f}±{r['sePrecision']:.3f} | "
            f"{r['meanRecall']:.3f}±{r['seRecall']:.3f} | "
            f"{r['meanFBeta']:.3f}±{r['seFBeta']:.3f} | "
            f"{r['meanF1']:.3f}±{r['seF1']:.3f} | {100 * r['calReadyRate']:6.1f}%"
        )
    
    bestThr = float(thresholds[int(np.argmax(f05List))])
    print(f"Selected validation threshold (max F0.5): probThreshold = {bestThr:.2f}")
    return bestThr, {
        "thresholds": np.asarray(thresholds),
        "precision": np.asarray(pList),
        "recall": np.asarray(rList),
        "f05": np.asarray(f05List),
        "f1": np.asarray(f1List),
        "calReady": np.asarray(calList)
    }


def evaluateSavedProbs(
    probs,
    modelName,
    split="validation",
    probThreshold=None,
    complexity="",
    fitTimeSeconds=np.nan,
    savePrefix=None
):
    """
    Evaluate any model's (N, 8192) probabilities vs. scipy.find_peaks on a split.
    """
    data = loadSimulatedSplit(split, maxSpectra=probs.shape[0])
    
    if probThreshold is None:
        if split != "validation":
            raise ValueError("Pass a frozen validation probThreshold when evaluating on test!")
        probThreshold, _ = sweepValidationThreshold(probs, data, modelName=modelName)
        
    modelAdapter = ExternalProbaPeakFinder(
        probs, name=modelName, probThreshold=float(probThreshold), 
        fitTimeSeconds=fitTimeSeconds, complexity=complexity
    )
    spBase = ScipyFindPeaksBaseline(prominenceSigma=3.5, heightSigma=3.0)
    
    results = {}
    print(f"\n=== {split.upper()} EVALUATION: {modelName} (thr={probThreshold:.2f}) ===")
    print(f"{'Model':<18s} | {'Peak P':>11s} | {'Peak R':>11s} | {'F0.5':>11s} | {'F1':>11s} | "
          f"{'P@3':>6s} | {'Cal≥3':>7s} | {'AP':>6s} | {'MAE':>5s}")
    print("-" * 110)

    for m in [spBase, modelAdapter]:
        res = evaluatePeakFinder(
            m, data,
            minSignificance=float(SIGNIFICANCE), allowedPeakTypes=LABELS, computeChannelCurves=True,
        )
        results[m.name] = res
        print(
            f"{res['name']:<18s} | "
            f"{res['meanPrecision']:.3f}±{res['sePrecision']:.3f} | "
            f"{res['meanRecall']:.3f}±{res['seRecall']:.3f} | "
            f"{res['meanFBeta']:.3f}±{res['seFBeta']:.3f} | "
            f"{res['meanF1']:.3f}±{res['seF1']:.3f} | "
            f"{res['precisionAt3']:6.3f} | {100 * res['calReadyRate']:6.1f}% | "
            f"{res['peakAp']:6.3f} | {res['maeChannels']:5.2f}"
        )
    
    tag = savePrefix or modelName.lower().replace(" ", "-")
    outJson = METRICS_DIR / f"{split}_{tag}_summary.json"
    saveEvaluationSummary(results, outJson)
    print(f"Saved summary -> {outJson}")
    
    plotSpectrumComparison(
        data["counts"][0],
        [(modelName, probs[0], float(probThreshold))],
        data,
        spectrumIndex=0,
        savePath=FIGURES_DIR / f"{tag}_{split}_example0.pdf",
        printTable=True
    )
    return results, float(probThreshold)


def plotRealMeasuredComparison(
    counts,
    modelPredictions,
    spectrumName="Measured OSCAR",
    referenceChannels=None,
    savePath=None
):
    """
    Compare 1 or more models on a real measured 8192-channel OSCAR spectrum
    
    Parameters
    ----------
    modelPredictions : list of (label, probs, probThreshold) tuples
    referenceChannels : optional 1D array of known calibration peak channels
    """
    nModels = len(modelPredictions)
    fig, axes = plt.subplots(
        1 + nModels, 1,
        figsize=(plotParams.FULL_WIDTH, 2.3 + 2.0 * nModels),
        sharex=True,
        gridspec_kw={"height_ratios": [1.05] + [1.0] * nModels},
    )

    axTop = axes[0]
    axTop.plot(counts, "k", lw=0.7)
    axTop.set_yscale("log")
    axTop.set_ylabel("Counts")
    if referenceChannels is not None:
        for ch in referenceChannels:
            axTop.axvline(ch, color="mediumseagreen", alpha=0.30, lw=1.0)
    axTop.text(
        0.98, 0.92, spectrumName, transform=axTop.transAxes,
        ha="right", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.75", alpha=0.85),
    )

    for ax, (label, probs, thr) in zip(axes[1:], modelPredictions):
        predCh, predScores = extractPeaksFromProbabilities(probs, probThreshold=float(thr))
        ax.plot(probs, color="steelblue", lw=1.0, label="P(peak)")
        ax.axhline(thr, color="0.5", ls=":", lw=0.8, label=f"Thr={thr:.2f}")
        ax.vlines(predCh, 0.0, 1.0, colors="steelblue", ls="--", alpha=0.55, lw=1.0,
                  label=f"Detected ({predCh.size})")
        if referenceChannels is not None:
            ax.vlines(referenceChannels, 0.0, 1.0, colors="mediumseagreen", alpha=0.55, lw=1.1,
                      label=f"Known ({len(referenceChannels)})")
        ax.set_title(f"{label} (thr={thr:.2f}) — {predCh.size} peaks detected", loc="left", fontsize=8)
        ax.set_ylim(-0.04, 1.14)
        ax.set_ylabel("P(peak)")
        ax.legend(loc="upper right", ncol=4, frameon=False, fontsize=7)

    axes[-1].set_xlabel("Channel")
    if savePath is not None:
        fig.savefig(savePath, bbox_inches="tight")
        print(f"Saved real-spectrum comparison -> {savePath}")
    plt.show()