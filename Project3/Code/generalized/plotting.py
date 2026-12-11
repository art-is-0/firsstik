"""
Single- and multi-model spectrum plotting utilities for all models.
"""
# ==============================================================================
#   Imports
# ==============================================================================

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import plotParams
from config import LABELS, SIGNIFICANCE
from data.datasets import getVisiblePeaks
from models.matching import matchPeaks
from models.peakFinder import extractPeaksFromProbabilities

# ==============================================================================

def plotSpectrumComparison(
    counts,
    modelPredictions,
    rawDataset,
    spectrumIndex=0,
    savePath=None,
    singleCol=False,
    showDeltas=True,
    printTable=False
):
    """
    Single- or multi-model spectrum comparison plotter.
    
    - `len(modelPredictions) == 1`: top spectrum shows color-coded
      TP / FN / FP guides.
    - When `len(modelPredictions) > 1`: top spectrum shows target true peaks.
    
    Parameters
    ----------
    modelPredictions : list of (label, predProbs, probThreshold) tuples
        or (label, predProbs, probThreshold, predChannelsOverride) tuples
    
    LLM-assisted
    ------------
    Tool: Gemini (December 2026)
    Role: Unified single- and multi-model spectrum comparison plot functions.
    Modifications: Adjusted to make it work for scipy.find_peaks as well.
    """
    vis = getVisiblePeaks(
        rawDataset, spectrumIndex,
        minSignificance=float(SIGNIFICANCE),
        allowedPeakTypes=LABELS
    )
    nModels = len(modelPredictions)
    isSingle = (nModels == 1)
    
    width = plotParams.COL_WIDTH if singleCol else plotParams.FULL_WIDTH
    height = (3.2 if singleCol else 4.4) if isSingle else (2.3 + 2.1 * nModels)
    fig, axes = plt.subplots(
        1 + nModels, 1,
        figsize=(width, height),
        sharex=True,
        gridspec_kw={"height_ratios": [1.05] + [1.0] * nModels} if not singleCol else None
    )
    
    # Top panel: shared spectrum + target true peaks
    axTop = axes[0]
    axTop.plot(counts, "k", lw=0.4 if singleCol else 0.7)
    axTop.set_yscale("log")
    axTop.set_ylabel("Counts")
    axTop.grid(False)
    
    if not isSingle:
        for ch in vis["channel"]:
            axTop.axvline(ch, color="mediumseagreen", alpha=0.25, lw=0.9)
        axTop.set_title(
            f"Spectrum #{spectrumIndex} - {vis['channel'].size} target peaks "
            f"(labels={LABELS}, significance > {SIGNIFICANCE})"
        )
    
    # Bottom panel(s): one per model / hyperparameter 
    for ax, item in zip(axes[1:], modelPredictions):
        label, predProbs, thr = item[:3]
        if len(item) == 4 and item[3] is not None:
            predCh = np.asarray(item[3], dtype=float)
        else:
            predCh, _ = extractPeaksFromProbabilities(predProbs, probThreshold=thr)
        
        match = matchPeaks(predCh, vis["channel"], vis["fwhmChannels"])
        matchedPred = set(match["matchedPredIdx"].tolist())
        matchedTrue = set(match["matchedTrueIdx"].tolist())
        tpCh = vis["channel"][sorted(matchedTrue)]
        fpCh = predCh[[j for j in range(predCh.size) if j not in matchedPred]]
        fnCh = vis["channel"][[j for j in range(vis["channel"].size) if j not in matchedTrue]]
        
        # Single-model mode: color-coded TP / FN / FP guides up into top spectrum
        if isSingle:
            for ch in tpCh:
                axTop.axvline(ch, color="mediumseagreen", alpha=0.3, lw=0.9)
            for ch in fnCh:
                axTop.axvline(ch, color="darkorange", ls=":", alpha=0.45, lw=1.0)
            for ch in fpCh:
                axTop.axvline(ch, color="crimson", ls="--", alpha=0.45, lw=1.0)
        
        ax.plot(predProbs, color="steelblue", lw=0.7 if singleCol else 1.1, label=label if isSingle else None, zorder=2)
        ax.axhline(thr, color="0.5", ls=":", lw=0.8, label=f"Thr={thr:.2f}" if isSingle else None)
        
        if tpCh.size > 0:
            ax.vlines(tpCh, 0.0, 1.0, colors="mediumseagreen", alpha=0.6, lw=0.6 if singleCol else 1.1,
                      label=f"TP ({tpCh.size})", zorder=1)
        if fnCh.size > 0:
            ax.vlines(fnCh, 0.0, 1.0, colors="darkorange", ls="--", alpha=0.85, lw=0.9 if singleCol else 1.2,
                      label=f"FN ({fnCh.size})", zorder=3)
            ax.scatter(fnCh, np.full(fnCh.size, 1.02), marker="v", s=22,
                       color="darkorange", edgecolor="none", zorder=5)
        if fpCh.size > 0:
            ax.vlines(fpCh, 0.0, 1.0, colors="crimson", ls="--", alpha=0.85, lw=0.9 if singleCol else 1.2,
                      label=f"FP ({fpCh.size})", zorder=4)
            ax.scatter(fpCh, np.full(fpCh.size, 1.02), marker="x", s=25, lw=1.2,
                       color="crimson", zorder=6)
        
        # ∆ labels across 4 heights
        pairs = sorted(
            zip(match["matchedTrueIdx"], match["matchedPredIdx"], match["positionErrors"]),
            key=lambda item: vis["channel"][item[0]]
        )
        if printTable:
            print(f"\n[{label}] Spectrum #{spectrumIndex} - Matched ({len(pairs)}/{vis['channel'].size}), "
                  f"FP={fpCh.size}, FN={fnCh.size}:")
            print(f"{'True ch':>9s} | {'Pred ch':>9s} | {'∆ (ch)':>8s} | {'|∆|/FWHM':>8s}")
            print("-" * 44)
            for tIdx, pIdx, err in pairs:
                tCh, pCh, fwhm = vis["channel"][tIdx], predCh[pIdx], vis["fwhmChannels"][tIdx]
                print(f"{tCh:9.2f} | {pCh:9.2f} | {err:+8.2f} | {abs(err) / fwhm:8.3f}")
        
        if showDeltas:
            yLevels = [1.04, 1.11, 1.18, 1.25]
            minDx = 440.0
            lastX = [-1e9] * len(yLevels)
            for tIdx, _, err in pairs:
                xCh = float(vis["channel"][tIdx])
                chosen = next((k for k, lx in enumerate(lastX) if xCh - lx >= minDx), int(np.argmin(lastX)))
                xText = max(xCh, lastX[chosen] + minDx)
                lastX[chosen] = xText
                ax.text(xText, yLevels[chosen], f"{err:+.1f}", ha="center", va="bottom",
                        fontsize=6.5, color="darkgreen")
        
        mae = float(np.mean(np.abs(match["positionErrors"]))) if match["positionErrors"].size > 0 else np.nan
        if isSingle:
            axTop.text(
                0.98, 0.92, f"Spectrum #{spectrumIndex}",
                transform=axTop.transAxes, ha="right", va="top",
                fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.75", alpha=0.85)
            )
            ax.legend(
                loc="lower center", bbox_to_anchor=(0.5, 1.01),
                ncol=5, fontsize=6.5 if singleCol else 8,
                columnspacing=0.7, handlelength=1.1, frameon=False
            )
        else:
            ax.set_title(
                f"{label} (thr={thr:.2f})  |  TP={match['tp']}, FP={match['fp']}, FN={match['fn']}  |  MAE = {mae:.2f} ch",
                loc="left", fontsize=8
            )
            
        ax.set_ylim(-0.04, 1.36 if showDeltas else 1.14)
        ax.set_ylabel("P(peak)")
        ax.grid(False)
    axes[-1].set_xlabel("Channel")
    
    if not isSingle:
        legendHandles = [
            Line2D([0], [0], color="steelblue", lw=1.2, label="P(peak)"),
            Line2D([0], [0], color="0.5", ls=":", lw=0.9, label="Threshold"),
            Line2D([0], [0], color="mediumseagreen", lw=1.2, label="TP"),
            Line2D([0], [0], color="darkorange", ls="--", marker="v", ms=4, lw=1.2, label="FN"),
            Line2D([0], [0], color="crimson", ls="--", marker="x", ms=5, lw=1.2, label="FP"),
        ]
        fig.legend(handles=legendHandles, loc="outside lower center",
                ncol=5, frameon=False, fontsize=8)
    
    if savePath is not None:
        fig.savefig(savePath, bbox_inches="tight")
        print(f"Saved comparison plot -> {savePath}")
    plt.show()


def plotSpectrumPrediction(
    counts, predProbs, valRawDataset, spectrumIndex=0, probThreshold=0.5,
    modelLabel="Prediction", savePath=None, **kwargs
):
    """Backwards-compatible single-model alias."""
    return plotSpectrumComparison(
        counts, [(modelLabel, predProbs, probThreshold)], valRawDataset,
        spectrumIndex=spectrumIndex, savePath=savePath,
        printTable=kwargs.pop("printTable", True), **kwargs
    )