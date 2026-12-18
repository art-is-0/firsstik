"""
Single- and multi-model spectrum plotting utilities for all models.
"""
# ==============================================================================
#   Imports
# ==============================================================================

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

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
    if isSingle:
        height = 3.2 if singleCol else 4.4
    else:
        height = (1.15 + 1.05 * nModels) if singleCol else (2.3 + 2.1 * nModels)
    fig, axes = plt.subplots(
        1 + nModels, 1,
        figsize=(width, height),
        sharex=True,
        gridspec_kw={"height_ratios": [1.15] + [1.0] * nModels}
    )

    # Top panel: shared spectrum + target true peaks
    axTop = axes[0]
    axTop.plot(counts, "k", lw=0.45 if singleCol else 0.7)
    axTop.set_yscale("log")
    axTop.set_ylabel("Counts")
    axTop.grid(False)

    if not isSingle:
        for ch in vis["channel"]:
            axTop.axvline(ch, color="mediumseagreen", alpha=0.25, lw=0.7 if singleCol else 0.9)
        if singleCol:
            axTop.text(
                0.98, 0.90, f"Spectrum #{spectrumIndex}",
                transform=axTop.transAxes, ha="right", va="top",
                fontsize=7.0,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="0.75", alpha=0.85)
            )
        else:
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
            ax.scatter(fnCh, np.full(fnCh.size, 1.02), marker="v", s=14 if singleCol else 22,
                       color="darkorange", edgecolor="none", zorder=5)
        if fpCh.size > 0:
            ax.vlines(fpCh, 0.0, 1.0, colors="crimson", ls="--", alpha=0.85, lw=0.9 if singleCol else 1.2,
                      label=f"FP ({fpCh.size})", zorder=4)
            ax.scatter(fpCh, np.full(fpCh.size, 1.02), marker="x", s=16 if singleCol else 25,
                       lw=1.0 if singleCol else 1.2, color="crimson", zorder=6)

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
            if singleCol:
                ax.set_title(label, loc="left", fontsize=7.0, fontweight="bold", pad=2.5)
                ax.set_title(
                    f"TP={match['tp']} FP={match['fp']} FN={match['fn']} | MAE={mae:.1f}",
                    loc="right", fontsize=6.5, color="0.3", pad=2.5
                )
            else:
                ax.set_title(
                    f"{label} (thr={thr:.2f})  |  TP={match['tp']}, FP={match['fp']}, FN={match['fn']}  |  MAE = {mae:.2f} ch",
                    loc="left", fontsize=8
                )

        ax.set_ylim(-0.04, 1.36 if showDeltas else 1.14)
        if singleCol and not isSingle:
            ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_ylabel("P(peak)")
        ax.grid(False)
    axes[-1].set_xlabel("Channel")

    if not isSingle:
        legendHandles = [
            Line2D([0], [0], color="steelblue", lw=1.1, label="P(peak)"),
            Line2D([0], [0], color="0.5", ls=":", lw=0.9, label="Thr"),
            Line2D([0], [0], color="mediumseagreen", lw=1.1, label="TP"),
            Line2D([0], [0], color="darkorange", ls="--", marker="v", ms=3.5, lw=1.0, label="FN"),
            Line2D([0], [0], color="crimson", ls="--", marker="x", ms=4.5, lw=1.0, label="FP"),
        ]
        axes[-1].legend(
            handles=legendHandles, loc="upper center",
            bbox_to_anchor=(0.5, -0.4 if singleCol else -0.22),
            ncol=5, frameon=False,
            fontsize=6.8 if singleCol else 8,
            columnspacing=0.8 if singleCol else 1.5,
            handlelength=1.2 if singleCol else 1.8,
            handletextpad=0.35 if singleCol else 0.6,
        )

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


def plotProjectedPeaksOnSpectrum(
    counts,
    predProbs,
    probThreshold=0.5,
    modelLabel="Model",
    rawDataset=None,
    spectrumIndex=0,
    referenceChannels=None,
    referenceKeV=None,
    keVPerChannel=None,
    predChOverride=None,
    spectrumName=None,
    singleCol=False,
    showDeltas=True,
    xlim=None,
    savePath=None,
):
    """
    Single-panel log-scale spectrum with predicted peaks projected directly
    onto the counts curve (green circles = TP, red crosses = FP, orange
    triangles = FN).

    LLM-assisted
    ------------
    Tool: Gemini (December 2026)
    Role: Single-panel spectrum projection plotter for both simulated and real
        measured OSCAR spectra.
    """
    counts = np.asarray(counts, dtype=float)
    if predChOverride is not None:
        predCh = np.asarray(predChOverride, dtype=float)
    else:
        predCh, _ = extractPeaksFromProbabilities(predProbs, probThreshold=float(probThreshold))

    if rawDataset is not None:
        vis = getVisiblePeaks(
            rawDataset, spectrumIndex,
            minSignificance=float(SIGNIFICANCE), allowedPeakTypes=LABELS,
        )
        trueCh, trueFwhm = vis["channel"], vis["fwhmChannels"]
        badge = spectrumName or f"Spectrum #{spectrumIndex} ({modelLabel})"
    else:
        trueCh = np.asarray(referenceChannels, dtype=float) if referenceChannels is not None else np.array([])
        if trueCh.size > 0 and referenceKeV is not None and keVPerChannel is not None:
            from detector import LaBr3Detector
            trueFwhm = LaBr3Detector().fwhm(np.asarray(referenceKeV, dtype=float)) / float(keVPerChannel)
        else:
            trueFwhm = np.full(trueCh.size, 15.0)
        badge = spectrumName or modelLabel

    def _yOnCurve(channels):
        idx = np.clip(np.rint(channels).astype(int), 0, counts.size - 1)
        return np.maximum(counts[idx], 1.0)

    width = plotParams.COL_WIDTH if singleCol else plotParams.FULL_WIDTH
    height = 2.4 if singleCol else 2.8
    fig, ax = plt.subplots(figsize=(width, height))

    ax.plot(counts, "k", lw=0.7, zorder=1)
    ax.set_yscale("log")
    ax.set_ylabel("Counts")
    ax.set_xlabel("Channel")

    if trueCh.size > 0:
        match = matchPeaks(predCh, trueCh, trueFwhm)
        matchedPred = set(match["matchedPredIdx"].tolist())
        matchedTrue = set(match["matchedTrueIdx"].tolist())
        tpPredCh = predCh[sorted(matchedPred)]
        fpCh = predCh[[j for j in range(predCh.size) if j not in matchedPred]]
        fnCh = trueCh[[j for j in range(trueCh.size) if j not in matchedTrue]]

        if tpPredCh.size > 0:
            yTp = _yOnCurve(tpPredCh)
            ax.vlines(tpPredCh, 0.5, yTp, colors="mediumseagreen", alpha=0.25, lw=0.8, zorder=2)
            ax.scatter(tpPredCh, yTp, marker="o", s=18, color="mediumseagreen",
                       edgecolor="darkgreen", lw=0.5, label=f"TP ({tpPredCh.size})", zorder=4)
        if fnCh.size > 0:
            yFn = _yOnCurve(fnCh)
            ax.vlines(fnCh, 0.5, yFn, colors="darkorange", ls=":", alpha=0.4, lw=0.9, zorder=2)
            ax.scatter(fnCh, yFn * 1.45, marker="v", s=22, color="darkorange",
                       label=f"FN ({fnCh.size})", zorder=5)
        if fpCh.size > 0:
            yFp = _yOnCurve(fpCh)
            ax.vlines(fpCh, 0.5, yFp, colors="crimson", ls="--", alpha=0.35, lw=0.9, zorder=2)
            ax.scatter(fpCh, yFp * 1.45, marker="x", s=26, lw=1.3, color="crimson",
                       label=f"FP ({fpCh.size})", zorder=6)

        if showDeltas:
            for tIdx, pIdx, err in zip(match["matchedTrueIdx"], match["matchedPredIdx"], match["positionErrors"]):
                pCh = float(predCh[pIdx])
                yVal = float(_yOnCurve([pCh])[0])
                ax.text(pCh, yVal * 1.8, f"{err:+.1f}", ha="center", va="bottom",
                        fontsize=6, color="darkgreen")
    else:
        yPred = _yOnCurve(predCh)
        ax.scatter(predCh, yPred, marker="o", s=18, color="steelblue",
                   label=f"Detected ({predCh.size})", zorder=4)

    ax.set_ylim(0.5, counts.max() * (6.0 if showDeltas else 2.5))
    if xlim is not None:
        ax.set_xlim(*xlim)

    ax.text(
        0.98, 0.92, badge, transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.75", alpha=0.85),
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=7.5)

    if savePath is not None:
        fig.savefig(savePath, bbox_inches="tight")
        print(f"Saved projected spectrum -> {savePath}")
    plt.show()


def plotUltimateComparisonGrid(
    spectrumEntries,
    modelOrder=("scipy.find_peaks", "Logistic Regression", "Random Forest", "1D U-Net"),
    savePath=None,
):
    """
    Full-page multi-spectrum, multi-model comparison grid. Each row displays
    one spectrum across all models in `modelOrder` as paired top (log-counts
    with projected TP/FN/FP markers) and bottom (per-channel peak probability)
    subplots.

    LLM-assisted
    ------------
    Tool: Gemini (December 2026)
    Role: Multi-spectrum, multi-model grid-comparison plotter for appendix
        figures.
    """
    nRows = len(spectrumEntries)
    nCols = len(modelOrder)

    with plt.rc_context({"figure.constrained_layout.use": False}):
        fig = plt.figure(figsize=(12.0, 2.75 * nRows + 0.85), dpi=300)
        outer = GridSpec(
            nRows, nCols, figure=fig,
            hspace=0.34, wspace=0.045,
            left=0.058, right=0.992, top=0.935, bottom=0.085,
        )
        kFmt = FuncFormatter(lambda x, _: f"{int(x/1000)}k" if x >= 1000 else f"{int(x)}")

        for r, entry in enumerate(spectrumEntries):
            counts = np.asarray(entry["counts"], dtype=float)
            trueCh = np.asarray(entry["trueCh"], dtype=float)
            trueFwhm = np.asarray(entry["trueFwhm"], dtype=float)
            xlim = entry.get("xlim", (0, counts.size))
            yMax = max(counts.max() * 3.5, 10.0)

            def _yOnCurve(chArr):
                idx = np.clip(np.rint(chArr).astype(int), 0, counts.size - 1)
                return np.maximum(counts[idx], 1.0)

            for c, modelName in enumerate(modelOrder):
                inner = GridSpecFromSubplotSpec(
                    2, 1, subplot_spec=outer[r, c],
                    height_ratios=[1.0, 1.0], hspace=0.0,
                )
                axTop = fig.add_subplot(inner[0])
                axBot = fig.add_subplot(inner[1], sharex=axTop)

                predItem = entry["preds"][modelName]
                probs, thr = predItem[0], float(predItem[1])
                if len(predItem) == 3 and predItem[2] is not None:
                    predCh = np.asarray(predItem[2], dtype=float)
                else:
                    predCh, _ = extractPeaksFromProbabilities(probs, probThreshold=thr)

                match = matchPeaks(predCh, trueCh, trueFwhm)
                matchedPred = set(match["matchedPredIdx"].tolist())
                matchedTrue = set(match["matchedTrueIdx"].tolist())
                tpPredCh = predCh[sorted(matchedPred)]
                tpTrueCh = trueCh[sorted(matchedTrue)]
                fpCh = predCh[[j for j in range(predCh.size) if j not in matchedPred]]
                fnCh = trueCh[[j for j in range(trueCh.size) if j not in matchedTrue]]
                mae = float(np.mean(np.abs(match["positionErrors"]))) if match["positionErrors"].size else np.nan

                # --- Top panel: fine spectrum curve + drop-lines + projected peak markers ---
                axTop.plot(counts, "k", lw=0.45, zorder=2)
                axTop.set_yscale("log")
                axTop.set_ylim(0.5, yMax)
                if tpPredCh.size > 0:
                    yTp = _yOnCurve(tpPredCh)
                    axTop.vlines(tpPredCh, 0.5, yTp, colors="mediumseagreen", alpha=0.35, lw=0.6, zorder=1)
                    axTop.scatter(tpPredCh, yTp, marker="o", s=11,
                                  color="mediumseagreen", edgecolor="darkgreen", lw=0.35, zorder=4)
                if fnCh.size > 0:
                    yFn = _yOnCurve(fnCh)
                    axTop.vlines(fnCh, 0.5, yFn * 1.5, colors="darkorange", ls=":", alpha=0.5, lw=0.65, zorder=1)
                    axTop.scatter(fnCh, yFn * 1.6, marker="v", s=12,
                                  color="darkorange", edgecolor="none", zorder=5)
                if fpCh.size > 0:
                    yFp = _yOnCurve(fpCh)
                    axTop.vlines(fpCh, 0.5, yFp * 1.5, colors="crimson", ls="--", alpha=0.4, lw=0.6, zorder=1)
                    axTop.scatter(fpCh, yFp * 1.6, marker="x", s=14, lw=0.95,
                                  color="crimson", zorder=6)

                axTop.text(
                    0.97, 0.90, f"TP={match['tp']}  FP={fpCh.size}  FN={fnCh.size}\nMAE={mae:.1f} ch",
                    transform=axTop.transAxes, ha="right", va="top", fontsize=7.0,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.8", alpha=0.88),
                )
                axTop.tick_params(bottom=False, labelbottom=False, labelsize=7.5)
                if r == 0:
                    axTop.set_title(modelName, fontsize=10.5, fontweight="bold", pad=7)

                # --- Bottom panel: fine P(peak) curve + subtle TP/FN/FP lines ---
                axBot.plot(probs, color="steelblue", lw=0.65, zorder=2)
                axBot.axhline(thr, color="0.45", ls=":", lw=0.65)
                if tpTrueCh.size > 0:
                    axBot.vlines(tpTrueCh, 0.0, 1.0, colors="mediumseagreen", alpha=0.55, lw=0.65, zorder=1)
                if fnCh.size > 0:
                    axBot.vlines(fnCh, 0.0, 1.0, colors="darkorange", ls="--", alpha=0.72, lw=0.7, zorder=3)
                if fpCh.size > 0:
                    axBot.vlines(fpCh, 0.0, 1.0, colors="crimson", ls="--", alpha=0.55, lw=0.65, zorder=4)

                axBot.set_ylim(-0.04, 1.06)
                axBot.set_xlim(*xlim)
                axBot.xaxis.set_major_formatter(kFmt)
                axBot.tick_params(labelsize=7.5)

                axTop.grid(False)
                axBot.grid(False)

                if c == 0:
                    axTop.set_ylabel("Counts", fontsize=8, labelpad=2)
                    axBot.set_ylabel("P(peak)", fontsize=8, labelpad=2)
                    axTop.text(
                        -0.21, 0.0, entry["rowLabel"], transform=axTop.transAxes,
                        rotation=90, va="center", ha="center", fontsize=9.5, fontweight="bold",
                    )
                else:
                    axTop.tick_params(labelleft=False)
                    axBot.tick_params(labelleft=False)

                if r == nRows - 1:
                    axBot.set_xlabel("Channel", fontsize=8)

        legendHandles = [
            Line2D([0], [0], color="steelblue", lw=1.2, label="P(peak)"),
            Line2D([0], [0], color="0.45", ls=":", lw=0.9, label="Threshold"),
            Line2D([0], [0], color="mediumseagreen", marker="o", ms=4.5, lw=1.0, label="TP"),
            Line2D([0], [0], color="darkorange", ls="--", marker="v", ms=4.5, lw=1.0, label="FN"),
            Line2D([0], [0], color="crimson", ls="--", marker="x", ms=5, lw=1.0, label="FP"),
        ]
        fig.legend(handles=legendHandles, loc="lower center", bbox_to_anchor=(0.525, 0.01),
                   ncol=5, frameon=False, fontsize=9.5)

        if savePath is not None:
            fig.savefig(savePath, dpi=300, bbox_inches="tight")
            print(f"Saved ultimate grid -> {savePath}")
        plt.show()