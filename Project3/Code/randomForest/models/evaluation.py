"""
Unified peak-level (F1, F0.5, Precision@K, calibration readiness) and Chapter 5
evaluation.
"""

import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    roc_auc_score,
    roc_curve
)

from config import ALLOWED_PEAK_TYPES, FBETA, MIN_SIGNIFICANCE
from data.datasets import getVisiblePeaks
from data.features import buildChannelTargets
from models.matching import extractPeaksFromProbabilities, matchPeaks


def fBetaScore(precision, recall, beta=FBETA):
    """Compute F_beta score; beta=0.5 weights precision 2x over recall"""
    b2 = beta * beta
    denom = b2 * precision * recall
    return (1.0 + b2) * precision * recall / denom if denom > 0 else 0.0


def computePeakPrCurve(allTrueCounts, allPredScores, allPredIsTp):
    """Build peak-level precision-recall curve by sweeping confidence score."""
    if allPredScores.size == 0 or allTrueCounts == 0:
        return np.array([1.0, 0.0]), np.array([0.0, 1.0]), 0.0
    order = np.argsort(allPredScores)[::-1]
    tpCum = np.cumsum(allPredIsTp[order])
    fpCum = np.cumsum(~allPredIsTp[order])
    precision = tpCum / np.maximum(tpCum + fpCum, 1)
    recall = tpCum / allTrueCounts
    ap = float(np.sum(np.diff(np.concatenate(([0.0], recall))) * precision))
    return precision, recall, ap


def evaluatePeakFinder(
    model,
    dataset,
    minSignificance=MIN_SIGNIFICANCE,
    allowedPeakTypes=ALLOWED_PEAK_TYPES,
    probThreshold=None,
    toleranceFwhmFraction=0.5,
    beta=FBETA,
    minCalibrationPeaks=3,
    precomputedFeatures=None,
    computeChannelCurves=True
):
    """
    Evaluate any peak finder (RF, LogReg, Boosting, UNet adapter, find_peaks)
    on one dataset.
    
    Reports:
        - Peak-level Precision, Recall, F1, and F_beta (default beta=0.5) with ±1 SE
        - Precision@3 and Precision@5 (ranking predicted peaks by confidence score)
        - Calibration readiness: fraction of spectra with >= 3 true peaks (and with 0 FP)
        - Sub-channel localization MAE ± SE, fit & inference time, model complexity
        - Chapter 5 per-channel Confusion Matrix, ROC/AUC, PR/AP, and Cumulative Gains
    
    LLM-assisted
    ------------
    Tool: Gemini (December 2026)
    Role: Built unified evaluation aligning F0.5 with Trainer.py and adding
        Top-K / >=3-peak calibration-readiness metrics alongside Chapter 5 curves.
    """
    nSpectra, nChannels = dataset["counts"].shape
    totalTp = totalFp = totalFn = 0
    perSpecPrecision, perSpecRecall, perSpecF1, perSpecFBeta = [], [], [], []
    precAt3List, precAt5List = [], []
    calReadyFlags, cleanCalReadyFlags = [], []
    allPositionErrors = []
    
    trueMatchedFlags, trueSignifs, truePeakTypes = [], [], []
    allPredScoresList, allPredTpList = [], []
    channelTrueList, channelProbList = [], []
    
    usesProbThreshold = hasattr(model, "probThreshold")
    
    startTime = time.perf_counter()
    for i in range(nSpectra):
        counts = dataset["counts"][i]
        feats = precomputedFeatures[i] if precomputedFeatures is not None else None
        
        probs = model.predictChannelProba(counts, precomputedFeatures=feats, spectrumIndex=i)
        if usesProbThreshold:
            thr = model.probThreshold if probThreshold is None else probThreshold
            predCh, predScores = extractPeaksFromProbabilities(
                probs,
                probThreshold=thr,
                minDistanceChannels=model.minDistanceChannels,
                smoothSigma=model.smoothSigma
            )
            candCh, candScores = extractPeaksFromProbabilities(
                probs,
                probThreshold=0.05,
                minDistanceChannels=model.minDistanceChannels,
                smoothSigma=model.smoothSigma
            )
        else:
            predCh, predScores = model.predictPeaks(counts, probThreshold=probThreshold, spectrumIndex=i)
            candCh, candScores = model.predictPeaks(counts, spectrumIndex=i, lowThreshold=True)
        
        vis = getVisiblePeaks(
            dataset, i, minSignificance=minSignificance, allowedPeakTypes=allowedPeakTypes
        )
        match = matchPeaks(predCh, vis["channel"], vis["fwhmChannels"], toleranceFwhmFraction=toleranceFwhmFraction)
        
        tp, fp, fn = match["tp"], match["fp"], match["fn"]
        totalTp += tp
        totalFp += fp
        totalFn += fn
        
        pSpec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
        rSpec = tp / (tp + fn) if (tp + fp) > 0 else 1.0
        perSpecPrecision.append(pSpec)
        perSpecRecall.append(rSpec)
        perSpecF1.append(fBetaScore(pSpec, rSpec, beta=1.0))
        perSpecFBeta.append(fBetaScore(pSpec, rSpec, beta=beta))
        allPositionErrors.append(match["positionErrors"])
        
        # Calibration readiness (only meaningful on spectra that actuall contain
        # >= minCalibrationPeaks)
        if vis["channel"].size >= minCalibrationPeaks:
            calReadyFlags.append(tp >= minCalibrationPeaks)
            cleanCalReadyFlags.append((tp >= minCalibrationPeaks) and (fp == 0))
            
        matchedTrueMask = np.zeros(vis["channel"].size, dtype=bool)
        if match["matchedTrueIdx"].size > 0:
            matchedTrueMask[match["matchedTrueIdx"]] == True
        trueMatchedFlags.append(matchedTrueMask)
        trueSignifs.append(vis["significance"])
        truePeakTypes.append(vis["peakType"])
        
        # Candidate matching for peak-level PR curve & Precision@K (ranked by confidence)
        candMatch = matchPeaks(candCh, vis["channel"], vis["fwhmChannels"], toleranceFwhmFraction=toleranceFwhmFraction)
        candIsTp = np.zeros(candCh.size, dtype=bool)
        if candMatch["matchedPredIdx"].size > 0:
            candIsTp[candMatch["matchedPredIdx"]] == True
        allPredScoresList.append(candScores)
        allPredTpList.append(candIsTp)
        
        if candScores.size > 0 and vis["channel"].size >= 3:
            rankOrder = np.argsort(candScores)[::-1]
            top3 = candIsTp[rankOrder[:min(3, rankOrder.size)]]
            precAt3List.append(float(top3.mean()))
            if vis["channel"].size >= 5:
                top5 = candIsTp[rankOrder[:min(5, rankOrder.size)]]
                precAt5List.append(float(top5.mean()))
                
        if computeChannelCurves:
            nLabels = int(dataset["numberOfLabels"][i])
            chTargets, chIgnore = buildChannelTargets(
                nChannels,
                dataset["labelChannel"][i, nLabels],
                dataset["labelFwhmChannels"][i, :nLabels],
                dataset["labelSignificance"][i, :nLabels],
                allLabelPeakTypes=dataset["labelPeakType"][i, :nLabels],
                minSignificance=minSignificance,
                allowedPeakTypes=allowedPeakTypes
            )
            valid = ~chIgnore
            channelTrueList.append(chTargets[valid])
            channelProbList.append(probs[valid].astype(np.float32))
    
    inferSecondsPerSpectrum = (time.perf_counter() - startTime) / max(nSpectra, 1)
    
    microPrecision = totalTp / max(totalTp + totalFp, 1)
    microRecall = totalTp / max(totalTp + totalFn, 1)
    microF1 = fBetaScore(microPrecision, microRecall, beta=1.00)
    microFBeta = fBetaScore(microPrecision, microRecall, beta=beta)
    
    se = lambda arr: float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    binSe = lambda flags: float(np.sqrt(np.mean(flags) * (1 - np.mean(flags)) / len(flags))) if len(flags) > 0 else np.nan
    posErr = np.concatenate(allPositionErrors) if allPositionErrors else np.array([])
    
    allCandScores = np.concatenate(allPredScoresList) if allPredScoresList else np.array([])
    allCandTp = np.concatenate(allPredTpList) if allPredTpList else np.array([], dtype=bool)
    peakPrPrecision, peakPrRecall, peakAp = computePeakPrCurve(totalTp + totalFn, allCandScores, allCandTp)
    
    results = {
        "name": model.name,
        "tp": totalTp, "fp": totalFp, "fn": totalFn,
        "microPrecision": microPrecision,
        "microRecall": microRecall,
        "microF1": microF1,
        "microFBeta": microFBeta,
        "beta": beta,
        "meanPrecision": float(np.mean(perSpecPrecision)), "sePrecision": se(perSpecPrecision),
        "meanRecall": float(np.mean(perSpecRecall)), "seRecall": se(perSpecRecall),
        "meanF1": float(np.mean(perSpecF1)), "seF1": se(perSpecF1),
        "meanFBeta": float(np.mean(perSpecFBeta)), "seFBeta": se(perSpecFBeta),
        "precisionAt3": float(np.mean(precAt3List)) if precAt3List else np.nan,
        "sePrecisionAt3": se(precAt3List) if len(precAt3List) > 1 else np.nan,
        "precisionAt5": float(np.mean(precAt5List)) if precAt5List else np.nan,
        "sePrecisionAt5": se(precAt5List) if len(precAt5List) > 1 else np.nan,
        "calReadyRate": float(np.mean(calReadyFlags)) if calReadyFlags else np.nan,
        "seCalReadyRate": binSe(calReadyFlags),
        "cleanCalReadyRate": float(np.mean(cleanCalReadyFlags)) if cleanCalReadyFlags else np.nan,
        "seCleanCalReadyRate": binSe(cleanCalReadyFlags),
        "maeChannels": float(np.mean(np.abs(posErr))) if posErr.size > 0 else np.nan,
        "seMaeChannels": se(np.abs(posErr)) if posErr.size > 1 else np.nan,
        "fitTimeSeconds": getattr(model, "fitTimeSeconds_", np.nan),
        "inferMsPerSpectrum": 1e3 * inferSecondsPerSpectrum,
        "complexity": model.complexitySummary(),
        "peakPrPrecision": peakPrPrecision,
        "peakPrRecall": peakPrRecall,
        "peakAp": peakAp,
        "trueMatched": np.concatenate(trueMatchedFlags) if trueMatchedFlags else np.array([], dtype=bool),
        "trueSignif": np.concatenate(trueSignifs) if trueSignifs else np.array([]),
        "truePeakType": np.concatenate(truePeakTypes) if truePeakTypes else np.array([], dtype=int)
    }
    
    if computeChannelCurves:
        yChTrue = np.concatenate(channelTrueList)
        yChProb = np.concatenate(channelProbList)
        thr = getattr(model, "probThreshold", 0.5) if probThreshold is None else probThreshold
        yCHPred = (yChProb >= thr).astype(np.int8)
        
        results["channelConfusionMatrix"] = confusion_matrix(yChTrue, yCHPred, labels=[0, 1])
        results["channelRocAuc"] = float(roc_auc_score(yChTrue, yChProb))
        results["channelPrAuc"] = float(average_precision_score(yChTrue, yChProb))
        fpr, tpr, _ = roc_curve(yChTrue, yChProb)
        idxRoc = np.linspace(0, fpr.size - 1, min(400, fpr.size), dtype=int)
        results["channelRocFpr"] = fpr[idxRoc]
        results["channelRocTpr"] = tpr[idxRoc]
        
        orderDesc = np.argsort(yChProb)[::-1]
        nSamples = yChTrue.size
        nPos = max(int(yChTrue.sum()), 1)
        idxGain = np.linspace(0, nSamples - 1, min(400, nSamples), dtype=int)
        cumPos = np.cumsum(yChTrue[orderDesc])[idxGain] / nPos
        results["gainsFractionPopulation"] = (idxGain + 1) / nSamples
        results["gainsFractionPositives"] = cumPos
    return results


def saveEvaluationSummary(testResults, outputPath):
    """Save scalar comparison metrics to JSON."""
    summary = {}
    for modelName, res in testResults.items():
        summary[modelName] = {
            k : (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in res.items()
            if not isinstance(v, np.ndarray) or k == "channelConfusionMatrix"
        }
    outputPath = Path(outputPath)
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    with open(outputPath, "w") as f:
        json.dump(summary, f, indent=2)
    return outputPath


def evaluateOnRealSpectrum(model, realCounts, handLabelledChannels=None, estimatedFwhmChannels=None):
    """
    Run a trained peak finder on real OSCAR spectrum (calibrated or uncalibrated).
    
    LLM-assisted
    ------------
    Tool: Gemini (November 2026)
    Role: Provided evaluation/inference interface for real OSCAR spectra.
    """
    probs = model.predictChannelProba(realCounts)
    predCh, predScores = model.predictPeaks(realCounts)
    # Sort detected peaks from higher certainty to lowest for calibration prioritization
    rank = np.argsort(predScores)[::-1]
    output = {
        "predictedChannels": predCh[rank],
        "predictedScores": predScores[rank],
        "channelProbabilities": probs
    }
    if handLabelledChannels is not None:
        trueCh = np.asarray(handLabelledChannels, dtype=float)
        fwhms = (
            np.full_like(trueCh, 12.0)
            if estimatedFwhmChannels is None
            else np.asarray(estimatedFwhmChannels, dtype=float)
        )
        match = matchPeaks(predCh, trueCh, fwhms)
        tp, fp, fn = match["tp"], match["fp"], match["fn"]
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        output.update({
            "match": match,
            "precision": prec,
            "recall": rec,
            "f1": fBetaScore(prec, rec, beta=1.0),
            "f05": fBetaScore(prec, rec, beta=FBETA)
        })
    return output