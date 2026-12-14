"""
Probability-to-peak extraction and 1-to-1 FWHM-scaled peak matching.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

def extractPeaksFromProbabilities(
    probabilities,
    probThreshold=0.5,
    minDistanceChannels=10,
    smoothSigma=3.0,
    centroidHalfWindow=4,
    minProminence=0.15
):
    """
    Convert a 1D per-channel probability curve into sub=channel peak positions.
    
    Works identically for Random Forest, Logistic Regression, Gradient Boosting,
    and 1D CNN / U-Net probability outputs.
    
    Returns
    -------
    peakChannels : ndarray of float
        Fractional peak positions (channel i has center i + 0.5).
    peakScores : ndarray of float
        Confidence score (smoothed probability) of each detected peak.
        
    LLM-assisted
    ------------
    Tool: Gemini (November 2026)
    Role: Wrote non-maximum suppression and sub-channel probability centroiding.
    """
    probs = np.asarray(probabilities, dtype=float)
    smoothed = gaussian_filter1d(probs, sigma=smoothSigma, mode="nearest") if smoothSigma > 0 else probs
    peakIndices, _ = find_peaks(
        smoothed, 
        height=probThreshold, 
        distance=minDistanceChannels,
        prominence=minProminence
    )
    
    if peakIndices.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    
    nCh = probs.size
    peakChannels = np.empty(peakIndices.size, dtype=float)
    for k, idx in enumerate(peakIndices):
        halfHeight = 0.5 * smoothed[idx]
        lo = idx
        while lo > 0 and smoothed[lo - 1] >= halfHeight:
            lo -= 1
        hi = idx
        while hi < nCh - 1 and smoothed[hi + 1] >= halfHeight:
            hi += 1
        weights = smoothed[lo:hi + 1]
        centers = np.arange(lo, hi + 1, dtype=float) + 0.5
        peakChannels[k] = np.sum(centers * weights) / np.sum(weights)
        
    peakScores = smoothed[peakIndices]
    return peakChannels, peakScores


def matchPeaks(
    predictedChannels,
    trueChannels,
    trueFwhmChannels,
    toleranceFwhmFraction=0.5,
    minToleranceChannels=2.0
):
    """
    One-to-one peak watcher with FWHM-scaled tolerance (fixed before evaluation).
    
    Returns
    -------
    dict with keys: tp, fp, fn, matchedPredIdx, matchedTrueIdx, positionErrors
    
    LLM-assisted
    ------------
    Tool: Gemini (November 2026)
    Role: Implemented 1-to-1 FWHM-scaled peak matched and localization error tracking.
    """
    pred = np.asarray(predictedChannels, dtype=float)
    true = np.asarray(trueChannels, dtype=float)
    fwhm = np.asarray(trueFwhmChannels, dtype=float)
    
    nPred, nTrue = pred.size, true.size
    if nPred == 0 or nTrue == 0:
        return {
            "tp": 0,
            "fp": int(nPred),
            "fn": int(nTrue),
            "matchedPredIdx": np.array([], dtype=int),
            "matchedTrueIdx": np.array([], dtype=int),
            "positionErrors": np.array([], dtype=float)
        }
    
    tolerances = np.maximum(minToleranceChannels, toleranceFwhmFraction * fwhm)
    distMatrix = np.abs(pred[:, None] - true[None, :])
    validPairs = np.argwhere(distMatrix <= tolerances[None, :])
    
    if validPairs.size == 0:
        return {
            "tp": 0,
            "fp": int(nPred),
            "fn": int(nTrue),
            "matchedPredIdx": np.array([], dtype=int),
            "matchedTrueIdx": np.array([], dtype=int),
            "positionErrors": np.array([], dtype=float)
        }
        
    pairDists = distMatrix[validPairs[:, 0], validPairs[:, 1]]
    order = np.argsort(pairDists)
    
    usedPred, usedTrue = set(), set()
    matchedPred, matchedTrue, posErrors = [], [], []
    
    for idx in order:
        pIdx, tIdx = int(validPairs[idx, 0]), int(validPairs[idx, 1])
        if pIdx not in usedPred and tIdx not in usedTrue:
            usedPred.add(pIdx)
            usedTrue.add(tIdx)
            matchedPred.append(pIdx)
            matchedTrue.append(tIdx)
            posErrors.append(pred[pIdx] - true[tIdx])
            
    tp = len(matchedPred)
    return {
        "tp": tp,
        "fp": int(nPred - tp),
        "fn": int(nTrue - tp),
        "matchedPredIdx": np.array(matchedPred, dtype=int),
        "matchedTrueIdx": np.array(matchedTrue, dtype=int),
        "positionErrors": np.array(posErrors, dtype=float)
    }