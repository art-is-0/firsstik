"""
Tabular feature-table preparation, FBetaLoss evaluation, and batch prediction
helpers for tabular models (Random Forest, Logistic Regression)
"""
# ==============================================================================
#   Imports
# ==============================================================================

import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

import Cost
from config import BETA
from data.features import extractChannelFeatures

# ==============================================================================

def extractArrays(dataloader, maxSpectra=None):
    """
    Extract raw NumPy (counts, softLabels) arrays from SpectrumDataset Dataoader.
    
    Returns
    -------
    counts : ndarray, shape (N, 8192), float32
    softLabels : ndarray, shape (N, 8192), float32 (Gaussian bumps in [0, 1])
    """
    counts = dataloader.dataset.counts.squeeze(1).numpy()
    softLabels = dataloader.dataset.labels.squeeze(1).numpy()
    if maxSpectra is not None:
        counts = counts[:maxSpectra]
        softLabels = softLabels[:maxSpectra]
    return counts, softLabels


def buildTabularDataset(
    countsArray,
    softLabelsArray,
    randomGenerator,
    maxPositivesPerSpectrum=120,
    flanksPerSpectrum=120,
    hardNegativePerSpectrum=250,
    randomNegativesPerSpectrum=600,
    positiveThreshold=0.5,
    flankThreshold=0.05
):
    """
    Convert (N, 8192) spectra + Gaussian-bump targets into a tabular arrays:
    X (float32, N_samples x 36), ySoft (float32 in [0, 1]), yBinary (int8 in {0, 1}).
    
    LLM-assisted
    ------------
    Tool: Gemini (December 2026)
    Role: Bridges soft Gaussian-bump targets to tabular Random Forest training
        with hard-negative mining.
    """
    xParts, ySoftParts, yBinParts = [], [], []
    nSpectra = countsArray.shape[0]
    
    for i in range(nSpectra):
        features = extractChannelFeatures(countsArray[i])
        softY = softLabelsArray[i]
        
        # Peak tops (capped so wide high-energy peaks don't dominate)
        posPool = np.flatnonzero(softY >= positiveThreshold)
        if posPool.size > maxPositivesPerSpectrum:
            posIdx = randomGenerator.choice(posPool, size=maxPositivesPerSpectrum, replace=False)
        else:
            posIdx = posPool
        
        # Gaussian flanks (0.05 <= softY < 0.5) so the regressor learns to decay
        # to 0!
        flankPool = np.flatnonzero((softY >= flankThreshold) & (softY < positiveThreshold))
        nFlank = min(flanksPerSpectrum, flankPool.size)
        flankIdx = (
            randomGenerator.choice(flankPool, size=nFlank, replace=False)
            if nFlank > 0 else np.array([], dtype=int)
        )
        
        # Hard negatives (false-positive bumps on background)
        validNegMask = softY < flankThreshold
        smoothedRes = gaussian_filter1d(features[:, 0].astype(float), sigma=2.5, mode="nearest")
        candPeaks, _ = find_peaks(smoothedRes, distance=4)
        hardNegCandidates = candPeaks[validNegMask[candPeaks]]
        if hardNegCandidates.size > hardNegativePerSpectrum:
            topOrder = np.argsort(smoothedRes[hardNegCandidates])[::-1][:hardNegativePerSpectrum]
            hardNegIdx = hardNegCandidates[topOrder]
        else:
            hardNegIdx = hardNegCandidates
        
        # Plenty of random background negatives -> drives background predictions
        # cleanly to 0
        remainingMask = validNegMask.copy()
        remainingMask[hardNegIdx] = False
        remainingPool = np.flatnonzero(remainingMask)
        nRand = min(randomNegativesPerSpectrum, remainingPool.size)
        randNegIdx = (
            randomGenerator.choice(remainingPool, size=nRand, replace=False)
            if nRand > 0 else np.array([], dtype=int)
        )
        
        selectedIdx = np.concatenate([posIdx, flankIdx, hardNegIdx, randNegIdx])
        xParts.append(features[selectedIdx])
        ySoftParts.append(softY[selectedIdx].astype(np.float32))
        yBinParts.append((softY[selectedIdx] >= positiveThreshold).astype(np.int8))
        
    return np.vstack(xParts), np.concatenate(ySoftParts), np.concatenate(yBinParts)


def computeFBetaLoss(predProbs, softTargets, beta=BETA):
    """Exact Cost.FBetaLoss(beta=0.5) on (N, 8192) prediced probabilities."""
    fBetaLossFn = Cost.FBetaLoss(beta=beta)
    probsTensor = torch.from_numpy(np.asarray(predProbs, dtype=np.float32)).unsqueeze(1)
    targetTensor = torch.from_numpy(np.asarray(softTargets, dtype=np.float32)).unsqueeze(1)
    logitsTensor = torch.logit(probsTensor.clamp(1e-6, 1.0 - 1e-6))
    with torch.no_grad():
        return float(fBetaLossFn(logitsTensor, targetTensor).item())


def predictTabularSplit(model, countsArray, cachePath=None, isClassifier=False):
    """
    Predict (N, 8192) peak scores for any scikit-learn regressor or classifier. 
    """
    if cachePath is not None and Path(cachePath).exists():
        print(f"Loading cached predictions from: {cachePath}")
        return np.load(cachePath)
    
    nSpectra, nChannels = countsArray.shape
    preds = np.empty((nSpectra, nChannels), dtype=np.float32)
    t0 = time.perf_counter()
    for i in range(nSpectra):
        feats = extractChannelFeatures(countsArray[i])
        if isClassifier:
            preds[i] = model.predict_proba(feats)[:, 1]
        else:
            preds[i] = np.clip(model.predict(feats), 0.0, 1.0)
    print(f"Predicted {nSpectra} spectra in {time.perf_counter() - t0:.1f}s")
    
    if cachePath is not None:
        Path(cachePath).parent.mkdir(parents=True, exist_ok=True)
        np.save(cachePath, preds)
        print(f"Cached predictions -> {cachePath}")
    return preds