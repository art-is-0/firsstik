"""
Physics-guided per-channel feature extraction, target masks, and training
table sampling.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

import config
from background_estimation import snipBackground
from config import ALLOWED_PEAK_TYPES, MIN_SIGNIFICANCE

FEATURE_SCALES_CHANNELS = (2.0, 4.0, 8.0, 16.0, 32.0)


def getFeatureNames(scalesChannels=FEATURE_SCALES_CHANNELS):
    """Return ordered human-readable names matching extractChannelFeatures()."""
    names = [
        "logResidual",
        "localZScore",
        "logBackground",
        "maxNegD2LogRes",
        "maxNegD2ZScore",
        "maxShoulderMinDrop"
    ]
    for sigma in scalesChannels:
        tag = f"s{sigma:g}"
        names.extend([
            f"smoothLogRes_{tag}",
            f"absD1LogRes_{tag}",
            f"negD2LogRes_{tag}",
            f"negD2ZScore_{tag}",
            f"shoulderAsym_{tag}",
            f"shoulderMinDrop_{tag}"
        ])
    return names


def extractChannelFeatures(
    counts,
    scalesChannels=FEATURE_SCALES_CHANNELS,
    snipHalfWindow=35,
    preSmoothSigma=2.0
):
    """
    Compute shift- and scale-tolerant tabular features for every channel of a
    1D spectrum.
    
    Features combine:
      1. SNIP background subtraction 
         (via oscarSimulator.background_estimation.snipBackground)
      2. Multi-scale Gaussian smoothing, |1st derivative| (zero at peak tops),
         and scale-normalized negative 2nd derivative / LoG (peaks at peak tops)
         across scales spanning the LaBr3 FWHM range (~5 to ~110 channels).
      3. Left-right shoulder asymmetry and minimum-shoulder drop to distinguish
         symmetric Gaussian peaks from asymmetric Compton edges and broad humps.
    
    Note: Channel index itself is intentionally excluded so the classifier stays
    invariant to random detector gain and offset (randomize rather than imitate).
    
    Parameters
    ----------
    counts : ndarray, shape (numberOfChannels,)
        Counts per channel in one spectrum.
    scalesChannels : tuple of float
        Gaussian filter scales in channels.
    snipHalfWindow : int
        Maximum half-window passed to snipBackground().
    preSmoothSigma : float
        Mild Gaussian smoothing before SNIP to avoid downpard Poisson bias.
    
    Returns
    -------
    features : ndarray, shape (numberOfChannels, nFeatures), dtype float32
    
    LLM-assisted
    ------------
    Tool: Gemini (November 2026)
    Role: Designed and vectorized the multi-scale SNIP + LoG + shoulder-symmetry
          feature bank
    Modifications: Verify snipHalfWindow and scalesChannels against real OSCAR
          binning.
    """
    countsFloat = np.asarray(counts, dtype=np.float64)
    numberOfChannels = countsFloat.size
    
    # Smooth mildly before SNIP so downward Poisson fluctuations do not pull
    # background too low
    smoothedForSnip = gaussian_filter1d(countsFloat, sigma=preSmoothSigma, mode="nearest")
    background = snipBackground(smoothedForSnip, maxHalfWindow=snipHalfWindow, useLogLogSqrt=True)
    background = np.maximum(background, 0.0)
    
    logCounts = np.log1p(np.maximum(countsFloat, 0.0))
    logBackground = np.log1p(background)
    logResidual = logCounts - logBackground
    localZScore = (countsFloat - background) / np.sqrt(np.maximum(background, 1.0))
    
    perScaleFeatures = []
    negD2LogResList = []
    negD2ZScoreList = []
    shoulderMinDropList = []
    
    for sigma in scalesChannels:
        smoothLogRes = gaussian_filter1d(logResidual, sigma=sigma, mode="nearest")
        # Scale-normalized derivatives (Lindeberg scale-space normalization)
        d1LogRes = sigma * gaussian_filter1d(logResidual, sigma=sigma, order=1, mode="nearest")
        negD2LogRes = -(sigma ** 2) * gaussian_filter1d(logResidual, sigma=sigma, order=2, mode="nearest")
        negD2ZScore = -(sigma ** 2) * gaussian_filter1d(localZScore, sigma=sigma, order=2, mode="nearest")
        
        # Flanking shoulders at ±2*sigma: positive shoulderMinDrop means center
        # stands above BOTH sides
        shift = max(2, int(round(2.0 * sigma)))
        padded = np.pad(smoothLogRes, pad_width=shift, mode="edge")
        leftShoulder = padded[:numberOfChannels]
        rightShoulder = padded[2 * shift:]
        
        shoulderAsym = np.abs(leftShoulder - rightShoulder)
        shoulderMinDrop = smoothLogRes - np.maximum(leftShoulder, rightShoulder)
        
        negD2LogResList.append(negD2LogRes)
        negD2ZScoreList.append(negD2ZScore)
        shoulderMinDropList.append(shoulderMinDrop)
        
        perScaleFeatures.extend([
            smoothLogRes,
            np.abs(d1LogRes),
            negD2LogRes,
            negD2ZScore,
            shoulderAsym,
            shoulderMinDrop
        ])
    
    maxNegD2LogRes = np.max(np.vstack(negD2LogResList), axis=0)
    maxNegD2ZScore = np.max(np.vstack(negD2ZScoreList), axis=0)
    maxShoulderMinDrop = np.max(np.vstack(shoulderMinDropList), axis=0)
    
    allColumns = [
        logResidual,
        localZScore,
        logBackground,
        maxNegD2LogRes,
        maxNegD2ZScore,
        maxShoulderMinDrop,
        *perScaleFeatures
    ]
    return np.column_stack(allColumns).astype(np.float32)


def buildChannelTargets(
    numberOfChannels,
    allLabelChannels,
    allLabelFwhmChannels,
    allLabelSignificances,
    allLabelPeakTypes=None,
    minSignificance=MIN_SIGNIFICANCE,
    allowedPeakTypes=ALLOWED_PEAK_TYPES,
    ignoreBelowSignificance=1.0,
    positiveHalfFwhmFraction=0.25,
    minPositiveHalfWidth=1.5,
    ignoreFlankFwhmFraction=1.0
):
    """
    Build per-channel binary targets and an ignore mask for ambiguous peak flanks.
    
    If `allowedPeakTypes` is given (e.g. (0, 1, 2)), peaks of other types are
    placed in `ignoreMask` so they are theither labelled positive nor treated
    as hard negatives.
        
    Returns
    -------
    targets : ndarray of int8, shape(numberOfChannels,)
        1 for peak-core channels, 0 otherwise.
    ignoreMask : ndarray of bool, shape (numberOfChannels,)
        True on ambiguous flank or borderline-significance channels.
        
    LLM-assisted
    ------------
    Tool: Gemini (November 2026)
    Role: Built per-channel segmentation targets with flank and borderline-peak
        ignore zones.
    """
    channelCenters = np.arange(numberOfChannels, dtype=float) + 0.5
    targets = np.zeros(numberOfChannels, dtype=np.int8)
    ignoreMask = np.zeros(numberOfChannels, dtype=bool)
    
    allowedSet = set(allowedPeakTypes) if allowedPeakTypes is not None else None
    if allLabelPeakTypes is None:
        allLabelPeakTypes = np.zeros(len(allLabelChannels), dtype=int)
    
    for peakCh, fwhm, signif, pType in zip(
        allLabelChannels, allLabelFwhmChannels, allLabelSignificances, allLabelPeakTypes
    ):
        if not np.isfinite(peakCh) or not np.isfinite(fwhm):
            continue
        distance = np.abs(channelCenters - peakCh)
        isAllowedType = (allowedSet is None) or (int(pType) in allowedSet)
        
        if isAllowedType and signif >= minSignificance:
            posRadius = max(minPositiveHalfWidth, positiveHalfFwhmFraction * fwhm)
            flankRadius = max(posRadius + 1.0, ignoreFlankFwhmFraction * fwhm)
            targets[distance <= posRadius] = 1
            ignoreMask[(distance > posRadius) & (distance <= flankRadius)] = True
        elif signif >= ignoreBelowSignificance:
            ignoreRadius = max(minPositiveHalfWidth, 0.75 * fwhm)
            ignoreMask[distance <= ignoreRadius] = True
    
    # Positive core always wins if two peaks overlap
    ignoreMask[targets == 1] = False
    return targets, ignoreMask


def buildTrainingTable(
    dataset,
    randomGenerator,
    minSignificance=MIN_SIGNIFICANCE,
    allowedPeakTypes=ALLOWED_PEAK_TYPES,
    hardNegativesPerSpectrum=120,
    randomNegativesPerSpectrum=180,
    featureKwargs=None
):
    """
    Build a compact, hard-negative-mined tabular training set (X, y, spectrumIds).
    
    LLM-assisted
    ------------
    Tool: Gemini (November 2026)
    Role: Wrote balanced channel subsampling with hard-negative mining and
        spectrum-level group IDs.
    """
    featureKwargs = featureKwargs or {}
    countsAll = dataset["counts"]
    numberOfSpectra, numberOfChannels = countsAll.shape
    
    xParts, yParts, groupParts = [], [], []
    
    for i in range(numberOfSpectra):
        counts = countsAll[i]
        features = extractChannelFeatures(counts, **featureKwargs)
        
        nLabels = int(dataset["numberOfLabels"][i])
        targets, ignoreMask = buildChannelTargets(
            numberOfChannels,
            dataset["labelChannel"][i, :nLabels],
            dataset["labelFwhmChannels"][i, :nLabels],
            dataset["labelSignificance"][i, :nLabels],
            allLabelPeakTypes=dataset["labelPeakType"][i, :nLabels],
            minSignificance=minSignificance,
            allowedPeakTypes=allowedPeakTypes
        )
        
        posIdx = np.flatnonzero(targets == 1)
        validNegMask = (targets == 0) & (~ignoreMask)
        
        smoothedRes = gaussian_filter1d(features[:, 0].astype(float), sigma=2.5, mode="nearest")
        candPeaks, _ = find_peaks(smoothedRes, distance=4)
        hardNegCandidates = candPeaks[validNegMask[candPeaks]]
        if hardNegCandidates > hardNegativesPerSpectrum:
            topOrder = np.argsort(smoothedRes[hardNegCandidates])[::-1][:hardNegativesPerSpectrum]
            hardNegIdx = hardNegCandidates[topOrder]
        else:
            hardNegIdx = hardNegCandidates
            
        remainingMask = validNegMask.copy()
        remainingMask[hardNegIdx] = False
        remainingPool = np.flatnonzero(remainingMask)
        nRand = min(randomNegativesPerSpectrum, remainingPool.size)
        randNegIdx = (
            randomGenerator.choice(remainingPool, size=nRand, replace=False)
            if nRand > 0 else np.array([], dtype=int)
        )
        
        selectedIdx = np.concatenate([posIdx, hardNegIdx, randNegIdx])
        xParts.append(features[selectedIdx])
        yParts.append(targets[selectedIdx])
        groupParts.append(np.full(selectedIdx.size, i, dtype=np.int32))
        
    X = np.vstack(xParts)
    y = np.concatenate(yParts)
    spectrumIds = np.concatenate(groupParts)
    return X, y, spectrumIds


def precomputeFeatureList(dataset, featureKwargs=None):
    """
    Precompute per-spectrum feature matrices once so tuning sweeps stay fast.
    """
    featureKwargs = featureKwargs or {}
    return [extractChannelFeatures(c, **featureKwargs) for c in dataset["counts"]]