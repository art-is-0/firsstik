"""
Generalized peak-finder wrapper for scikit-learn models, scipy.find_peaks, and
external models (e.g. UNet).
"""

import time

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

import config
from background_estimation import snipBackground
from data.features import extractChannelFeatures
from models.matching import extractPeaksFromProbabilities


class PeakFinderPipeline:
    """
    Generalized wrapper so any scikit-learn/XGBoost classifier works identically
    for peak finding.
    
    Compatible with RandomForestClassifier, LogisticRegression (in a Pipeline),
    HistGradientBoostingClassifier, XGBClassifier, etc.
    
    LLM-assisted
    ------------
    Tool: Gemini (November 2026)
    Role: Created unified fit/predictChannelProba/predictPeaks interface
        inspired by our group's goal of sharing one evaluation framework
        across models.
    """
    
    def __init__(
        self,
        estimator,
        name="Model",
        probThreshold=0.5,
        minDistanceChannels=10,
        smoothSigma=3.0,
        featureKwargs=None
    ):
        self.estimator = estimator
        self.name = name
        self.probThreshold = probThreshold
        self.minDistanceChannels = minDistanceChannels
        self.smoothSigma = smoothSigma
        self.featureKwargs = featureKwargs or {}
        self.fitTimeSeconds_ = np.nan
    
    def fitTabular(self, xTrain, yTrain):
        """Fit the underlying classifier on pre-extracted tabular features."""
        startTime = time.perf_counter()
        self.estimator.fit(xTrain, yTrain)
        self.fitTimeSeconds_ = time.perf_counter() - startTime
        return self
    
    def predictChannelProba(self, counts, precomputedFeatures=None, spectrumIndex=None):
        """Return per-channel peak probability curve of shape (numberOfChannels,)."""
        features = (
            precomputedFeatures if precomputedFeatures is not None
            else extractChannelFeatures(counts, **self.featureKwargs)
        )
        return self.estimator.predict_proba(features)[:, 1]
    
    def predictPeaks(self, counts, probThreshold=None, precomputedFeatures=None, spectrumIndex=None):
        """Predict fractional peak positions and confidence scores for one spectrum."""
        threshold = self.probThreshold if probThreshold is None else probThreshold
        probs = self.predictChannelProba(counts, precomputedFeatures=precomputedFeatures)
        return extractPeaksFromProbabilities(
            probs,
            probThreshold=threshold,
            minDistanceChannels=self.minDistanceChannels,
            smoothSigma=self.smoothSigma
        )
    
    def complexitySummary(self):
        """Report model parameter/node count as required by Project 3 Path B part c."""
        est = self.estimator
        if hasattr(est, "estimators_"):
            totalNodes = sum(tree.tree_.node_count for tree in est.estimators_)
            totalLeaves = sum(tree.tree_.n_leaves for tree in est.estimators_)
            return f"{len(est.estimators_)} trees, {totalNodes:,} nodes ({totalLeaves:,} leaves)"
        if hasattr(est, "named_steps"):
            finalStep = list(est.named_steps.values())[-1]
            if hasattr(finalStep, "coef_"):
                nParams = finalStep.coef_.size + finalStep.intercept_.size
                return f"{nParams} linear weights"
        return type(est).__name__
    
    
class ExternalProbaPeakFinder:
    """
    Adapter to evaluate any external model's saved per-channel probabilities
    
    Pass `probaArray` of shape (numberOfSpectra, numberOfChannels) - e.g.
    `torch.sigmoid(logits)` from `UNet.py` - and evaluate it with the exact same
    `evaluatePeakFinder()` metrics and plots.
    
    LLM-assisted
    ------------
    Tool: Gemini (December 2026)
    Role: Created lightweight adapter so PyTorch UNet/CNN outputs plug directly
        into our shared evaluator.
    """
    
    def __init__(
        self,
        probaArray,
        name="1D U-Net",
        probThreshold=0.5,
        minDistanceChannels=10,
        smoothSigma=3.0,
        fitTimeSeconds=np.nan,
        complexity="External neural network"
    ):
        self.probaArray = np.asarray(probaArray, dtype=np.float32)
        self.name = name
        self.probThreshold = probThreshold
        self.minDistanceChannels = minDistanceChannels
        self.smoothSigma = smoothSigma
        self.fitTimeSeconds_ = fitTimeSeconds
        self._complexity = complexity
        
    def predictChannelProba(self, counts, precomputedFeatures=None, spectrumIndex=None):
        if spectrumIndex is None:
            raise ValueError("ExternalProbaPeakFinder requires spectrumIndex.")
        return self.probaArray[spectrumIndex]
    
    def predictPeaks(self, counts, probThreshold=None, precomputedFeatures=None, spectrumIndex=None):
        threshold = self.probThreshold if probThreshold is None else probThreshold
        probs = self.predictChannelProba(counts, spectrumIndex=spectrumIndex)
        return extractPeaksFromProbabilities(
            probs,
            probThreshold=threshold,
            minDistanceChannels=self.minDistanceChannels,
            smoothSigma=self.smoothSigma
        )
        
    def complexitySummary(self):
        return self._complexity
    

class ScipyFindPeaksBaseline:
    """
    Classical baseline using SNIP background subtraction + scipy.signal.find_peaks.
    
    LLM-assisted
    ------------
    Tool: Gemini (November 2026)
    Role: Implemented classical find_peaks baseline on Poisson-standardized SNIP rediduals.
    """
    
    def __init__(
        self,
        prominenceSigma=3.5,
        heightSigma=3.0,
        smoothSigma=2.5,
        minDistanceChannels=6,
        snipHalfWindow=35,
        name="scipy.find_peaks"
    ):
        self.prominenceSigma = prominenceSigma
        self.heightSigma = heightSigma
        self.smoothSigma = smoothSigma
        self.minDistanceChannels = minDistanceChannels
        self.snipHalfWindow = snipHalfWindow
        self.name = name
        self.fitTimeSeconds_ = 0.0
        
    def _localZScore(self, counts):
        countsFloat = np.asarray(counts, dtype=float)
        preSmooth = gaussian_filter1d(countsFloat, sigma=2.0, mode="nearest")
        bg = np.maximum(snipBackground(preSmooth, maxHalfWindow=self.snipHalfWindow, useLogLogSqrt=True), 0.0)
        zRaw = (countsFloat - bg) / np.sqrt(np.maximum(bg, 1.0))
        return gaussian_filter1d(zRaw, sigma=self.smoothSigma, mode="nearest")
    
    def predictChannelProba(self, counts, precomputedFeatures=None, spectrumIndex=None):
        """Map smoothed local z-score monotonically to (0, 1) via a sigmoid for ROC/PR curves."""
        zScore = self._localZScore(counts)
        return 1.0 / (1.0 + np.exp(-np.clip((zScore - self.heightSigma) / 1.5, -30.0, 30.0)))
    
    def predictPeaks(self, counts, probThreshold=None, precomputedFeatures=None, spectrumIndex=None, lowThreshold=False):
        zScore = self._localZScore(counts)
        height = 0.5 if lowThreshold else self.heightSigma
        prom = 0.5 if lowThreshold else self.prominenceSigma
        peakIndices, properties = find_peaks(
            zScore,
            height=height,
            prominence=prom,
            distance=self.minDistanceChannels
        )
        if peakIndices.size == 0:
            return np.array([], dtype="float"), np.array([], dtype="float")
        scores = properties["prominences"]
        return peakIndices.astype(float) + 0.5, scores
    
    def complexitySummary(self):
        return "4 hand-tuned parameters (non-learned)"