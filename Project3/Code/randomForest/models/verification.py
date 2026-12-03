"""
Known-answer unit tests for feature extraction, targets, peak extraction,
matcher, and F_beta.
"""

import numpy as np

from data.features import buildChannelTargets, extractChannelFeatures, getFeatureNames
from models.evaluation import fBetaScore
from models.matching import extractPeaksFromProbabilities, matchPeaks


def runVerificationTests():
    """
    Known-answer tests for feature extraction, targets, peak extraction,
    matcher, and F_beta.
    
    Project 3 Takeaway #6: Verification comes before results.
    
    LLM-assisted
    ------------
    Tool: Gemini (December 2026)
    Role: Wrote unit tests covering edge cases
    """
    # 1. Exact & boundary peak matching
    m1 = matchPeaks([100.2, 250.0, 500.0], [100.0, 255.0], [10.0, 8.0], toleranceFwhmFraction=0.5)
    assert (m1["tp"], m1["fp"], m1["fn"]) == (1, 2, 1), f"Unexpected m1: {m1}"
    
    # 2. Duplicate predictions near one true peak ⟶ strictly 1 TP + 1 FP
    # (1-to-1 constraint)
    m2 = matchPeaks([100.1, 100.9], [100.0], [10.0])
    assert (m2["tp"], m2["fp"], m2["fn"]) == (1, 1, 0), f"Unexpected m2: {m2}"
    assert np.isclose(m2["positionErrors"][0], 0.1), "Should match the closer prediction!"
    
    # 3. Empty prediction / empty truth edge cases
    m3 = matchPeaks([], [50.0, 120.0], [8.0, 8.0])
    assert (m3["tp"], m3["fp"], m3["fn"]) == (0, 0, 2)
    m4 = matchPeaks([50.0], [], [])
    assert (m4["tp"], m4["fp"], m4["fn"]) == (0, 1, 0)
    
    # 4. Target builder respects significance threshold, peak-type filter
    # & flank ignore mask
    targets, ignoreMask = buildChannelTargets(
        numberOfChannels=200,
        allLabelChannels=np.array([50.5, 110.5, 150.5]),
        allLabelFwhmChannels=np.array([10.0, 10.0, 10.0]),
        allLabelSignificances=np.array([6.0, 8.0, 2.0]),
        allLabelPeakTypes=np.array([0, 4, 0]),
        minSignificance=3.0,
        allowedPeakTypes=(0, 1, 2)
    )
    assert targets[50] == 1 and targets[110] == 0 and targets[150] == 0
    assert ignoreMask[110] and ignoreMask[150] and not ignoreMask[50]
    assert ignoreMask[56]
    
    # 5. Probability centroid recovery on a symmetric bump
    ch = np.arange(200, dtype=float) + 0.5
    fakeProb = np.exp(-0.5 * ((ch - 73.4) / 2.0) ** 2)
    foundCh, _ = extractPeaksFromProbabilities(fakeProb, probThreshold=0.5, smoothSigma=0.5)
    assert foundCh.size == 1 and abs(foundCh[0] - 73.4) < 0.05, f"Centroid drift: {foundCh}"
    
    # 6. Feature extraction produces finite values even on all-zero spectra
    featsZero = extractChannelFeatures(np.zeros(256))
    assert featsZero.shape == (256, len(getFeatureNames()))
    assert np.all(np.isfinite(featsZero))
    
    # 7. F_beta weights precision > recall for beta=0.5
    assert fBetaScore(0.9, 0.5, beta=0.5) > fBetaScore(0.5, 0.9, beta=0.5)
    assert np.isclose(fBetaScore(0.8, 0.4, beta=0.5), 1.25 * 0.8 * 0.4 / (0.25 * 0.8 + 0.4))
    
    print("All 7 verification tests passed!")