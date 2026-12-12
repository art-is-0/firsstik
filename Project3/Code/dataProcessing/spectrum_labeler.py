"""
General idea:
Fit gaussians to significant peaks of the calibrated spectra to use for the ML models. 
Lables that need to be stored and why are as follows:
- Centre of gaussian (stored with same binning as the network will see)
    - should represent the true energy of the peaks
- FWHM 
    - to score significance 
- Area of peak
    - to score significance
- Significance of peaks
    - Using significance = 0.98 * area / sqrt(all expected counts within +-1 FWHM)

This labeler should work on both the simulated spectra and actual data. NOTE test this.

Outline of building of file:
1. Import spectra 
2. Get background with SNIP
3. Fit with gaussians on top of background using scipy.curve_fit. Find best defined peaks to do this for with each dataset
    - estimate systematic uncertainty and compare with statistical uncertainty. systematic should be small
4. Report pcov, uncertainty of fit and check visually too. Maybe make plots that show this visually

5. pick out peaks with best fit, and plot with numbering , pcov and such to visually confirm 

Fits of gaussians can be given within ranges as it will all be applied to calibrated data

"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "oscarSimulator"))

from data_reader import readSpectraPerDetector, MEASURED_DIR
from background_estimation import snipBackground
from detector import LaBr3Detector

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy as scipy
from scipy.optimize import curve_fit
from scipy.ndimage import gaussian_filter1d

from typing import Optional, Tuple, List

def gaus( x, k, mu, sigma) -> np.ndarray:
    x_array: np.ndarray = np.asarray(x, dtype=np.float64)

    return k * np.exp( -0.5 * np.power( (x_array - mu) / sigma, 2) )


# raise error for background files not exisitng
# generate them with   extract_backgrounds.py data/measured/27Al_cal2.root --histogram h_LaBr3_energy
#                       extract_backgrounds.py data/measured/si28-sirius-20190313-142346.root
#                       extract_backgrounds.py data/measured/106Pd_27th.root --histogram h_LaBr3_energy


# target information 



def readSpectraWithBackground(rootPath, histogramName, fwhmFactor=1.5, smoothSigma=5.0,
                              useLogLogSqrt=False, verbose=True):
    """Read every detector's spectrum from an OSCAR .root file and estimate its SNIP background.

    Same steps as main() in oscarSimulator/extract_backgrounds.py, but as a function that returns
    the arrays instead of saving a .npz:
        1. read the TH2 (energy x detector) with readSpectraPerDetector
        2. SNIP half-window per bin = fwhmFactor x FWHM(E) / bin width (at least 3 bins)
        3. smooth each spectrum with a Gaussian of smoothSigma bins (0 = no smoothing)
        4. run snipBackground on each smoothed spectrum

    rootPath: path to the .root file, e.g. MEASURED_DIR / "27Al_cal2.root"
    histogramName: "energy_cal_labr" (28Si, 1 keV bins) or "h_LaBr3_energy" (27Al, 106Pd, 2 keV bins)
    smoothSigma: in BINS, so it is 5 keV for 1 keV bins but 10 keV for 2 keV bins.

    returns:
        binCentres: (channels,) bin centres in keV
        counts: (detectors, channels) measured counts per bin (not smoothed)
        background: (detectors, channels) SNIP background per bin

    LLM-assisted
    ------------
    Tool: Claude (Claude Code, Opus 5.5, December 2026)
    Level: 2 (Snippet)
    Role: wrapped the author's snippet (copied from extract_backgrounds.py) in a function, replacing
    the argparse arguments with keyword parameters.
    Modifications: none yet.
    """
    binCentres, counts, axisTitle = readSpectraPerDetector(rootPath, histogramName)

    binWidth = binCentres[1] - binCentres[0]
    keVFWHM = LaBr3Detector().fwhm(binCentres)
    halfWindow = np.maximum(np.rint(fwhmFactor * keVFWHM / binWidth).astype(int), 3)

    smoothedCounts = gaussian_filter1d(counts, smoothSigma, axis=1) if smoothSigma > 0 else counts
    background = np.array([
        snipBackground(spectrum, halfWindow, useLogLogSqrt=useLogLogSqrt) for spectrum in smoothedCounts
    ])

    if verbose:
        print(f"Read '{histogramName}': {counts.shape[0]} detectors x {counts.shape[1]} bins "
              f"of {binWidth:g} (x axis: {axisTitle!r})")
        print(f"SNIP half-window {fwhmFactor} x FWHM(E): {halfWindow[0]} to {halfWindow[-1]} bins")

    return binCentres, counts, background

def makeSnipPlusLinearModel(backgroundInWindow, keVReference):
    """Fit model: fixed SNIP background + linear correction + one Gaussian.
    
    LLM-assisted
    ------------
    Tool: Claude (Claude Code, Opus 5.5, December 2026)
    Level: 2 (Snippet)
    Role: provide snippet to work with scipy.curve_fit
    """
    def model(keVEnergy, a, b, height, keVMean, keVSigma):
        return (backgroundInWindow
                + a + b * (keVEnergy - keVReference)
                + gaus(keVEnergy, height, keVMean, keVSigma))
    return model                                                                                           


def fitGaussians(fitRanges,
                 keVReferences,
                 binCentres, counts, background # from readSpectraWithBackground
                ):
    """
    Function to fit gaussians to data. Currently for known energies
    """

    results = {}
    for detector in range(counts.shape[0]): #looping through all detectors
        results[detector] = {}
        for i, keVReference in enumerate(keVReferences): #looping through picked out energies
            if counts[detector].sum() == 0:
                pass
            else: 
                failedFit = False
                low, high = fitRanges[i]
                inWindow = (binCentres > low) & (binCentres < high)
                x = binCentres[inWindow]
                y = counts[detector][inWindow]
                backgroundInWindow = background[detector][inWindow]

                fitFunc = makeSnipPlusLinearModel(backgroundInWindow, keVReference)

                # keVEnergy, a, b, height, keVMean, keVSigma
                fwhmGuess = LaBr3Detector().fwhm(keVReference)
                initialGuess = [0, 0, np.max(y-backgroundInWindow), keVReference, fwhmGuess/2.355]
                ySigma = np.sqrt(np.maximum(y, 1)) # uncertainty in gaussian
                try:
                    pOpt, pCov = curve_fit(fitFunc,x,y, p0 = initialGuess, sigma=ySigma ,absolute_sigma=True,
                                       # bounds = (lower for every parameter, upper for every parameter),
                                       # order a, b, height, keVMean, keVSigma
                                       bounds = ([-np.inf, -np.inf, 0, keVReference - fwhmGuess, 0.3 * fwhmGuess / 2.355],
                                                 [ np.inf,  np.inf, np.inf, keVReference + fwhmGuess, 3 * fwhmGuess / 2.355]))  # tight bounds on energy
                except RuntimeError as e:
                    print(f"Detector {detector} fit failed for keVReference {keVReference}: {e}")
                    pOpt = np.asarray(initialGuess)
                    pErr = np.zeros_like(pOpt)
                    failedFit = True


                pErr = np.sqrt(np.diag(pCov))
                fitCurve = fitFunc(x, *pOpt)


                chi2 = np.sum(((y - fitCurve) / ySigma)**2)
                ndof = len(y) - len(pOpt)
                reducedChi2 =  chi2/ndof
                pVal = scipy.stats.chi2.sf(chi2, ndof)


                results[detector][keVReference] = {
                    "pOpt" : pOpt,
                    "pCov" : pCov,
                    "pErr" : pErr,
                    "chi2" : chi2,
                    "ndof" : ndof,
                    "reducedChi2" : reducedChi2,
                    "pVal" : pVal,
                    "fitCurve" : fitCurve,
                    "failedFit": failedFit}

    return results


# Gaussian FWHM = FWHM_PER_SIGMA * sigma
FWHM_PER_SIGMA = 2 * np.sqrt(2 * np.log(2))
FIT_FIGURE_DIR = Path(__file__).resolve().parent / "figures"


def fitResultsToDataFrame(results, keVReferences, binWidth):
    """Collect the fit results of every detector and peak into one table (one row per fit).

    results: dict from fitGaussians, results[detector][keVReference] = dict with pOpt, pErr, pCov,
        chi2, ndof, reducedChi2, pVal (pOpt order: a, b, height, keVMean, keVSigma)
    keVReferences: the same list given to fitGaussians; peakIndex in the table is the position in
        it, and matches the #number in plotFitResults
    binWidth: keV per bin, to turn the Gaussian into counts (area = height * sigma * sqrt(2 pi) / binWidth)

    Columns: detector, peakIndex, keVReference, keVMean (+ Err), keVShift = keVMean - keVReference,
    keVFwhm (+ Err), fwhmRatio = fitted FWHM / LaBr3Detector FWHM curve at keVMean, area (+ Err),
    a, b (linear background correction), chi2, ndof, reducedChi2, pVal.
    a, b (linear background correction), chi2, ndof, reducedChi2, pVal, failedFit.
    Detectors or peaks without an entry in results (empty detectors) have no row; failed fits
    (fit["failedFit"] True) get a row with only detector, peakIndex, keVReference and failedFit.

    LLM-assisted
    ------------
    Tool: Claude (Claude Code, Opus 5.5, December 2026)
    Level: 4 (Substantial)
    Role: wrote the whole function on request, for visual inspection of the fits.
    Modifications: none yet.
    """
    detectorModel = LaBr3Detector()
    rows = []
    for detector, peakResults in results.items():
        for peakIndex, keVReference in enumerate(keVReferences):
            fit = peakResults.get(keVReference)
            if fit is None:
                continue
            if fit.get("failedFit", False):
                # Keep a row so failed fits are visible in the table; no fitted values
                rows.append({"detector": detector, "peakIndex": peakIndex,
                             "keVReference": keVReference, "failedFit": True})
                continue
            a, b, height, keVMean, keVSigma = fit["pOpt"]
            aErr, bErr, heightErr, keVMeanErr, keVSigmaErr = fit["pErr"]

            # Area of the Gaussian in counts, with the height-sigma covariance included:
            # (dA/A)^2 = (dh/h)^2 + (ds/s)^2 + 2 cov(h, s) / (h s)
            area = height * keVSigma * np.sqrt(2 * np.pi) / binWidth
            relativeVariance = ((heightErr / height) ** 2 + (keVSigmaErr / keVSigma) ** 2
                                + 2 * fit["pCov"][2, 4] / (height * keVSigma))
            areaErr = abs(area) * np.sqrt(max(relativeVariance, 0.0))

            rows.append({
                "detector": detector,
                "peakIndex": peakIndex,
                "keVReference": keVReference,
                "keVMean": keVMean,
                "keVMeanErr": keVMeanErr,
                "keVShift": keVMean - keVReference,
                "keVFwhm": FWHM_PER_SIGMA * keVSigma,
                "keVFwhmErr": FWHM_PER_SIGMA * keVSigmaErr,
                "fwhmRatio": FWHM_PER_SIGMA * keVSigma / detectorModel.fwhm(keVMean),
                "area": area,
                "areaErr": areaErr,
                "a": a,
                "b": b,
                "chi2": fit["chi2"],
                "ndof": fit["ndof"],
                "reducedChi2": fit["reducedChi2"],
                "pVal": fit["pVal"],
                "failedFit": False,
            })
    return pd.DataFrame(rows)


def plotFitResults(results, keVReferences, fitRanges, binCentres, counts, background, targetName=None,
                   showReference=True, logScale=True, numberOfColumns=4, title="", outputPath=None,
                   selectedFits=None, showUnselected=True):
    """One large figure with a panel per detector: spectrum, SNIP background and every fit.

    Per fitted peak (one colour per peak, the same in all panels):
        - the fit curve over its window
        - a point at the fitted mean with its uncertainty as a horizontal error bar
        - a label "#peakIndex: mean +- error keV, chi2/ndof, p" joined to the peak by a line;
          labels alternate between two heights so neighbouring peaks overlap less
        - if showReference: a dotted vertical line at keVReference (drawn even if the fit failed)
        - if fit["failedFit"] is True: the stored fitCurve as red crosses and a "fit failed" label
          instead of the curve, mean and chi2
    Each panel shows the energy range covered by all fit windows (plus 5 %). Empty detectors get an
    empty panel with a note. Zoom into the saved file to read the labels.

    results, keVReferences, fitRanges, binCentres, counts, background: as used for fitGaussians
    outputPath: where to save (.png or .pdf); default figures/fit_inspection.png next to this file;
        pass False to not save
    selectedFits: optional DataFrame from fitResultsToDataFrame, e.g. filtered on reducedChi2.
        Only the fits whose (detector, peakIndex) is in it are drawn with colour and label.
        None (default) draws every fit.
    showUnselected: with selectedFits, draw the other fits as thin light-grey curves without a
        label (True) or leave them out (False). Reference lines are drawn either way.
    returns: the matplotlib Figure

    LLM-assisted
    ------------
    Tool: Claude (Claude Code, Opus 5.5, December 2026)
    Level: 4 (Substantial)
    Role: wrote the whole function on request, for visual inspection of the fits.
    Modifications: none yet.
    """
    numberOfDetectors = counts.shape[0]
    numberOfRows = int(np.ceil(numberOfDetectors / numberOfColumns))
    figure, axesGrid = plt.subplots(numberOfRows, numberOfColumns, squeeze=False, layout="constrained",
                                    figsize=(6.5 * numberOfColumns, 3.8 * numberOfRows))

    keVLow = min(low for low, _ in fitRanges)
    keVHigh = max(high for _, high in fitRanges)
    keVMargin = 0.05 * (keVHigh - keVLow)
    shown = (binCentres >= keVLow - keVMargin) & (binCentres <= keVHigh + keVMargin)
    peakColours = plt.cm.tab10(np.arange(len(keVReferences)) % 10)

    # (detector, peakIndex) pairs to draw in full; None means all of them
    if selectedFits is None:
        selectedPairs = None
    else:
        selectedPairs = set(zip(selectedFits["detector"].astype(int), selectedFits["peakIndex"].astype(int)))

    for detector, axes in enumerate(axesGrid.flat):
        if detector >= numberOfDetectors:
            axes.set_visible(False)
            continue
        axes.set_title(f"detector {detector}", fontsize=9)
        axes.tick_params(labelsize=7)
        spectrum = counts[detector]
        if spectrum.sum() == 0:
            axes.text(0.5, 0.5, "empty detector", transform=axes.transAxes, ha="center", color="0.5")
            continue

        axes.step(binCentres[shown], spectrum[shown], where="mid", color="0.35", lw=0.6)
        axes.plot(binCentres[shown], background[detector][shown], color="0.6", lw=0.8, ls="--")
        maxShown = max(spectrum[shown].max(), 1)

        fitsInDetector = results.get(detector, {})
        for peakIndex, (keVReference, (low, high)) in enumerate(zip(keVReferences, fitRanges)):
            colour = peakColours[peakIndex]
            if showReference:
                axes.axvline(keVReference, color=colour, ls=":", lw=0.9)
            fit = fitsInDetector.get(keVReference)
            if fit is None:
                continue

            # The same window as in fitGaussians, so x matches the stored fitCurve
            inWindow = (binCentres > low) & (binCentres < high)

            if selectedPairs is not None and (detector, peakIndex) not in selectedPairs:
                if showUnselected:
                    axes.plot(binCentres[inWindow], fit["fitCurve"], color="0.75", lw=0.8)
                continue

            if fit.get("failedFit", False):
                # Failed fit: the stored curve (from the initial guess) as red crosses, no mean or chi2
                axes.plot(binCentres[inWindow], fit["fitCurve"], ls="none", marker="x", ms=3,
                          color="red", markevery=max(1, inWindow.sum() // 25))
                yFailed = max(np.max(fit["fitCurve"]), 1)
                axes.annotate(f"#{peakIndex}: fit failed", xy=(keVReference, yFailed),
                              xytext=(keVReference, yFailed * 3 if logScale else yFailed + 0.15 * maxShown),
                              ha="center", va="bottom", fontsize=6, color="red",
                              arrowprops=dict(arrowstyle="-", color="red", lw=0.6))
                continue

            axes.plot(binCentres[inWindow], fit["fitCurve"], color=colour, lw=1.3)

            keVMean, keVMeanErr = fit["pOpt"][3], fit["pErr"][3]
            yPeak = max(np.max(fit["fitCurve"]), 1)
            axes.errorbar(keVMean, yPeak, xerr=keVMeanErr, fmt="o", ms=2.5, color=colour, capsize=2, lw=1)

            if logScale:
                yLabel = yPeak * (3 if peakIndex % 2 == 0 else 10)
            else:
                yLabel = yPeak + maxShown * (0.15 if peakIndex % 2 == 0 else 0.35)
            labelText = (f"#{peakIndex}: {keVMean:.2f} ± {keVMeanErr:.2f} keV\n"
                         f"χ²/ν = {fit['reducedChi2']:.2f}, p = {fit['pVal']:.2g}")
            axes.annotate(labelText, xy=(keVMean, yPeak), xytext=(keVMean, yLabel),
                          ha="center", va="bottom", fontsize=6, color=colour,
                          arrowprops=dict(arrowstyle="-", color=colour, lw=0.6))

        axes.set_xlim(keVLow - keVMargin, keVHigh + keVMargin)
        if logScale:
            axes.set_yscale("log")
            positiveShown = spectrum[shown][spectrum[shown] > 0]
            axes.set_ylim(max(0.5, 0.3 * positiveShown.min()), maxShown * 60)
        else:
            axes.set_ylim(0, maxShown * 1.6)

    figure.supxlabel("energy [keV]")
    figure.supylabel("counts per bin")
    if title:
        figure.suptitle(title)

    if outputPath is None:
        FIT_FIGURE_DIR.mkdir(exist_ok=True)
        outputPath = FIT_FIGURE_DIR / f"{targetName}fit_inspection.png"
    if outputPath:
        figure.savefig(outputPath, dpi=150)
        print(f"Saved {outputPath}")
    return figure

def makeFitRanges(keVEnergies,fwhmFactor=2):
    """
    keVEnergies: energy values to make fits for
    fwhmFactor: int or array containing fwhm factors to use 
    """
    detector = LaBr3Detector()
    keVEnergies = np.array(keVEnergies).flatten()
    keVRangesLower = keVEnergies- fwhmFactor*detector.fwhm(keVEnergies)
    keVRangesUpper = keVEnergies+ fwhmFactor*detector.fwhm(keVEnergies)
    keVRanges = np.column_stack((keVRangesLower, keVRangesUpper))
    return keVRanges



