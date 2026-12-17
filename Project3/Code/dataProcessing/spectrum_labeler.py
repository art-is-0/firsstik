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

# Code/ must be on the path: the shared data/ and models/ packages and config.py live there
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.datasets import loadSimulatedSplit, getVisiblePeaks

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




def prepareSimulatedSpectrum(data, spectrumIndex, minSignificance=7, allowedPeakTypes=(0, 1, 2)):
    """Give one simulated spectrum the same form as a measured file with a single detector.

    Each simulated spectrum has its own calibration E(c) = keVOffset + keVPerChannel*c
    + keVPerChannel2*c^2 (same convention as channelEdgesInKeV in oscarSimulator/spectrum_parts.py),
    so the energy axis is built per spectrum, at the channel centres c = j + 0.5.

    data: dict from loadSimulatedSplit
    spectrumIndex: which spectrum (row) to take
    minSignificance, allowedPeakTypes: which true peaks to return; the defaults are the ones the
        models are scored on (significance > 7, full-energy + single/double escape)

    returns:
        binCentres: (channels,) energy at each channel centre, keV
        counts: (1, channels) counts of this spectrum, 2D like a file with one detector
        truePeaks: dict from getVisiblePeaks (keVEnergy, channel, fwhmChannels, significance, ...)

    LLM-assisted
    ------------
    Tool: Claude (Claude Code, Opus 5.5, December 2026)
    Level: 2 (Snippet)
    Role: wrote the function at the author's request, using the author's calibration formula.
    Modifications: none yet. Checked that labelChannel maps to labelKeVEnergy with this calibration.
    """
    counts = data["counts"][spectrumIndex:spectrumIndex + 1]   # slice keeps it 2D: (1, channels)

    channelCentres = np.arange(counts.shape[1]) + 0.5
    binCentres = (data["keVOffset"][spectrumIndex]
                  + data["keVPerChannel"][spectrumIndex] * channelCentres
                  + data["keVPerChannel2"][spectrumIndex] * channelCentres**2)

    truePeaks = getVisiblePeaks(data, spectrumIndex,
                                minSignificance=minSignificance, allowedPeakTypes=allowedPeakTypes)
    return binCentres, counts, truePeaks


def readSpectraWithBackground(binCentres,counts,  fwhmFactor=1.5, smoothSigma=5.0,
                              useLogLogSqrt=False):
    """Read every detector's spectrum from an OSCAR .root file and estimate its SNIP background.

    Same steps as main() in oscarSimulator/extract_backgrounds.py, but as a function that returns
    the arrays instead of saving a .npz:
        1. read the TH2 (energy x detector) with readSpectraPerDetector
        2. SNIP half-window per bin = fwhmFactor x FWHM(E) / bin width (at least 3 bins)
        3. smooth each spectrum with a Gaussian of smoothSigma bins (0 = no smoothing)
        4. run snipBackground on each smoothed spectrum

    
    inputs: 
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
    
    binWidth = binCentres[1] - binCentres[0]
    keVFWHM = LaBr3Detector().fwhm(binCentres)
    halfWindow = np.maximum(np.rint(fwhmFactor * keVFWHM / binWidth).astype(int), 3)

    smoothedCounts = gaussian_filter1d(counts, smoothSigma, axis=1) if smoothSigma > 0 else counts
    background = np.array([
        snipBackground(spectrum, halfWindow, useLogLogSqrt=useLogLogSqrt) for spectrum in smoothedCounts
    ])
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
                   selectedFits=None, showUnselected=True, figure=None, axes=None):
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
    figure, axes: optional, to draw into your own figure instead of a new one (e.g. measured and
        simulated side by side). axes is one Axes (one detector) or an array/list of Axes with at
        least one per detector; detector i is drawn in the i-th Axes (flattened), extra Axes are left
        untouched. figure defaults to the figure of the first Axes. With your own axes nothing is
        saved unless outputPath is given, and the common x/y labels and title are only set if you
        pass a title.
    returns: the matplotlib Figure

    LLM-assisted
    ------------
    Tool: Claude (Claude Code, Opus 5.5, December 2026)
    Level: 4 (Substantial)
    Role: wrote the whole function on request, for visual inspection of the fits.
    Modifications: none yet. Later (Claude, at the author's request): optional figure/axes to draw
    into existing axes.
    """
    numberOfDetectors = counts.shape[0]
    usingOwnAxes = axes is not None
    if usingOwnAxes:
        axesGrid = np.atleast_1d(np.asarray(axes, dtype=object)).ravel()[:numberOfDetectors]
        if axesGrid.size < numberOfDetectors:
            raise ValueError(f"Got {axesGrid.size} axes for {numberOfDetectors} detectors; "
                             "pass at least one Axes per detector")
        if figure is None:
            figure = axesGrid[0].figure
    else:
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

    if not usingOwnAxes or title:
        figure.supxlabel("energy [keV]")
        figure.supylabel("counts per bin")
    if title:
        figure.suptitle(title)

    if outputPath is None and usingOwnAxes:
        outputPath = False   # the caller saves their own figure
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




def prepareMeasuredForModels(binCentres, counts):
    """
    Converts measured data to readable format for the MLs, cutting of bins and counts above 16 MeV
    Params:
        binCentres: all bin centres from a measured spectra
        counts: all counts --:--
    Returns:
        slicedCounts_3D: Sliced bin centres for kept detectors
        keptDetectors: Id of detectors that were not empty
        keVOffset: The offset of each spectra
        keVPerChannel: Binning of the channels in keV
    
    """
    #slicing to give unet the shape it wants. includes first 0-16 MeV
    slicedBinCentres = binCentres[:8192] 
    slicedCounts= counts[:, :8192]
    #removing empty detectors
    totals = slicedCounts.sum(axis =1)
    mask = totals > 0
    slicedCounts = slicedCounts[mask]
    keptDetectors = np.flatnonzero(mask)

    #converting channel number back to energy using E(channel) = A + w * channel
    keVPerChannel = slicedBinCentres[1] - slicedBinCentres[0]
    #correcting for 0.5 offset
    keVOffset = slicedBinCentres[0] - keVPerChannel * 0.5
    # LLM (Claude): replaced the keVEnergy line with returning A and binWidth, since the channels
    # come from the models later (keV = A + binWidth * channel); checked 506.5 -> binCentres[506].
    slicedCounts_3D = slicedCounts[:, np.newaxis, :].astype(np.float32) # output shape (nSpectra, 1, 8192) ready for use with float32 for pytorch
    return slicedCounts_3D, keptDetectors, keVOffset, keVPerChannel





def plotPulls(table, by="keVTrue", pullRange=6.0, binWidth=0.5, numberOfColumns=5, title="", outputPath=None):
    """Histograms of the pull, (fitted mean - true mean) / fitted error: all fits, then one panel per peak.


    A per-peak panel is red if its n pulls disagree with a standard normal by more than 3 standard
    errors: |mean| > 3 / sqrt(n) or std > 1 + 3 / sqrt(2 n). Otherwise it is blue.

    table: DataFrame with a pull column, i.e. from simulated spectra fitted at their true peaks
        (SpectrumFits.toDataFrame after fit() without arguments); several can be joined with pd.concat
    by: column that defines the panels. Use keVTrue, not peakIndex, which can mean different peaks
        in different spectra
    pullRange: pulls beyond +-pullRange are counted in the outermost bins; "outside" in the panel
        title gives their number. mean and std use all pulls, not the clipped ones.
    outputPath: where to save the figure; None does not save
    returns: (figure, summary), summary being a DataFrame with n, mean, std, outside and flagged per peak

    LLM-assisted
    ------------
    Tool: Claude (Claude Code, Opus 5.5, December 2026)
    Level: 2 (Snippet)
    Role: wrote the function on request, to judge the refitting strategy.
    Modifications: none yet. Tested on simulated_Al27, simulated_Pd106 and simulated_Si28.
    """
    if "pull" not in table:
        raise ValueError("No pull column: fit simulated spectra with .fit() without arguments first")
    table = table[np.isfinite(table["pull"])]   # failed fits have no pull

    groups = [(value, group["pull"].to_numpy()) for value, group in table.groupby(by)]
    numberOfRows = int(np.ceil((len(groups) + 1) / numberOfColumns))
    figure, axesGrid = plt.subplots(numberOfRows, numberOfColumns, squeeze=False, sharex=True,
                                    layout="constrained", figsize=(2.6 * numberOfColumns, 2.1 * numberOfRows))
    edges = np.linspace(-pullRange, pullRange, int(round(2 * pullRange / binWidth)) + 1)
    x = np.linspace(-pullRange, pullRange, 300)

    summary = []
    for axes, (value, pulls) in zip(axesGrid.flat, [("all", table["pull"].to_numpy())] + groups):
        n = pulls.size
        mean, std = pulls.mean(), (pulls.std(ddof=1) if n > 1 else np.nan)
        outside = int((np.abs(pulls) > pullRange).sum())
        flagged = bool(abs(mean) > 3 / np.sqrt(n) or std > 1 + 3 / np.sqrt(2 * n))
        isAll = isinstance(value, str)
        colour = "0.6" if isAll else ("indianred" if flagged else "steelblue")

        axes.hist(np.clip(pulls, -pullRange, pullRange), bins=edges, color=colour)
        axes.plot(x, n * (edges[1] - edges[0]) * scipy.stats.norm.pdf(x), color="k", ls="--", lw=0.9)
        axes.axvline(0, color="k", lw=0.5)
        name = "all peaks" if isAll else (f"{value:.1f} keV" if by.startswith("keV") else f"{by} {value}")
        axes.set_title(f"{name}\nn {n}, mean {mean:.3g}, std {std:.3g}, outside {outside}", fontsize=7)
        if not isAll:
            summary.append({by: value, "n": n, "mean": mean, "std": std, "outside": outside, "flagged": flagged})
    for axes in axesGrid.flat[len(groups) + 1:]:
        axes.set_visible(False)

    figure.supxlabel("pull = (fitted mean - true mean) / fitted error")
    figure.supylabel("number of fits")
    if title:
        figure.suptitle(title)
    if outputPath:
        figure.savefig(outputPath, dpi=200)
        print(f"Saved {outputPath}")
    return figure, pd.DataFrame(summary)


class SpectrumFits:
    """Spectra, their SNIP background and the Gaussian fits to them, kept together.

    A thin wrapper around the functions above: it stores the arrays that always travel together
    (binCentres, counts, background, keVReferences, fitRanges, results) and passes them on, so
    the functions are still usable on their own and the existing notebook cells keep working.

    One object holds spectra that share one energy axis:
        - measured: all detectors of one .root file (SpectrumFits.fromRootFile)
        - simulated: one spectrum, since every simulated spectrum has its own calibration
          (SpectrumFits.fromSimulated)

    Typical use:
        measured = SpectrumFits.fromRootFile(path, "h_LaBr3_energy", name="27Al measured")
        measured.fit(keVReferences)                  # fit windows from makeFitRanges
        table = measured.toDataFrame()
        measured.plot(axes=someAxes)

        simulated = SpectrumFits.fromSimulated(data, 3)
        simulated.fit()                              # default: its true peak energies
        table = simulated.toDataFrame()              # also has keVTrue, keVResidual, pull, ...

    Attributes:
        binCentres: (channels,) energy at each bin centre, keV
        counts: (spectra, channels) counts
        background: (spectra, channels) SNIP background
        name: free text, used in tables and titles
        truePeaks: dict from getVisiblePeaks for simulated spectra, None for measured
        spectrumIds: (spectra,) what each row is: measured detector numbers, or the simulated
            spectrum index
        keVReferences, fitRanges, results: set by fit(); None before

    LLM-assisted
    ------------
    Tool: Claude (Claude Code, Opus 5.5, December 2026)
    Level: 3 (Skeleton)
    Role: wrote the class at the author's request as a thin wrapper around the author's functions
    (and the LLM-assisted ones above); no fitting or plotting logic is new.
    Modifications: none yet. Tested that the 27Al fit results are identical to calling the
    functions directly.
    """

    def __init__(self, binCentres, counts, background=None, name="", truePeaks=None, spectrumIds=None,
                 **backgroundKwargs):
        """binCentres, counts: as for readSpectraWithBackground; counts may be 1D (one spectrum).
        background: give it if already computed; otherwise SNIP is run here with backgroundKwargs
            (fwhmFactor, smoothSigma, useLogLogSqrt)."""
        self.binCentres = np.asarray(binCentres, dtype=float)
        self.counts = np.atleast_2d(counts)
        if background is None:
            _, _, background = readSpectraWithBackground(self.binCentres, self.counts, **backgroundKwargs)
        self.background = np.atleast_2d(background)
        self.name = name
        self.truePeaks = truePeaks
        self.spectrumIds = (np.arange(self.counts.shape[0]) if spectrumIds is None
                            else np.atleast_1d(spectrumIds))
        self.keVReferences = None
        self.fitRanges = None
        self.results = None
        self._fittedTruePeaks = False

    @classmethod
    def fromRootFile(cls, rootPath, histogramName, name="", **backgroundKwargs):
        """All detectors of a measured OSCAR .root file (empty detectors included, as in the file)."""
        binCentres, counts, _ = readSpectraPerDetector(rootPath, histogramName)
        return cls(binCentres, counts, name=name or Path(rootPath).stem, **backgroundKwargs)

    @classmethod
    def fromSimulated(cls, data, spectrumIndex, name="", minSignificance=7, allowedPeakTypes=(0, 1, 2),
                      **backgroundKwargs):
        """One simulated spectrum (data from loadSimulatedSplit), with its true peaks."""
        binCentres, counts, truePeaks = prepareSimulatedSpectrum(
            data, spectrumIndex, minSignificance=minSignificance, allowedPeakTypes=allowedPeakTypes)
        return cls(binCentres, counts, name=name or f"simulated #{spectrumIndex}", truePeaks=truePeaks,
                   spectrumIds=[spectrumIndex], **backgroundKwargs)

    @property
    def binWidth(self):
        """Width of the first bin, keV (all bins for measured data; approximately for simulated)."""
        return self.binCentres[1] - self.binCentres[0]

    def selectSpectra(self, rows):
        """A new SpectrumFits with only the given rows (e.g. one measured detector: [5]).
        The background is copied, not recomputed; fits are not copied."""
        rows = np.atleast_1d(rows)
        return SpectrumFits(self.binCentres, self.counts[rows], background=self.background[rows],
                            name=self.name, truePeaks=self.truePeaks, spectrumIds=self.spectrumIds[rows])

    def fit(self, keVReferences=None, fitRanges=None, fwhmFactor=2):
        """Fit every spectrum with fitGaussians and store the results (also returned).

        keVReferences: peak energies to fit; default for simulated spectra: the true energies
        fitRanges: (peaks, 2) windows; default makeFitRanges(keVReferences, fwhmFactor)
        """
        if keVReferences is None:
            if self.truePeaks is None:
                raise ValueError("Give keVReferences (only simulated spectra have true peaks to default to)")
            keVReferences = self.truePeaks["keVEnergy"]
            self._fittedTruePeaks = True
        else:
            self._fittedTruePeaks = False
        self.keVReferences = keVReferences
        self.fitRanges = makeFitRanges(keVReferences, fwhmFactor) if fitRanges is None else fitRanges
        self.results = fitGaussians(self.fitRanges, self.keVReferences, self.binCentres, self.counts,
                                    self.background)
        return self.results

    def _requireFit(self):
        if self.results is None:
            raise RuntimeError("No fits yet; call .fit(...) first")

    def toDataFrame(self):
        """fitResultsToDataFrame, plus name and spectrumId columns.

        If the fit used the true peaks (simulated, fit() without keVReferences), also keVTrue,
        significance, peakType, keVResidual and pull = keVResidual / keVMeanErr.
        """
        self._requireFit()
        table = fitResultsToDataFrame(self.results, self.keVReferences, self.binWidth)
        if table.empty:
            return table
        table.insert(0, "name", self.name)
        table.insert(1, "spectrumId", self.spectrumIds[table["detector"].astype(int)])
        if self._fittedTruePeaks:
            # peakIndex is the position in keVReferences, which here is truePeaks["keVEnergy"]
            peakIndex = table["peakIndex"].astype(int)
            table["keVTrue"] = self.truePeaks["keVEnergy"][peakIndex]
            table["significance"] = self.truePeaks["significance"][peakIndex]
            table["peakType"] = self.truePeaks["peakType"][peakIndex]
            table["keVResidual"] = table["keVMean"] - table["keVTrue"]
            table["pull"] = table["keVResidual"] / table["keVMeanErr"]
        return table

    def isolatedFits(self, fwhmFactor=2, keVNeighbours=None):
        """toDataFrame, keeping only peaks with no other peak within fwhmFactor x FWHM.

        The distance is between the reference energies (not the fitted means), and FWHM is the
        detector curve at the peak's own energy. Both peaks of a close pair are removed.

        fwhmFactor: smallest allowed distance to the nearest other peak, in FWHM
        keVNeighbours: energies that count as neighbours; default is the fitted energies. Give a
            longer list to include peaks that are in the spectrum but were not fitted.

        LLM-assisted
        ------------
        Tool: Claude (Claude Code, Opus 5.5, December 2026)
        Level: 2 (Snippet)
        Role: wrote the method; the distance cut and its default were chosen by the author.
        Modifications: none yet. Tested on the simulated and measured 27Al, 106Pd and 28Si spectra.
        """
        table = self.toDataFrame()
        if table.empty:
            return table
        neighbours = np.asarray(self.keVReferences if keVNeighbours is None else keVNeighbours, dtype=float).ravel()
        neighbours = neighbours[np.isfinite(neighbours)]
        keVPeaks = table["keVReference"].to_numpy(dtype=float)

        distance = np.abs(keVPeaks[:, None] - neighbours[None, :])   # (fits, neighbours)
        distance[distance < 1e-3] = np.inf                           # the peak itself is not a neighbour
        nearest = distance.min(axis=1, initial=np.inf)
        return table[nearest > fwhmFactor * LaBr3Detector().fwhm(keVPeaks)].reset_index(drop=True)

    def plot(self, **plotKwargs):
        """plotFitResults with the stored arrays; plotKwargs are passed on (axes, selectedFits,
        showReference, title, outputPath, ...). Returns the Figure."""
        self._requireFit()
        plotKwargs.setdefault("title", "" if "axes" in plotKwargs else self.name)
        return plotFitResults(self.results, self.keVReferences, self.fitRanges, self.binCentres,
                              self.counts, self.background, **plotKwargs)

    def forModels(self):
        """prepareMeasuredForModels on the stored spectra: (counts for the models, kept rows,
        keVOffset, keVPerChannel). Kept rows index self.counts; self.spectrumIds[keptRows] gives the
        detector numbers."""
        return prepareMeasuredForModels(self.binCentres, self.counts)

    def __repr__(self):
        fitted = "not fitted" if self.results is None else f"{len(self.keVReferences)} peaks fitted"
        return (f"SpectrumFits({self.name!r}: {self.counts.shape[0]} spectra x {self.counts.shape[1]} bins "
                f"of {self.binWidth:g} keV, {fitted})")
