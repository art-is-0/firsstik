"""Plot a simulated spectrum next to a measured OSCAR spectrum, for a visual check of the simulator.

The simulated spectrum uses known full-energy peak energies for the target of the measured
dataset (read from the file name: si28-..., 27Al_..., 106Pd_...), plus contaminants and the
511 keV and La-138 peaks. It is built in the same binning as the calibrated measured spectrum
(1 keV for energy_cal_labr, 2 keV for h_LaBr3_energy), so the two can be overlaid in keV.

No background is extracted from the dataset itself: the background SHAPE is always the one
fitted to the 28Si run (data/backgrounds, fitBackgroundCoefficients). Peak areas and the
background level are found together by one weighted non-negative least-squares fit of
templates to the measured counts:
    - one template per peak: Gaussian full-energy peak + Compton continuum + escape peaks
      (simulator widths and ratios, all random factors 1)
    - one template for the background shape (fitted polynomial above 500 keV, the measured
      28Si low-energy shape with its hump below, at its measured strength)
    - all templates multiplied by the threshold and upper cut-off
The simulated spectrum is this fitted model plus Poisson noise, so the plot shows how well the
simulator's physics (widths, Compton continua, escape peaks) and the 28Si background shape
describe each dataset.

Run (from proj3/):
    ~/machinelearning/bin/python compare_simulation.py                          # 28Si, detector 0
    ~/machinelearning/bin/python compare_simulation.py 27Al_cal2.root --detector 3
    ~/machinelearning/bin/python compare_simulation.py all                      # every file in data/measured
    ~/machinelearning/bin/python compare_simulation.py 106Pd_27th.root --peaks 511.9 616.2 717.4

Figures are saved to figures/compare_simulation_<target>_detector<N>.png.

LLM usage: Level 4 (Substantial); an LLM wrote this script.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import uproot
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import nnls

import simulate as sim
from data_reader import FIG_DIR, MEASURED_DIR
from data.measured.target_information import TARGETS

# LLM (Claude): shared figure style from Code/plotParams.py. Code/ goes at the END of the path, since
# Code/data would otherwise hide oscarSimulator/data (needed for the import above).
sys.path.append(str(Path(__file__).resolve().parent.parent))
import plotParams  # noqa: E402  (sets the rcParams on import)

FONT_SCALE = 2  # all plotParams font sizes are multiplied by this in the comparison figures
FONT_SIZE_KEYS = ["font.size", "axes.labelsize", "axes.titlesize", "figure.titlesize",
                  "xtick.labelsize", "ytick.labelsize", "legend.fontsize"]

DEFAULT_DATASET = "si28-sirius-20190313-142346.root"
HISTOGRAM_NAMES = ["energy_cal_labr", "h_LaBr3_energy"]  # first one found in the file is used


def targetFromFilename(path):
    """Target key such as "Si28" from a file name like si28-sirius-..., 27Al_cal2 or 106Pd_27th.

    Accepts both orders (mass number first or element first), any capitalisation.
    Returns None if no element + mass number is found.

    LLM usage: Level 4 (Substantial).
    """
    stem = Path(path).stem
    massFirst = re.match(r"(\d+)([A-Za-z]{1,2})(?![a-z])", stem)
    elementFirst = re.match(r"([A-Za-z]{1,2})(\d+)", stem)
    if massFirst:
        massNumber, element = massFirst.group(1), massFirst.group(2)
    elif elementFirst:
        element, massNumber = elementFirst.group(1), elementFirst.group(2)
    else:
        return None
    return element.capitalize() + massNumber


def targetLabel(targetKey):
    """LaTeX-style label like $^{27}$Al for a target key like "Al27".

    LLM usage: Level 4 (Substantial).
    """
    if targetKey in TARGETS:
        return TARGETS[targetKey]["label"]
    match = re.match(r"([A-Za-z]+)(\d+)", targetKey or "")
    return rf"$^{{{match.group(2)}}}${match.group(1)}" if match else str(targetKey)


def readMeasuredSpectra(path, histogramName=None):
    """Read the per-detector LaBr3 energy spectra (TH2: energy x detector) with uproot.

    returns: dict with binEdges (bins + 1,), binCentres (bins,), counts (detectors, bins),
        histogramName

    LLM usage: Level 4 (Substantial).
    """
    with uproot.open(path) as rootFile:
        available = {key.split(";")[0] for key in rootFile.keys()}
        candidates = [histogramName] if histogramName else HISTOGRAM_NAMES
        found = [name for name in candidates if name in available]
        if not found:
            raise KeyError(f"None of {candidates} in {path}")
        histogram = rootFile[found[0]]
        return {
            "binEdges": np.asarray(histogram.axis(0).edges(), dtype=float),
            "binCentres": np.asarray(histogram.axis(0).centers(), dtype=float),
            "counts": np.asarray(histogram.values(), dtype=float).T,
            "histogramName": found[0],
        }


def estimateThreshold(keVBinCentres, measuredCounts, keVSearchMax=300.0):
    """Energy where the smoothed measured counts first reach half their maximum below keVSearchMax.

    keVSearchMax stays below the 511 keV peak, which would otherwise set the maximum (106Pd).

    LLM usage: Level 4 (Substantial).
    """
    region = keVBinCentres < keVSearchMax
    smoothed = gaussian_filter1d(measuredCounts[region].astype(float), 3)
    return float(keVBinCentres[region][np.argmax(smoothed >= 0.5 * smoothed.max())])


def fitPeaksAndBackground(keVBinCentres, measuredCounts, keVPeakEnergies, peakTypes, inputs,
                          backgroundCoefficients, lowEnergyRatio, keVThreshold, keVUpperCutoff, keVFitMin=120.0):
    """Peak areas and background level from one weighted non-negative least-squares fit.

    Templates (on the measured binning, counts per bin): for each peak its full response
    (full-energy peak + Compton continuum + escape peaks) for area 1, and the 28Si background
    shape (sums to 1); all multiplied by the threshold and upper cut-off. Rows are weighted by
    1 / sqrt(counts) (Poisson), so the low-energy bins with many counts do not dominate.
    Overlapping peaks (e.g. 28Si 6879 and 16O 6917 keV) share the counts, but how they are
    split is poorly determined.

    returns:
        peakAreas: (peaks,) full-energy peak areas (counts before threshold/cut-off)
        backgroundAmplitude: number to multiply the background shape by
        response: (bins,) threshold x cut-off on the measured binning

    LLM usage: Level 4 (Substantial).
    """
    response = (sim.lowEnergyThreshold(keVBinCentres, keVThreshold, 8.0)
                * (1 - sim.lowEnergyThreshold(keVBinCentres, keVUpperCutoff, 100.0)))
    peakTemplates = [
        sim.peakResponse(keVBinCentres, keVEnergy, 1.0, inputs["detector"], inputs["escapeRatios"],
                         peakType=peakType)[0] * response
        for keVEnergy, peakType in zip(keVPeakEnergies, peakTypes)
    ]
    backgroundTemplate = sim.backgroundShape(
        keVBinCentres, backgroundCoefficients, inputs["keVFitMin"], inputs["keVFitMax"],
        lowEnergyRatio=lowEnergyRatio, keVLowGrid=inputs["keVLowGrid"], humpScale=1.0) * response
    templates = np.column_stack(peakTemplates + [backgroundTemplate])

    inFitRange = (keVBinCentres >= keVFitMin) & (keVBinCentres <= keVUpperCutoff)
    weights = 1 / np.sqrt(np.maximum(measuredCounts[inFitRange], 1.0))
    amplitudes, _ = nnls(templates[inFitRange] * weights[:, None], measuredCounts[inFitRange] * weights)
    return amplitudes[:-1], amplitudes[-1], response


def compareDataset(datasetPath, detector, args):
    """Fit, simulate and plot one measured dataset.

    returns: dict with
        figurePath: path of the saved figure (None with --no-plot)
        targetKey: e.g. "Al27"
        spectrum: (counts, labels, parameters) of the simulated spectrum cut to the model input
            length (DEFAULT_SETTINGS["numberOfChannels"]), in the format simulate.saveSpectraAsDataset takes
        settings: the simulation settings, with numberOfChannels set to that length

    LLM usage: Level 4 (Substantial).
    Later change (Claude, Opus 5.5, December 2026, at the author's request): the simulated spectrum
    is always at least the model input length long and is returned for saving as a dataset; the
    Poisson draw uses a separate random stream per detector; the plot can be switched off.
    """
    targetKey = args.target or targetFromFilename(datasetPath)
    target = TARGETS.get(targetKey, {})
    keVUpperCutoff = args.upper_cutoff or target.get("keVUpperCutoff", 10000.0)
    keVPeakEnergies = list(args.peaks) if args.peaks else list(target.get("peaks", []))
    if not keVPeakEnergies:
        raise ValueError(f"No peak list for target {targetKey!r}; pass --peaks or add it to TARGETS")

    measured = readMeasuredSpectra(datasetPath, args.histogram)
    if not 0 <= detector < measured["counts"].shape[0]:
        raise ValueError(f"Detector {detector} out of range (file has {measured['counts'].shape[0]})")
    if measured["counts"][detector].sum() == 0:
        raise ValueError(f"Detector {detector} is empty in {datasetPath.name}")

    # Keep only the useful energy range, so the simulation grid stays small, but at least as many
    # bins as the models take, so the spectrum can be saved as a dataset (bins above the
    # cut-off are not used in the fit)
    numberOfModelChannels = sim.DEFAULT_SETTINGS["numberOfChannels"]
    numberOfBins = max(int(np.searchsorted(measured["binEdges"], keVUpperCutoff + 1500.0)), numberOfModelChannels)
    binEdges = measured["binEdges"][:numberOfBins + 1]
    binCentres = measured["binCentres"][:numberOfBins]
    measuredCounts = measured["counts"][detector][:numberOfBins]
    keVBinWidth = binEdges[1] - binEdges[0]

    settings = dict(sim.DEFAULT_SETTINGS)
    settings["numberOfChannels"] = numberOfBins
    settings["keVGridMax"] = float(np.ceil(binEdges[-1]))
    settings["minResponseFactorForLabel"] = 0.0
    inputs = sim.loadSimulationInputs(settings)

    peakTypes = [sim.PEAK_TYPES["fullEnergy"]] * len(keVPeakEnergies)
    if not args.no_fixed_peaks:
        keVPeakEnergies += [sim.KEV_ANNIHILATION_PEAK, sim.KEV_LA138_PEAK]
        peakTypes += [sim.PEAK_TYPES["annihilation511"], sim.PEAK_TYPES["La138"]]

    backgroundCoefficients = inputs["backgroundCoefficients"][args.background_detector].copy()
    lowEnergyRatio = inputs["lowEnergyRatios"][args.background_detector]  # measured hump shape, humpScale 1
    keVThreshold = estimateThreshold(binCentres, measuredCounts)
    peakAreas, backgroundAmplitude, response = fitPeaksAndBackground(
        binCentres, measuredCounts, keVPeakEnergies, peakTypes, inputs, backgroundCoefficients, lowEnergyRatio,
        keVThreshold, keVUpperCutoff)

    # Totals of the fitted model after threshold and cut-off, to set totalCounts and backgroundFraction
    peakTotal = sum(
        (sim.peakResponse(binCentres, keVEnergy, area, inputs["detector"], inputs["escapeRatios"],
                          peakType=peakType)[0] * response).sum()
        for keVEnergy, area, peakType in zip(keVPeakEnergies, peakAreas, peakTypes)
    )
    backgroundTotal = backgroundAmplitude * (
        sim.backgroundShape(binCentres, backgroundCoefficients, inputs["keVFitMin"], inputs["keVFitMax"],
                            lowEnergyRatio=lowEnergyRatio, keVLowGrid=inputs["keVLowGrid"], humpScale=1.0)
        * response).sum()
    numberOfPeaks = len(keVPeakEnergies)
    parameters = {
        "numberOfRandomPeaks": 0,
        "keVPeakEnergies": np.asarray(keVPeakEnergies, dtype=float),
        "peakAreas": np.maximum(np.asarray(peakAreas, dtype=float), 1e-9),
        "peakTypes": np.asarray(peakTypes, dtype=int),
        "widthMultipliers": np.ones(numberOfPeaks),
        "comptonRatioFactors": np.ones(numberOfPeaks),
        "escapeRatioFactors": np.ones(numberOfPeaks),
        "keVOffset": float(binEdges[0]), "keVPerChannel": float(keVBinWidth), "keVPerChannel2": 0.0,
        "fwhmScale": 1.0,
        "backgroundDetectorIndex": args.background_detector,
        "backgroundCoefficients": backgroundCoefficients,
        "humpScale": 1.0,
        "keVThreshold": keVThreshold, "keVThresholdWidth": 8.0,
        "keVUpperCutoff": keVUpperCutoff, "keVUpperCutoffWidth": 100.0,
        "totalCounts": float(peakTotal + backgroundTotal),
        "backgroundFraction": float(backgroundTotal / max(peakTotal + backgroundTotal, 1e-300)),
    }
    expectedCounts, labels = sim.expectedSpectrum(parameters, inputs, settings)
    # One independent random stream per detector, so the detectors do not share their noise
    simulatedCounts = np.random.default_rng([args.seed, detector]).poisson(expectedCounts)

    # The same spectrum cut to the model input length, in the format of the simulated datasets
    inModelRange = labels["channel"] < numberOfModelChannels
    datasetSpectrum = (simulatedCounts[:numberOfModelChannels],
                       {key: values[inModelRange] for key, values in labels.items()},
                       parameters)
    datasetSettings = dict(settings, numberOfChannels=numberOfModelChannels)
    result = {"figurePath": None, "targetKey": targetKey, "spectrum": datasetSpectrum, "settings": datasetSettings}

    datasetName = datasetPath.name
    print(f"\n{datasetName} ({targetKey}), detector {detector}, histogram {measured['histogramName']}, "
          f"{keVBinWidth:g} keV bins")
    print(f"  measured counts {measuredCounts.sum():.4g}, simulated {simulatedCounts.sum():.4g}, "
          f"threshold {keVThreshold:.0f} keV, background fraction {parameters['backgroundFraction']:.2f}")
    for keVEnergy, area in zip(keVPeakEnergies, peakAreas):
        print(f"  peak {keVEnergy:7.1f} keV: fitted area {area:9.0f}")
    if getattr(args, "no_plot", False):
        return result

    def smooth(values):
        return gaussian_filter1d(values.astype(float), args.smooth) if args.smooth > 0 else values

    # Display histograms: sum groups of bins into wider bins (counts are summed, not averaged)
    binsPerDisplayBin = max(1, int(round(args.display_bin / keVBinWidth)))
    numberOfDisplayBins = binCentres.size // binsPerDisplayBin
    usedBins = numberOfDisplayBins * binsPerDisplayBin
    displayEdges = binEdges[:usedBins + 1:binsPerDisplayBin]
    displayCentres = 0.5 * (displayEdges[1:] + displayEdges[:-1])
    displayMeasured = smooth(measuredCounts)[:usedBins].reshape(numberOfDisplayBins, binsPerDisplayBin).sum(axis=1)
    displaySimulated = smooth(simulatedCounts)[:usedBins].reshape(numberOfDisplayBins, binsPerDisplayBin).sum(axis=1)
    keVDisplayBinWidth = binsPerDisplayBin * keVBinWidth

    # LLM (Claude): plotParams style, with every font size scaled by FONT_SCALE
    scaledFonts = {key: FONT_SCALE * plt.rcParams[key] for key in FONT_SIZE_KEYS}
    with plt.rc_context(scaledFonts):
        figure, axes = plt.subplots(2, 1, figsize=(plotParams.FULL_WIDTH, 0.7 * plotParams.FULL_WIDTH))
        regions = [(0.0, keVUpperCutoff + 500.0), target.get("keVZoom", (300.0, 3500.0))]
        typeNames = {code: name for name, code in sim.PEAK_TYPES.items()}
        yMax = 3 * displayMeasured.max()
        for axis, (keVLow, keVHigh) in zip(axes, regions):
            # Histograms: one step per display bin, drawn between the bin edges
            binIndices = np.flatnonzero((displayCentres >= keVLow) & (displayCentres <= keVHigh))
            edgesInRange = displayEdges[binIndices[0]:binIndices[-1] + 2]
            axis.stairs(displayMeasured[binIndices], edgesInRange, lw=0.8,
                        label="measured")
            axis.stairs(displaySimulated[binIndices], edgesInRange, lw=0.8, alpha=0.85, label="simulated")
            for code in np.unique(labels["peakType"]):
                selected = ((labels["peakType"] == code) & (labels["keVEnergy"] >= keVLow)
                            & (labels["keVEnergy"] <= keVHigh))
                axis.vlines(labels["keVEnergy"][selected], 0.5, yMax, colors=f"C{code + 2}",
                            lw=0.6, alpha=0.6, linestyles="dashed", label=typeNames[code])
            axis.set_yscale("log")
            axis.set_xlim(keVLow, keVHigh)
            axis.set_ylim(0.5, yMax)
            axis.set_xlabel("Energy [keV]")
            axis.set_ylabel(f"counts per {keVDisplayBinWidth:g} keV")
        # Short title and the legend above the panels, so the text fits at FULL_WIDTH. The details
        # (file, known peaks, fitted areas, 28Si background shape, no random factors) go in the caption.
        axes[0].set_title(f"{targetLabel(targetKey)}, detector {detector}: measured vs simulated")
        handles, legendLabels = axes[0].get_legend_handles_labels()
        figure.legend(handles, legendLabels, loc="outside upper center", ncol=4)

        FIG_DIR.mkdir(parents=True, exist_ok=True)
        outputPath = FIG_DIR / f"compare_simulation_{targetKey or datasetPath.stem}_detector{detector}.png"
        figure.savefig(outputPath, dpi=300)
    plt.close(figure)
    print(f"  saved {outputPath}")
    result["figurePath"] = outputPath
    return result


def resolveDatasets(dataset):
    """Paths for the dataset argument: a path, a file name in data/measured, or "all".

    LLM usage: Level 4 (Substantial).
    """
    if dataset == "all":
        return sorted(MEASURED_DIR.glob("*.root"))
    path = Path(dataset)
    if not path.exists():
        path = MEASURED_DIR / dataset
    if not path.exists():
        raise FileNotFoundError(f"{dataset} not found (also looked in {MEASURED_DIR})")
    return [path]


def main() -> None:
    """Compare one or all measured datasets with the simulator.

    LLM usage: Level 4 (Substantial).
    """
    argumentParser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argumentParser.add_argument("dataset", nargs="?", default=DEFAULT_DATASET,
                                help="file in data/measured, a path, or 'all' (default: the 28Si run)")
    argumentParser.add_argument("--detector", type=int, default=0, help="measured detector index")
    argumentParser.add_argument("--target", default=None,
                                help=f"target key {list(TARGETS)} (default: read from the file name)")
    argumentParser.add_argument("--peaks", type=float, nargs="+", default=None,
                                help="full-energy peak energies in keV (default: the target's list)")
    argumentParser.add_argument("--no-fixed-peaks", action="store_true",
                                help="leave out the 511 keV and La-138 (1470 keV) peaks")
    argumentParser.add_argument("--upper-cutoff", type=float, default=None,
                                help="keV where the measured spectrum ends (default: per target)")
    argumentParser.add_argument("--background-detector", type=int, default=0,
                                help="28Si detector whose fitted background shape is used")
    argumentParser.add_argument("--histogram", default=None,
                                help=f"histogram name (default: first of {HISTOGRAM_NAMES} in the file)")
    argumentParser.add_argument("--seed", type=int, default=2026)
    argumentParser.add_argument("--display-bin", type=float, default=8.0,
                                help="width (keV) of the histogram bins in the plot; measured bins are summed "
                                     "into these (plot only, the fit uses the original bins)")
    argumentParser.add_argument("--smooth", type=float, default=0.0,
                                help="optional Gaussian smoothing (original bins) before display binning; 0 = none")
    argumentParser.add_argument("--save-dataset", action="store_true",
                                help="simulate every non-empty detector (ignores --detector) and save them as "
                                     "data/datasets/seed<seed>/simulated_<target>.npz, in the same format as "
                                     "the training/validation/test sets")
    argumentParser.add_argument("--no-plot", action="store_true", help="skip the comparison figures")
    args = argumentParser.parse_args()

    for datasetPath in resolveDatasets(args.dataset):
        if not args.save_dataset:
            compareDataset(datasetPath, args.detector, args)
            continue

        # One simulated spectrum per non-empty measured detector, saved as one dataset
        measuredCounts = readMeasuredSpectra(datasetPath, args.histogram)["counts"]
        detectors = np.flatnonzero(measuredCounts.sum(axis=1) > 0)
        results = [compareDataset(datasetPath, int(detector), args) for detector in detectors]
        targetKey = results[0]["targetKey"] or datasetPath.stem
        outputPath = sim.saveSpectraAsDataset(
            [result["spectrum"] for result in results], f"simulated_{targetKey}", results[0]["settings"],
            seedInfo=f"compare_simulation.py, np.random.default_rng([{args.seed}, detector])",
            outputDir=sim.DATASETS_DIR / f"seed{args.seed}",
            extraArrays={"measuredDetector": detectors},
        )
        print(f"\n{targetKey}: {len(detectors)} detectors -> {outputPath}")


if __name__ == "__main__":
    main()
