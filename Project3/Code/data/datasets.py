"""
Loading oscarSimulator datasets, and unpacking visible peak labels
"""

import json
from pathlib import Path
import numpy as np
from config import ALLOWED_PEAK_TYPES, DATASETS_DIR, MIN_SIGNIFICANCE, SIMULATOR_DIR


def loadSimulatedSplit(splitName, datasetsDir=DATASETS_DIR, simulatorDir = SIMULATOR_DIR, maxSpectra=None):
    """
    Load a dataset split written by oscarSimulator/simulate.py.
    
    Parameters
    ----------
    splitName : str
        One of 'training', 'validation', or 'test'.
    datasetsDir : Path
        Directory containing '<splitName>.npz'.
    maxSpectra : int or None
        Optional cap on number of spectra loaded (for fast prototyping).
        
    Returns
    -------
    dataset : dict
        Dictionary matching oscarSimulator/simulate.py keys, plus parsed
        'peaktypes' and 'settings' dicts.
    
    LLM-assisted
    ------------
    Tool: Gemini (November 2026)
    Role: Adjusted function to match oscarSimulator/simulate.py's .npz scheme.
    Modifications: Verified keys against the regenerated .npz files.
    """
    npzPath = Path(datasetsDir) / f"{splitName}.npz"
    if not npzPath.exists():
        raise FileNotFoundError(
            f"Dataset not found at {npzPath}. "
            f"Check seed folder or run `python simulate.py` inside {simulatorDir}."
        )
    with np.load(npzPath, allow_pickle=False) as raw:
        dataset = {key: raw[key] for key in raw.files}
        
    dataset["settings"] = json.loads(str(dataset["settingsJson"]))
    dataset["peakTypes"] = json.loads(str(dataset["peakTypesJson"]))
    
    if maxSpectra is not None and maxSpectra < dataset["counts"].shape[0]:
        skipKeys = {"settingsJson", "peakTypesJson", "seedInfo", "settings", "peakTypes"}
        for key in list(dataset.keys()):
            if key not in skipKeys and isinstance(dataset[key], np.ndarray) and dataset[key].ndim >= 1:
                dataset[key] = dataset[key][:maxSpectra]
    return dataset


def getVisiblePeaks(
    dataset, 
    spectrumIndex, 
    minSignificance=MIN_SIGNIFICANCE,
    allowedPeakTypes=ALLOWED_PEAK_TYPES
):
    """
    Extract valid, visible peak labels for one spectrum from an oscarSimulator
    dataset.
    
    Parameters
    ----------
    allowedPeakTypes : sequence of int or None
        If provided (e.g. (0, 1, 2) to match Dataset/spectrum_loader.py), keep
        only those labelPeakType codes. None keeps all peak types.
    
    Returns
    -------
    dict with arrays: channel, fwhmChannels, significance, peakTypes, keVEnergy, area
    """
    nLabels = int(dataset["numberOfLabels"][spectrumIndex])
    channels = dataset["labelChannel"][spectrumIndex, :nLabels]
    fwhms = dataset["labelFwhmChannels"][spectrumIndex, :nLabels]
    signifs = dataset["labelSignificance"][spectrumIndex, :nLabels]
    peakTypes = dataset["labelPeakType"][spectrumIndex, :nLabels]
    keVEnergies = dataset["labelKeVEnergy"][spectrumIndex, :nLabels]
    areas = dataset["labelArea"][spectrumIndex, :nLabels]
    
    keep = np.isfinite(channels) & (signifs > minSignificance)
    if allowedPeakTypes is not None:
        keep &= np.isin(peakTypes, allowedPeakTypes)
    
    return {
        "channel": channels[keep],
        "fwhmChannels": fwhms[keep],
        "significance": signifs[keep],
        "peakType": peakTypes[keep],
        "keVEnergy": keVEnergies[keep],
        "area": areas[keep]
    }