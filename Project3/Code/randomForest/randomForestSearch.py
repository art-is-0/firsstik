"""
Random Forest trainer and Optuna/MLflow search aligned with the UNet pipeline.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from matplotlib.lines import Line2D

# ---- Resolve paths------------------------------------------------------------
RF_DIR = Path(__file__).resolve().parent    # Project3/Code/randomForest
CODE_DIR = RF_DIR.parent                    # Project3/Code
PROJECT_DIR = CODE_DIR.parent               # Project3
SIMULATOR_DIR = CODE_DIR / "oscarSimulator"

WEIGHTS_PATH = PROJECT_DIR / "Results" / "Weights"
METRICS_PATH = PROJECT_DIR / "Results" / "Metrics"
WEIGHTS_PATH.mkdir(parents=True, exist_ok=True)
METRICS_PATH.mkdir(parents=True, exist_ok=True)

if str(RF_DIR) not in sys.path:
    sys.path.insert(0, str(RF_DIR))
for p in (str(CODE_DIR), str(SIMULATOR_DIR)):
    if p not in sys.path:
        sys.path.append(p)

# Import dataset loader and loss, plus the RF feature / evaluation modules
import Cost
from data.datasets import loadSimulatedSplit, getVisiblePeaks
from data.features import extractChannelFeatures
from models.evaluation import evaluatePeakFinder
from models.peakFinder import ExternalProbaPeakFinder
from models.matching import extractPeaksFromProbabilities, matchPeaks
from spectrum_loader import load_dataset
import plotParams
FULL = plotParams.FULL_WIDTH

# ---- Shared experiment settings ----------------------------------------------
SEED = 2026
LABELS = (0, 1, 2)      # fullEnergy, singleEscape, doubleEscape
SIGNIFICANCE = 7
BETA = 0.5
MAX_TRAIN_SPECTRA = 500 # set None for all 2000 spectra once ready for final run
MAX_VAL_SPECTRA = 200   # Set None for all 500 validation spectra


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


def buildRfTableFromLabels(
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
    Convert (N, 8192) spectra + Gaussian-bump targets into a tabular dataset.
    
    Returns X (float32), ySoft (float32 in [0, 1]), yBinary (int8 in {0, 1}).
    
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
    """
    Compute exact Cost.FBetaLoss(beta=0.5) on (N, 8192) prediced probabilities.
    
    Converts probabilities p in [0, 1] to logits so Cost.FBetaLoss (which
    applies sigmoid) evaluates the exact same formula as MeterUNet.
    """
    fBetaLossFn = Cost.FBetaLoss(beta=beta)
    probsTensor = torch.from_numpy(np.asarray(predProbs, dtype=np.float32)).unsqueeze(1)
    targetTensor = torch.from_numpy(np.asarray(softTargets, dtype=np.float32)).unsqueeze(1)
    logitsTensor = torch.logit(probsTensor.clamp(1e-6, 1.0 - 1e-6))
    with torch.no_grad():
        lossVal = float(fBetaLossFn(logitsTensor, targetTensor).item())
    return lossVal


class RandomForestTrainer:
    """
    Trainer class for scikit-learn Random Forest (regressor or classifier).
    
    Mirrors Trainer.py's interface: `.run()`, `.run_search(trial)`, `_save_weights()`,
    and `_save_train_history()`, saving into the same `Results/Weights/` and
    `Results/Metrics/`.
    
    LLM-assisted
    ------------
    Tool: Gemini (December 2026)
    Role: Built Trainer.py-compatible wrapper for Random Forest so UNet and RF
        share the same evaluation metrics, Optuna/MLflow workflow, and saved
        artifact layout.
    """
    def __init__(
        self,
        model,
        xTrain,
        yTrain,
        valFeaturesList,
        valSoftLabels,
        valRawDataset=None,
        modelMode="regressor",
        saveHyperparams=None,
        probThreshold=0.5
    ):
        self.model = model
        self.xTrain = xTrain
        self.yTrain = yTrain
        self.valFeaturesList = valFeaturesList
        self.valSoftLabels = valSoftLabels
        self.valRawDataset = valRawDataset
        self.modelMode = modelMode
        self.saveHyperparams = dict(saveHyperparams or {})
        self.probThreshold = probThreshold
        self.metrics = {"train": [], "val": []}
        self.fitTimeSeconds_ = np.nan
    
    def predictAllSpectra(self, featuresList):
        """
        Predict (N, 8192) peak score/probability curves for a list of spectrum
        feature matrices.
        """
        nSpectra = len(featuresList)
        nChannels = featuresList[0].shape[0]
        preds = np.empty((nSpectra, nChannels), dtype=np.float32)
        for i, feats in enumerate(featuresList):
            if self.modelMode == "classifier":
                preds[i] = self.model.predict_proba(feats)[:, 1]
            else:
                preds[i] = np.clip(self.model.predict(feats), 0.0, 1.0)
        return preds
    
    def evaluateValidation(self):
        """Compute exact FBetaLoss (1 - soft F0.5) plus peak-level metrics."""
        valPreds = self.predictAllSpectra(self.valFeaturesList)
        FBetaLoss = computeFBetaLoss(valPreds, self.valSoftLabels, beta=BETA)
        
        valMetrics = {
            "mean_F0.5_loss": FBetaLoss,        # lower is better
            "mean_F0.5_soft": 1.0 - FBetaLoss,  # higher is better
            "oob_score": float(getattr(self.model, "oob_score_", np.nan)),
            "fit_time_s": float(self.fitTimeSeconds_)
        }
        
        if self.valRawDataset is not None:
            adapter = ExternalProbaPeakFinder(
                valPreds, name=f"RF-{self.modelMode}", probThreshold=self.probThreshold
            )
            peakRes = evaluatePeakFinder(
                adapter,
                self.valRawDataset,
                minSignificance=float(SIGNIFICANCE),
                allowedPeakTypes=LABELS,
                computeChannelCurves=False
            )
            valMetrics.update({
                "peak_F0.5": float(peakRes["meanFBeta"]),
                "peak_F1": float(peakRes["meanF1"]),
                "peak_precision": float(peakRes["meanPrecision"]),
                "peak_recall": float(peakRes["meanRecall"]),
                "peak_AP": float(peakRes["peakAp"]),
                "precision_at_3": float(peakRes["precisionAt3"]),
                "cal_ready_rate": float(peakRes["calReadyRate"]),
                "maeChannels": float(peakRes["maeChannels"])
            })
        return valMetrics, valPreds
    
    def _saveWeights(self):
        """
        Save trained Rnadom Forest and hyperparams.txt into Project3/Results/Weights/.
        """
        folder = WEIGHTS_PATH / f"RandomForest_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        os.makedirs(folder, exist_ok=True)
        joblib.dump(self.model, folder / "trained_model.joblib", compress=3)
        with open(folder / "hyperparams.txt", "w") as f:
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("-" * 30 + "\n")
            f.write(f"Model: {type(self.model).__name__} ({self.modelMode})\n")
            f.write(f"Labels: {LABELS}, Significance: > {SIGNIFICANCE}\n")
            for k, v in self.saveHyperparams.items():
                f.write(f"{k}: {v}\n")
        return folder
    
    def _saveTrainHistory(self, filename):
        path = METRICS_PATH / filename
        with open(path, "w") as f:
            json.dump(self.metrics, f, indent=2)
        return path
    
    def run(self, save=True, metricsFilename="RandomForest_run.json"):
        """
        Fit the Random Forest once, evaluate on validation, and optionally save
        outputs.
        """
        t0 = time.perf_counter()
        self.model.fit(self.xTrain, self.yTrain)
        self.fitTimeSeconds_ = time.perf_counter() - t0
        
        valMetrics, valPreds = self.evaluateValidation()
        self.metrics["val"].append(valMetrics)
        
        print(
            f"[RF-{self.modelMode}] fit={self.fitTimeSeconds_:.1f}s | "
            f"FBetaLoss={valMetrics['mean_F0.5_loss']:.4f} (soft F0.5={valMetrics['mean_F0.5_soft']:.4f}) | "
            f"peak F0.5={valMetrics.get('peak_F0.5', np.nan):.3f} | "
            f"peak AP={valMetrics.get('peak_AP', np.nan):.3f} | "
            f"P@3={valMetrics.get('precision_at_3', np.nan):.3f}"
        )
        
        if save:
            wFolder = self._saveWeights()
            mPath = self._saveTrainHistory(metricsFilename)
            np.save(wFolder / "val_probs.npy", valPreds)
            print(f"Saved model -> {wFolder}\nSaved metrics -> {mPath}")
        return valMetrics, valPreds
    
    def runSearch(self, trial=None, stepSize=50):
        """
        Grow the forest in chunks of `stepSize` tree and log its live metrics
        to MLflow.
        """
        import mlflow
        import optuna
        
        targetTrees = self.model.n_estimators
        steps = list(range(stepSize, targetTrees, stepSize)) + [targetTrees]
        valMetrics = {}
        
        for nTrees in steps:
            self.model.set_params(n_estimators=nTrees)
            t0 = time.perf_counter()
            self.model.fit(self.xTrain, self.yTrain)
            self.fitTimeSeconds_ = time.perf_counter() - t0
            
            valMetrics, _ = self.evaluateValidation()
            mlflow.log_metrics(
                {k: v for k, v in valMetrics.items() if np.isfinite(v)},
                step=nTrees
            )
            if trial is not None:
                trial.report(valMetrics["peak_AP"], step=nTrees)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        return valMetrics


def prepareSharedData():
    """
    Load exact DataLoaders + raw validation dataset and precompute RF features 
    once.
    """
    print(f"Loading spectrum_loader_copy with labels={LABELS}, significance>{SIGNIFICANCE}...")
    trainLoader, valLoader, _ = load_dataset(LABELS, SIGNIFICANCE)
    trainCounts, trainSoftLabels = extractArrays(trainLoader, maxSpectra=MAX_TRAIN_SPECTRA)
    valCounts, valSoftLabels = extractArrays(valLoader, maxSpectra=MAX_VAL_SPECTRA)
    valRawDataset = loadSimulatedSplit("validation", maxSpectra=MAX_VAL_SPECTRA)
    
    rng = np.random.default_rng(SEED)
    t0 = time.perf_counter()
    xTrain, yTrainSoft, yTrainBin = buildRfTableFromLabels(trainCounts, trainSoftLabels, rng)
    valFeaturesList = [extractChannelFeatures(c) for c in valCounts]
    print(
        f"Prepared features in {time.perf_counter() - t0:.1f}s |"
        f"xTrain={xTrain.shape}, posRate={100 * yTrainBin.mean():.1f}%, valSpectra={len(valFeaturesList)}"
    )
    return xTrain, yTrainSoft, yTrainBin, valFeaturesList, valSoftLabels, valRawDataset


def runOptunaSearch(nTrials=25, modelMode="regressor"):
    """Optuna + MLflow hyperparameter search mirroring Search.py."""
    import mlflow
    import optuna
    
    xTrain, yTrainSoft, yTrainBin, valFeaturesList, valSoftLabels, valRawDataset = prepareSharedData()
    yTrain = yTrainSoft if modelMode == "regressor" else yTrainBin
    
    mlflow.set_experiment(f"gamma-peaks-rf-{modelMode}")
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        study_name=f"rf_{modelMode}_sig{SIGNIFICANCE}_ap",
        storage=f"sqlite:///{RF_DIR / 'rf_optuna.db'}",
        load_if_exists=True
    )
    
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_categorical("n_estimators", [100, 150, 200]),
            "max_depth": trial.suggest_categorical("max_depth", [6, 10, 14, 18, None]),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.35, 0.6, 0.8, 1.0]),
            "min_samples_leaf": trial.suggest_categorical("min_samples_leaf", [2, 5, 10])
        }
        with mlflow.start_run(nested=True, run_name=f"rf_trial_{trial.number}"):
            mlflow.log_params(params)
            rfCls = RandomForestRegressor if modelMode == "regressor" else RandomForestClassifier
            model = rfCls(**params, oob_score=True, warm_start=True, n_jobs=-1, random_state=SEED)
            trainer = RandomForestTrainer(
                model, xTrain, yTrain, valFeaturesList, valSoftLabels,
                valRawDataset=valRawDataset, modelMode=modelMode,
                saveHyperparams=params
            )
            valMetrics = trainer.runSearch(trial)
            return valMetrics["peak_AP"]
    
    with mlflow.start_run(run_name=f"optimize_rf_{modelMode}"):
        study.optimize(objective, n_trials=nTrials)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_peak_AP", study.best_value)
        print(f"\nBest trial -> FBetaLoss={study.best_value:.4f} | params={study.best_params}")


def plotSpectrumComparison(
    counts,
    modelPredictions,
    rawDataset,
    spectrumIndex=0,
    savePath=None,
    singleCol=False,
    showDeltas=True,
    printTable=False
):
    """
    Spectrum comparison plotter.
    
    - When `len(modelPredictions) == 1`: top spectrum shows color-coded
      TP / FN / FP guides.
    - When `len(modelPredictions) > 1`: top spectrum shows target true peaks.
    
    Parameters
    ----------
    modelPredictions : list of (label, predProbs, probThreshold) tuples
    
    LLM-assisted
    ------------
    Tool: Gemini (December 2026)
    Role: Unified single- and multi-model spectrum comparison plot functions.
    Modifications: Adjusted to make it work for scipy.find_peaks as well.
    """
    vis = getVisiblePeaks(
        rawDataset, spectrumIndex,
        minSignificance=float(SIGNIFICANCE),
        allowedPeakTypes=LABELS
    )
    nModels = len(modelPredictions)
    isSingle = (nModels == 1)
    
    width = plotParams.COL_WIDTH if singleCol else plotParams.FULL_WIDTH
    height = (3.2 if singleCol else 4.4) if isSingle else (2.3 + 2.1 * nModels)
    fig, axes = plt.subplots(
        1 + nModels, 1,
        figsize=(width, height),
        sharex=True,
        gridspec_kw={"height_ratios": [1.05] + [1.0] * nModels} if not singleCol else None
    )
    
    # Top panel: shared spectrum + target true peaks
    axTop = axes[0]
    axTop.plot(counts, "k", lw=0.4 if singleCol else 0.7)
    axTop.set_yscale("log")
    axTop.set_ylabel("Counts")
    axTop.grid(False)
    
    if not isSingle:
        for ch in vis["channel"]:
            axTop.axvline(ch, color="mediumseagreen", alpha=0.25, lw=0.9)
        axTop.set_title(
            f"Spectrum #{spectrumIndex} - {vis['channel'].size} target peaks "
            f"(labels={LABELS}, significance > {SIGNIFICANCE})"
        )
    
    # Bottom panel(s): one per model / hyperparameter 
    for ax, item in zip(axes[1:], modelPredictions):
        label, predProbs, thr = item[:3]
        if len(item) == 4 and item[3] is not None:
            predCh = np.asarray(item[3], dtype=float)
        else:
            predCh, _ = extractPeaksFromProbabilities(predProbs, probThreshold=thr)
        match = matchPeaks(predCh, vis["channel"], vis["fwhmChannels"])
        
        matchedPred = set(match["matchedPredIdx"].tolist())
        matchedTrue = set(match["matchedTrueIdx"].tolist())
        tpCh = vis["channel"][sorted(matchedTrue)]
        fpCh = predCh[[j for j in range(predCh.size) if j not in matchedPred]]
        fnCh = vis["channel"][[j for j in range(vis["channel"].size) if j not in matchedTrue]]
        
        # Single-model mode: color-coded TP / FN / FP guides up into top spectrum
        if isSingle:
            for ch in tpCh:
                axTop.axvline(ch, color="mediumseagreen", alpha=0.3, lw=0.9)
            for ch in fnCh:
                axTop.axvline(ch, color="darkorange", ls=":", alpha=0.45, lw=1.0)
            for ch in fpCh:
                axTop.axvline(ch, color="crimson", ls="--", alpha=0.45, lw=1.0)
        
        ax.plot(predProbs, color="steelblue", lw=0.7 if singleCol else 1.1, label=label if isSingle else None, zorder=2)
        ax.axhline(thr, color="0.5", ls=":", lw=0.8, label=f"Thr={thr:.2f}" if isSingle else None)
        
        if tpCh.size > 0:
            ax.vlines(tpCh, 0.0, 1.0, colors="mediumseagreen", alpha=0.6, lw=0.6 if singleCol else 1.1,
                      label=f"TP ({tpCh.size})", zorder=1)
        if fnCh.size > 0:
            ax.vlines(fnCh, 0.0, 1.0, colors="darkorange", ls="--", alpha=0.85, lw=0.9 if singleCol else 1.2,
                      label=f"FN ({fnCh.size})", zorder=3)
            ax.scatter(fnCh, np.full(fnCh.size, 1.02), marker="v", s=22,
                       color="darkorange", edgecolor="none", zorder=5)
        if fpCh.size > 0:
            ax.vlines(fpCh, 0.0, 1.0, colors="crimson", ls="--", alpha=0.85, lw=0.9 if singleCol else 1.2,
                      label=f"FP ({fpCh.size})", zorder=4)
            ax.scatter(fpCh, np.full(fpCh.size, 1.02), marker="x", s=25, lw=1.2,
                       color="crimson", zorder=6)
        
        # ∆ labels across 4 heights
        pairs = sorted(
            zip(match["matchedTrueIdx"], match["matchedPredIdx"], match["positionErrors"]),
            key=lambda item: vis["channel"][item[0]]
        )
        if printTable:
            print(f"\n[{label}] Spectrum #{spectrumIndex} - Matched ({len(pairs)}/{vis['channel'].size}), "
                  f"FP={fpCh.size}, FN={fnCh.size}:")
            print(f"{'True ch':>9s} | {'Pred ch':>9s} | {'∆ (ch)':>8s} | {'|∆|/FWHM':>8s}")
            print("-" * 44)
            for tIdx, pIdx, err in pairs:
                tCh, pCh, fwhm = vis["channel"][tIdx], predCh[pIdx], vis["fwhmChannels"][tIdx]
                print(f"{tCh:9.2f} | {pCh:9.2f} | {err:+8.2f} | {abs(err) / fwhm:8.3f}")
        
        if showDeltas:
            yLevels = [1.04, 1.11, 1.18, 1.25]
            minDx = 440.0
            lastX = [-1e9] * len(yLevels)
            for tIdx, _, err in pairs:
                xCh = float(vis["channel"][tIdx])
                chosen = next((k for k, lx in enumerate(lastX) if xCh - lx >= minDx), int(np.argmin(lastX)))
                xText = max(xCh, lastX[chosen] + minDx)
                lastX[chosen] = xText
                ax.text(xText, yLevels[chosen], f"{err:+.1f}", ha="center", va="bottom",
                        fontsize=6.5, color="darkgreen")
        
        mae = float(np.mean(np.abs(match["positionErrors"]))) if match["positionErrors"].size > 0 else np.nan
        if isSingle:
            axTop.text(
                0.98, 0.92, f"Spectrum #{spectrumIndex}",
                transform=axTop.transAxes, ha="right", va="top",
                fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.75", alpha=0.85)
            )
            ax.legend(
                loc="lower center", bbox_to_anchor=(0.5, 1.01),
                ncol=5, fontsize=6.5 if singleCol else 8,
                columnspacing=0.7, handlelength=1.1, frameon=False
            )
        else:
            ax.set_title(
                f"{label} (thr={thr:.2f})  |  TP={match['tp']}, FP={match['fp']}, FN={match['fn']}  |  MAE = {mae:.2f} ch",
                loc="left", fontsize=8
            )
            
        ax.set_ylim(-0.04, 1.36 if showDeltas else 1.14)
        ax.set_ylabel("P(peak)")
        ax.grid(False)
    axes[-1].set_xlabel("Channel")
    
    if not isSingle:
        legendHandles = [
            Line2D([0], [0], color="steelblue", lw=1.2, label="P(peak)"),
            Line2D([0], [0], color="0.5", ls=":", lw=0.9, label="Threshold"),
            Line2D([0], [0], color="mediumseagreen", lw=1.2, label="TP"),
            Line2D([0], [0], color="darkorange", ls="--", marker="v", ms=4, lw=1.2, label="FN"),
            Line2D([0], [0], color="crimson", ls="--", marker="x", ms=5, lw=1.2, label="FP"),
        ]
        fig.legend(handles=legendHandles, loc="outside lower center",
                ncol=5, frameon=False, fontsize=8)
    
    if savePath is not None:
        fig.savefig(savePath, bbox_inches="tight")
        print(f"Saved comparison plot -> {savePath}")
    plt.show()


def plotSpectrumPrediction(
    counts, predProbs, valRawDataset, spectrumIndex=0, probThreshold=0.5,
    modelLabel="RF prediction", savePath=None, **kwargs
):
    """Single-model wrapper around plotSpectrumComparison."""
    return plotSpectrumComparison(
        counts, [(modelLabel, predProbs, probThreshold)], valRawDataset,
        spectrumIndex=spectrumIndex, savePath=savePath,
        printTable=kwargs.pop("printTable", True), **kwargs
    )


def main():
    parser = argparse.ArgumentParser(description="Random Forest trainer & Optuna search")
    parser.add_argument("--mode", choices=["single", "search"], default="single")
    parser.add_argument("--rf-type", choices=["regressor", "classifier"], default="regressor")
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()
    
    if args.mode == "search":
        runOptunaSearch(nTrials=args.trials, modelMode=args.rf_type)
    else:
        xTrain, yTrainSoft, yTrainBin, valFeaturesList, valSoftLabels, valRawDataset = prepareSharedData()
        yTrain = yTrainSoft if args.rf_type == "regressor" else yTrainBin
        params = {"n_estimators": 150, "max_depth": None, "max_features": 0.6, "min_samples_leaf": 5}
        rfCls = RandomForestRegressor if args.rf_type == "regressor" else RandomForestClassifier
        model = rfCls(**params, oob_score=True, n_jobs=-1, random_state=SEED)
        trainer = RandomForestTrainer(
            model, xTrain, yTrain, valFeaturesList, valSoftLabels,
            valRawDataset=valRawDataset, modelMode=args.rf_type,
            saveHyperparams=params, probThreshold=0.60
        )
        valMetrics, valPreds = trainer.run(
            save=True, metricsFilename=f"RandomForest_{args.rf_type}_sig{SIGNIFICANCE}.json"
        )
        plotSpectrumPrediction(
            valRawDataset["counts"][0],
            valPreds[0],
            valRawDataset,
            spectrumIndex=0,
            probThreshold=0.60,
            savePath=PROJECT_DIR / "Figures" / "randomForest" / f"RF_{args.rf_type}_example0.png"
        )


if __name__ == "__main__":
    main()