"""
Random Forest trainer and Optuna/MLflow search aligned with the shared
Project3/Code/generalized pipeline.

Usage
-----
    python randomForestSearch.py --mode single
    python randomForestSearch.py --mode search --trials 25

LLM-assisted
------------
Tool: Gemini (December 2026)
Role: Refactored RF trainer & Optuna/MLflow search to reuse shared
generalized/{config, plotting, tabularUtils, data, models}.
"""
# ==============================================================================
#   Imports & Paths
# ==============================================================================

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

# ==============================================================================

# Resolve paths
RF_DIR = Path(__file__).resolve().parent    # Project3/Code/randomForest
GEN_DIR = RF_DIR.parent
CODE_DIR = GEN_DIR.parent
SIMULATOR_DIR = CODE_DIR / "oscarSimulator"

if str(GEN_DIR) not in sys.path:
    sys.path.insert(0, str(GEN_DIR))
for p in (str(CODE_DIR), str(SIMULATOR_DIR)):
    if p not in sys.path:
        sys.path.append(p)

from config import BETA, FIGURES_DIR, LABELS, METRICS_DIR, SEED, SIGNIFICANCE, WEIGHTS_DIR
from data.datasets import loadSimulatedSplit
from data.features import extractChannelFeatures
from models.evaluation import evaluatePeakFinder
from models.peakFinder import ExternalProbaPeakFinder
from plotting import plotSpectrumComparison
from spectrum_loader import load_dataset
from tabularUtils import buildTabularDataset, computeFBetaLoss, extractArrays

# ==============================================================================

# Experiment settings
MAX_TRAIN_SPECTRA = 500 # Set None for all 2000 spectra for final single run
MAX_VAL_SPECTRA = 200   # Set None for all 500 validation spectra
RF_FIGURES_DIR = FIGURES_DIR / "randomForest"
RF_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================

class RandomForestTrainer:
    """
    Trainer class for scikit-learn Random Forest (regressor or classifier).
    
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
        probThreshold=0.65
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