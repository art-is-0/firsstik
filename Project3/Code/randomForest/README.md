# randomForest

Random-forest peak finding in simulated OSCAR LaBr₃ spectra. For every channel of a spectrum the
model predicts a score between 0 and 1 for "a peak is centred here". Peaks are then read off that
score curve. The same evaluation code is also used for the 1D U-Net (via saved probabilities) and
for a classical `scipy.signal.find_peaks` baseline, so all models are compared on the same metrics.

The data come from `../oscarSimulator` (simulated spectra with exact peak labels; see its README).

## How the pieces fit together

```
oscarSimulator/data/datasets/seed2026/{training,validation,test}.npz
        │
        │  ../spectrum_loader.py: load_dataset(labels=(0,1,2), significance=7)
        │  -> counts + soft targets (a Gaussian bump around every kept peak)
        ▼
data/features.py: extractChannelFeatures(counts)       one feature row per channel
        │
        ▼
randomForestSearch.py: buildRfTableFromLabels(...)      sample channels into a training table
        │   (peak tops, peak flanks, "hard" negatives that look like peaks, random background)
        ▼
RandomForestRegressor fitted on the soft targets        (search: Optuna + MLflow, rf_optuna.db)
        │
        ▼
predicted score per channel ─► models/matching.py: extractPeaksFromProbabilities
        │                         (threshold + find_peaks + sub-channel centroid)
        ▼
models/matching.py: matchPeaks      one-to-one match with true peaks, tolerance 0.5 x FWHM
        │
        ▼
models/evaluation.py: evaluatePeakFinder   precision, recall, F1, F0.5, peak AP, P@3, ...
```

Order of use:
1. `python randomForestSearch.py --mode search --trials N`: hyperparameter search, stored in
   `rf_optuna.db`.
2. `rfParameterSearch.ipynb`: reads the study, plots the search, retrains the top 3, chooses the
   probability threshold on validation, saves the winner, and makes the comparison and
   feature-importance figures.
3. `python evaluateFinalRf.py ...`: final evaluation of the saved winner on validation, the
   held-out test set (once), or real spectra.

## Files

### Settings and helpers

| File | What it does |
|---|---|
| `config.py` | Seed (2026), dataset folder (`oscarSimulator/data/datasets/seed2026/`), output folders (`Project3/Results/randomForest`, `Project3/Results/Metrics`, `Project3/Figures/randomForest`, created on import), and defaults `MIN_SIGNIFICANCE = 3.0`, `ALLOWED_PEAK_TYPES = None`, `FBETA = 0.5`. Also puts `oscarSimulator` on `sys.path`. |
| `plotParams.py` | Matplotlib style for report figures (`COL_WIDTH`, `FULL_WIDTH`, fonts, colours). Importing it changes `rcParams`. |
| `utils.py` | Helpers carried over from Project 2: `cachedArrays` (compute once, then load from `.npz`), `bestCell` (best point in a grid search), `heatmapMarks` (outline cells on a heatmap). |

### `data/`: inputs and targets

| File | What it does |
|---|---|
| `data/datasets.py` | `loadSimulatedSplit(splitName, maxSpectra=None)` loads one `.npz` split from the simulator. `getVisiblePeaks(dataset, i)` returns the labels of spectrum `i` that pass the significance and peak-type cuts. |
| `data/features.py` | `extractChannelFeatures(counts)`: the features per channel, 36 columns, named by `getFeatureNames()`. SNIP background, log-residual and local z-score, then at 5 smoothing scales (2–32 channels) a smoothed residual, its first and second derivatives, and left/right "shoulder" comparisons that separate symmetric peaks from Compton edges. The channel number is deliberately **not** a feature, so the model does not depend on the gain. `buildChannelTargets(...)` makes hard 0/1 targets with an "ignore" mask on peak flanks; it is used by the verification tests, not by the current training (which uses the soft targets from `spectrum_loader.py`). |

### `models/`: turning scores into peaks, and scoring them

| File | What it does |
|---|---|
| `models/peakFinder.py` | Three interchangeable "peak finders" with the same methods (`predictChannelProba`, `predictPeaks`, `complexitySummary`): `PeakFinderPipeline` wraps any scikit-learn classifier; `ExternalProbaPeakFinder` wraps an array of already computed scores (how the RF regressor and the U-Net are evaluated); `ScipyFindPeaksBaseline` is the non-learned baseline (SNIP + z-score + `find_peaks`). |
| `models/matching.py` | `extractPeaksFromProbabilities`: smooth the score curve, keep maxima above `probThreshold` that are at least `minDistanceChannels` apart, and centroid each one to a fractional channel. `matchPeaks`: one-to-one matching of predicted to true peaks, closest pairs first, within `max(2 channels, 0.5 x FWHM)`; returns TP, FP, FN and position errors. |
| `models/evaluation.py` | `fBetaScore`; `evaluatePeakFinder(model, dataset, ...)`, the main evaluation: peak-level precision, recall, F1 and F0.5 with ±1 SE, peak-level PR curve and AP, precision@3 and @5, "calibration readiness" (fraction of spectra with ≥ 3 correct peaks), position error, and optionally per-channel confusion matrix, ROC/AUC, PR/AP and gains curves. `saveEvaluationSummary` writes the scalar results to JSON. `evaluateOnRealSpectrum` runs a model on one measured spectrum and, if hand labels are given, matches against them. |
| `models/verification.py` | `runVerificationTests()`: seven known-answer tests (matcher edge cases, target builder, centroiding, features on an all-zero spectrum, F_beta). Run these before trusting any result. |

### Training, search and final evaluation

| File | What it does |
|---|---|
| `randomForestSearch.py` | The training script. Uses its **own** settings: `LABELS = (0, 1, 2)` (full-energy, single- and double-escape peaks), `SIGNIFICANCE = 7`, and by default only 500 training / 200 validation spectra (`MAX_TRAIN_SPECTRA`, `MAX_VAL_SPECTRA`). `buildRfTableFromLabels` samples channels into a training table. `RandomForestTrainer` fits a regressor (or classifier), evaluates on validation (soft F0.5 loss via `../Cost.py`, plus peak metrics) and saves to `Project3/Results/Weights/RandomForest_<time>/` and `Results/Metrics/`. `runOptunaSearch` tunes `n_estimators`, `max_depth`, `max_features`, `min_samples_leaf` to maximise validation **peak AP**, growing each forest in steps of 50 trees so bad trials are stopped early. `plotSpectrumComparison` draws a spectrum with true and predicted peaks for one or more models. Run with `--mode single` (one fit with fixed parameters) or `--mode search --trials N`, and `--rf-type regressor|classifier`. |
| `rf_optuna.db` | The Optuna study (SQLite) written by the search; study name `rf_regressor_sig7_ap`. |
| `rf_ap_trials.csv` | The trials of that study exported as a table (number, peak AP, parameters, time). |
| `rfParameterSearch.ipynb` | Analysis of the search: heatmap of best peak AP over `max_depth` × `max_features`; retrains the top 3 parameter sets on the full training set, sweeps the probability threshold on validation (maximum F0.5), compares with `find_peaks` (PR curves); saves the winner and runner-up to `Results/randomForest/rf_winner_trNone.joblib` / `rf_runnerup_trNone.joblib`; feature importance (impurity and permutation); example spectra. Results are cached; set `FORCE_RERUN = True` to retrain. |
| `evaluateFinalRf.py` | Loads the winner (`rf_winner_trNone.joblib`, otherwise the newest `Results/Weights/RandomForest_*`) and evaluates it against `find_peaks`: `--split validation` (with `--threshold`; if the threshold is None it is chosen by maximum F0.5), `--split test` for the single held-out test run, or `--real-file spectrum.npy` for a measured spectrum. Predictions are cached in `Results/randomForest/rf_<split>_probs.npy`; figures go to `Figures/randomForest/`. |
| `randomForestPeakFinder.ipynb` | Earlier notebook (intro text, imports, verification tests, loading data). See the notes below. |

## Dependencies outside this folder

- `../spectrum_loader.py` (`load_dataset`): the shared loader that builds the soft Gaussian targets,
  also used by the U-Net. The random forest is trained on these targets.
- `../Cost.py` (`FBetaLoss`): the same F0.5 loss as the U-Net, so validation losses are comparable.
  Needs PyTorch.
- `../oscarSimulator/background_estimation.py` (`snipBackground`) for the features and the baseline.
- Python packages beyond the simulator's: scikit-learn, joblib, optuna, mlflow, torch, pandas, seaborn.

## Notes and things to check

- **Two sets of label settings.** `config.py` has `MIN_SIGNIFICANCE = 3.0` and all peak types,
  while `randomForestSearch.py` (and therefore the search, the notebook comparison and
  `evaluateFinalRf.py`) uses significance > 7 and peak types (0, 1, 2). Functions that fall back on
  the `config.py` defaults (`getVisiblePeaks`, `buildChannelTargets`, `evaluatePeakFinder` when
  called without arguments) use the looser cut. `config.py` itself says this must be aligned
  before the final test run.
- **`randomForestPeakFinder.ipynb` looks outdated.** It imports `buildTrainingTable` and
  `precomputeFeatureList` from `data/features.py`, which no longer exist there, so its import cell
  fails. The current workflow is `randomForestSearch.py` + `rfParameterSearch.ipynb` +
  `evaluateFinalRf.py`.
- **Regressor, not classifier.** Despite the "probability" names, the default model is a
  `RandomForestRegressor` trained on the soft targets; its output is clipped to [0, 1] and treated
  as a probability.
- **Fixed windows in channels.** The SNIP half-window (35 channels) and the feature scales (2–32
  channels) are in channels, so they assume the simulator's binning (about 1–2.5 keV per channel).
  Real spectra with a different binning need checking (the docstring of `extractChannelFeatures`
  says so too).
- **LLM use** is declared in the docstrings (Gemini, November–December 2026).
