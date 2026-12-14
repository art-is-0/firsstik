# randomForest

Random-forest peak finding in simulated OSCAR LaBr₃ spectra. For every channel of a spectrum the
model predicts a score between 0 and 1 for "a peak is centred here", and peaks are read off that
score curve.

Since the restructure, this folder only holds the **random-forest-specific** scripts. Everything
the models share (settings, features, peak extraction, matching, metrics, plotting) lives one level
up in `Code/`, so all models (scipy `find_peaks`, logistic regression, random forest, U-Net) are
scored with the same code. See `../README.md` for the overview of the shared files.

The data come from `../oscarSimulator` (simulated spectra with exact peak labels; see its README).
Results go to the repo-level `Results/` and `Figures/` folders (paths in `../config.py`).

## How the pieces fit together

```
oscarSimulator/data/datasets/seed2026/{training,validation,test}.npz
        │
        │  ../spectrum_loader.py: load_dataset(LABELS, SIGNIFICANCE)
        │  -> counts + soft targets (a Gaussian bump around every kept peak)
        │  ../tabularUtils.py: extractArrays -> plain (spectra, 8192) arrays
        ▼
../data/features.py: extractChannelFeatures(counts)     one row of 36 features per channel
        │
        ▼
../tabularUtils.py: buildTabularDataset(...)            sample channels into a training table
        │   (peak tops, peak flanks, "hard" negatives that look like peaks, random background)
        ▼
RandomForestRegressor fitted on the soft targets         randomForestSearch.py
        │   (search: Optuna + MLflow, results in rf_optuna.db)
        ▼
predicted score per channel ─► ../models/matching.py: extractPeaksFromProbabilities
        │                         (threshold + find_peaks + sub-channel centroid)
        ▼
../models/matching.py: matchPeaks      one-to-one match with true peaks, tolerance 0.5 x FWHM
        │
        ▼
../models/evaluation.py: evaluatePeakFinder   precision, recall, F0.5, peak AP, P@3, MAE, ...
```

**Order of use:**

1. `python randomForestSearch.py --mode search --trials N`: hyperparameter search, stored in
   `rf_optuna.db` (study `rf_regressor_sig7_ap`, maximising validation peak AP).
2. `rfParameterSearch.ipynb`: analyses the search, retrains the three best settings on the full
   data, tunes the probability threshold on validation, compares them, and saves the winner to
   `Results/randomForest/rf_winner_trNone.joblib`.
3. `python evaluateFinalRf.py --split validation --threshold <tuned>`; the test split only once,
   when everything is frozen (see `../README.md`).

## Files in this folder

| File | What it does |
|---|---|
| `randomForestSearch.py` | `RandomForestTrainer`: fits a forest on the training table and scores it on validation with the shared metrics. `run()` fits once and saves the model and `hyperparams.txt` to `Results/Weights/RandomForest_<date_time>/`; `runSearch(trial)` grows the forest in steps of 50 trees and reports peak AP to Optuna (so bad trials are stopped early) and to MLflow. `prepareSharedData()` loads the data and computes features once; `runOptunaSearch()` runs the search. Command line: `--mode single` or `--mode search`, `--rf-type regressor` (default) or `classifier`, `--trials N`. `MAX_TRAIN_SPECTRA = 500` and `MAX_VAL_SPECTRA = 200` at the top limit the data for speed. |
| `rf_optuna.db` | The Optuna study (SQLite). Open with `optuna.load_study(study_name="rf_regressor_sig7_ap", storage="sqlite:///rf_optuna.db")`. |
| `rfParameterSearch.ipynb` | Analysis of the search: hyperparameter landscape, top-3 finalists retrained (`COMPARE_TRAIN_SPECTRA = None` means all 2000), threshold sweep and comparison table, permutation feature importances, example spectra. Results are cached in `Results/randomForest/`; set `FORCE_RERUN = True` to retrain. Figures go to `Figures/randomForest/`. |
| `evaluateFinalRf.py` | Loads the final forest, predicts with `../tabularUtils.py: predictTabularSplit`, and scores a split with `../evaluateModel.py: evaluateSavedProbs`. `--real-file` instead plots predictions for measured spectra stored as `.npy`/`.npz`. |

## Shared code it uses (in `Code/`)

| File | Used for |
|---|---|
| `config.py` | `SEED = 2026`, `LABELS = (0, 1, 2)`, `SIGNIFICANCE = 7`, `BETA = 0.5`, and all paths (`RESULTS_DIR`, `WEIGHTS_DIR`, `METRICS_DIR`, `FIGURES_DIR`, `DATASETS_DIR`). The label settings are now defined only here, for all models. |
| `spectrum_loader.py` | `load_dataset`: dataloaders with soft Gaussian targets |
| `tabularUtils.py` | `extractArrays`, `buildTabularDataset` (training table), `computeFBetaLoss`, `predictTabularSplit` |
| `data/datasets.py`, `data/features.py` | loading splits with their labels (`loadSimulatedSplit`, `getVisiblePeaks`); the 36 channel features (`extractChannelFeatures`, `getFeatureNames`) |
| `models/` | `matching.py`, `peakFinder.py` (`ExternalProbaPeakFinder`, `ScipyFindPeaksBaseline`), `evaluation.py` |
| `evaluateModel.py`, `plotting.py`, `plotParams.py` | threshold sweep and evaluation, spectrum plots, figure sizes |

Packages: `scikit-learn`, `numpy`, `scipy`, `matplotlib`, `seaborn`, `pandas`, `joblib`,
`optuna`, `mlflow` (search only). Large files (`*.joblib`, `*.npy`) are git-ignored, so on a fresh
clone the notebook has to retrain (slow with the full data).

## Notes and things to check

Found by reading the code after the restructure; I have not run the search or the notebook.

1. **`randomForestSearch.py` cannot prepare its data as it is.** `prepareSharedData()` calls
   `buildRfTableFromLabels`, which no longer exists anywhere. It is probably meant to be
   `buildTabularDataset` from `tabularUtils.py` (imported but unused, and it returns the same three
   arrays). Both `--mode single` and `--mode search` stop there.
2. **`--mode single` has two more broken names.** `_saveWeights` and `_saveTrainHistory` use
   `WEIGHTS_PATH` and `METRICS_PATH`, but `config.py` now calls them `WEIGHTS_DIR` and
   `METRICS_DIR`. The last step calls `plotSpectrumPrediction`, which exists in `../plotting.py`
   but is not imported (only `plotSpectrumComparison` is).
3. **`evaluateFinalRf.py` may load the wrong model.** It looks for the winner at
   `Results/rf_winner_trNone.joblib`, but the notebook saves it to
   `Results/randomForest/rf_winner_trNone.joblib`. If the first file is missing, it falls back to
   the newest `Results/Weights/RandomForest_*` run, which is not necessarily the winner. It prints
   which file it loaded, so check that line.
4. **Measured spectra.** `--real-file` wants an array of counts with 8192 channels per spectrum,
   not a `.root` file. The calibrated measured spectra (2 keV/channel for 27Al and 106Pd) can be
   used directly after cutting to the first 8192 bins, since 2 keV/channel is inside the gain range
   the models were trained on (1.0–2.5 keV/channel). `SpectrumFits.forModels()` in
   `../dataProcessing/spectrum_labeler.py` does that cut; it returns shape `(n, 1, 8192)` for the
   U-Net, so use `counts[:, 0, :]` for the forest.
5. **The model is a regressor, not a classifier** (unless `--rf-type classifier`). Names like
   "probability" are used loosely: the output is the regressor's prediction clipped to [0, 1].
6. **Feature scales and the SNIP window are fixed in channels**, so they are tied to the training
   gain range, like the note above.
7. **Leftover folders.** `randomForest/data/` and `randomForest/models/` only contain
   `__pycache__` from before the move. They are not tracked by git and can be deleted.
8. Some docstrings still mention the removed `generalized/` folder.

LLM use in this folder's code is declared in the files themselves (Gemini). This README was written
by Claude for a reader who did not write the code (see `../UsesOfGenerativeAIHannah.md`).
