<div style="background-color:#F0DAE2; color:#823C55; border-radius:12px; padding:16px; width:90%;">

## FYS-STK4155 **Project 3 — Code**

The legendary ponies: Artis Birze, Hannah Westgaard & Maia Hermione Oppedal Starr
</div>

Shared training, evaluation, and plotting code for automated gamma-ray peak finding in OSCAR LaBr₃(Ce) spectra. All four models — `scipy.signal.find_peaks` (classical baseline), Logistic Regression, Random Forest, and 1D U-Net — are trained and compared on the same simulated datasets (`seed2026`), target rules (`LABELS = (0, 1, 2)`, `SIGNIFICANCE > 7`), and peak-level metrics.

*(During integration, these shared files live in `Code/generalized/` before being promoted directly into `Code/`.)*

---

### Structure

| Folder | File | Description |
| --- | --- | --- |
| `Code` | `config.py` | Shared paths, seed (`2026`), target settings (`LABELS`, `SIGNIFICANCE`, `FBETA = 0.5`) |
| -- | `plotParams.py` | Matplotlib styling matching our LaTeX column/page widths |
| -- | `spectrum_loader.py` | Shared DataLoader building `(counts, softGaussianTarget, weight)` from `seed2026/*.npz` |
| -- | `Cost.py` | Shared soft $F_\beta$ and BCE losses |
| -- | `tabularUtils.py` | Shared tabular prep (`extractArrays`, `buildTabularDataset`, `computeFBetaLoss`, `predictTabularSplit`) |
| -- | `evaluateModel.py` | Model-agnostic threshold sweep, validation/test evaluation, and real OSCAR plotting |
| -- | `plotting.py` | Unified single- and multi-model `plotSpectrumComparison` (+ `plotSpectrumPrediction` alias) |
| -- | `logisticRegression.py` | L2-regularized Logistic Regression baseline ($C$ sweep, threshold tuning, weight plot) |
| -- | `compareModels.ipynb` | Main comparison hub: 4-model metrics table, Peak PR/ROC curves, stacked spectra, real data |
| `Code/data` | `datasets.py` | Loads `seed2026/*.npz` splits and unpacks visible peak labels |
| -- | `features.py` | 36 gain-invariant physics features per channel (SNIP, multi-scale derivatives, shoulders) |
| `Code/models` | `matching.py` | Peak extraction (`extractPeaksFromProbabilities`) and 1-to-1 FWHM matching (`matchPeaks`) |
| -- | `peakFinder.py` | Shared wrappers: `PeakFinderPipeline`, `ExternalProbaPeakFinder`, `ScipyFindPeaksBaseline` |
| -- | `evaluation.py` | Shared metrics (`evaluatePeakFinder`, $F_{0.5}$, $F_1$, Peak AP, P@3, Cal≥3, MAE, ROC/AUC) & JSON export |
| -- | `verification.py` | 7 known-answer unit tests (`runVerificationTests()`) |
| `Code/randomForest` | `randomForestSearch.py`, `rfParameterSearch.ipynb`, `evaluateFinalRf.py` | RF Optuna/MLflow search, 180-trial analysis, feature importances, and final evaluation |
| `Code/uNet` | `UNet.py`, `Trainer.py`, `uNetParameterSearch.ipynb`, `evaluateFinalUNet.py` | 1D Multi-Kernel U-Net training, grid search, and evaluation (see `uNet/README.md`) |
| `Code/oscarSimulator` | `simulate.py`, ... | Physics-based OSCAR spectrum simulator (see `oscarSimulator/README.md`) |
| `Code/dataProcessing` | `spectrum_labeler.py`, `data_processing.ipynb` | Gaussian fitting and labelling of real measured OSCAR `.root` spectra |

---

### Order of use

1. **Tune & evaluate each model on `validation.npz`** (never touching `test.npz`):
   - `python logisticRegression.py --split validation`
   - `python randomForest/randomForestSearch.py --mode search --trials N` → `randomForest/rfParameterSearch.ipynb`
   - `uNet/uNetParameterSearch.ipynb` → `uNet/Trainer.py` → `uNet/evaluateFinalUNet.py`
2. **Compare all models on validation:** run `compareModels.ipynb` (`SPLIT = "validation"`).
3. **One-time held-out test run** (only once hyperparameters and thresholds are frozen):
   ```bash
   python logisticRegression.py --split test --threshold 0.22
   python randomForest/evaluateFinalRf.py --split test --threshold 0.65
   ```
   Save `Results/uNet/unet_test_probs.npy`, set `SPLIT = "test"` in `compareModels.ipynb`, and run once.

---

All cached predictions, model weights, and JSON summaries are stored in `Results/`, and figures are saved as PDFs in `Figures/`. Large binaries (`*.joblib`, `*.pth`, `*.db`, `*.npy`, `*.npz`) are git-ignored; set `FORCE_RERUN = True` in `rfParameterSearch.ipynb` to recompute cached fits.
