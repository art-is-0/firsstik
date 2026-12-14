# uNet

A 1D U-Net that finds peaks in simulated OSCAR LaBr₃ spectra. The network takes a whole spectrum
(counts per channel) and returns, for every channel, a logit for "a peak is centred here". A
sigmoid turns this into a score between 0 and 1, and peaks are read off that score curve with the
**same shared evaluation code as the other models** (`../models/`), so all models are compared on
the same metrics.

Since the restructure, the shared settings and evaluation code live one level up in `Code/`
(see `../README.md`). The data come from `../oscarSimulator` (see its README). Results (weights,
metric histories, figures) are written to the repo-level `Results/` and `Figures/` folders.

## How the pieces fit together

```
oscarSimulator/data/datasets/seed2026/{training,validation,test}.npz
        │
        │  ../spectrum_loader.py: load_dataset(cf.LABELS, cf.SIGNIFICANCE, gaussian=True)
        │  -> batches of (counts, target, weight)
        │     target = Gaussian bump (width = true FWHM) around every kept peak
        │     weight = >1 near narrow peaks in the training split only
        ▼
UNet.py: UNet                           whole spectrum in, one logit per channel out
        │
        ▼
Trainer.py: Trainer.run()               AdamW, warm-up + cosine learning rate,
        │                               loss from ../Cost.py (now TopKFBetaLoss)
        │   after every epoch, on the validation split:
        │     sigmoid(logits) ─► ../models/peakFinder.py: ExternalProbaPeakFinder
        │                      ─► ../models/evaluation.py: evaluatePeakFinder
        │                         (peak AP, F0.5, precision, recall, ...)
        ▼
best epoch (by peak_AP) saved to  Results/Weights/UNet_<date_time>/
        trained_weights.pth + hyperparams.txt
        │
        ▼
evaluateFinalUNet.py                    load a run, predict a split (cached in Results/uNet/),
                                        tune/apply the threshold with ../evaluateModel.py
```

**Order of use:**

1. `uNetParameterSearch.ipynb`: grid sweeps over architecture, activation functions and loss
   settings (each run trained for 20 epochs, scored by best validation peak AP).
2. Put the chosen settings in `uNetConfig.py` (`PARAMS`) and train with `python Trainer.py`.
3. `python evaluateFinalUNet.py --split validation` (threshold tuning); the test split only once,
   with the frozen threshold: `--split test --threshold <tuned>`.

## How to use a trained U-Net

Each saved run has its own folder `Results/Weights/UNet_<date_time>/` with `trained_weights.pth`
(network + optimiser state) and `hyperparams.txt` (the settings needed to rebuild the network).

```python
import torch
import uNetConfig as cf          # import first: puts Code/ on sys.path
import utils as u
import Trainer as t

uNetRunDir = sorted(cf.WEIGHTS_DIR.glob("UNet*"))[-1]          # newest run
PARAMS = u.loadParams(uNetRunDir)                               # without a loss module, see note 3
model = t.createUNet(PARAMS)
trainer = t.createTrainer(model, PARAMS)
# trainer.loadPretrainModel(uNetRunDir) fails on a computer without CUDA (note 1), so:
model.load_state_dict(torch.load(uNetRunDir / "trained_weights.pth", map_location=trainer.device,
                                 weights_only=True)["net_state_dict"])

# Scores in [0, 1] per channel; probabilities() takes anything that yields batches with the
# counts first, e.g. a DataLoader from spectrum_loader.load_dataset or [(countsTensor,)]
probs = trainer.probabilities(valLoader)          # (nSpectra, 8192)
```

`probabilities()` ends with `.squeeze()`, so a single spectrum gives shape `(8192,)`, not
`(1, 8192)`. Input counts must have shape `(nSpectra, 1, 8192)` and type `float32`.

To turn a score curve into peak positions, and to score a whole split:

```python
from models.matching import extractPeaksFromProbabilities       # Code/ is on sys.path
peakChannels, peakScores = extractPeaksFromProbabilities(probs[0], probThreshold=0.5)
```

`../evaluateModel.py: evaluateSavedProbs(probs, ...)` does the full evaluation (threshold sweep on
validation, metrics, plots), as `evaluateFinalUNet.py` does. Use the threshold tuned on validation.

**Measured spectra:** the calibrated 27Al and 106Pd spectra (2 keV/channel) can be used directly
after cutting to the first 8192 bins, since 2 keV/channel is inside the training gain range
(1.0–2.5 keV/channel). `SpectrumFits.forModels()` in `../dataProcessing/spectrum_labeler.py`
returns them in the right shape and type, plus the offset and gain to convert peak channels back to
keV.

Things to know:

- Run from inside `uNet/` (or put it first on `sys.path`). `uNet/` has its own `utils.py`, and
  other folders on the path may have one too; Python uses the first one it finds.
- Importing `Trainer` needs `mlflow` and `optuna` installed, even if you only predict.
- Creating a `Trainer` also loads the simulated validation split, and prints a warning about
  `GradScaler("cuda")` on a computer without a GPU; both are harmless for prediction.

## Files

| File | What it does |
|---|---|
| `uNetConfig.py` | U-Net settings. Takes `SEED`, `LABELS`, `SIGNIFICANCE`, `FBETA` and all paths (`WEIGHTS_DIR`, `METRICS_DIR`, `FIGURES_DIR`, ...) from `../config.py`, and adds the loss settings (`BETA = 0.4`, `ALPHA = 0.08`, `K = 55`) and `PARAMS`, the dict describing the model and training run (stem channels, feature sizes per level, activations, pooling, multi-kernel sizes, loss, learning rate, epochs). Also `METRICSAVE`, `WEIGHTSSAVE`, `METRICSFILENAME` for `Trainer.main()`. Seeds torch/numpy on import. |
| `utils.py` | `createHyperparameters(PARAMS)` turns `PARAMS` into plain values for `hyperparams.txt`; `loadParams(runFolder)` reads them back and rebuilds the classes (`nn.Mish`, `nn.AvgPool1d`, ...) so the model can be recreated. |
| `UNet.py` | The model. Building blocks: `MultiKernelBlock` (parallel 1D convolutions with different kernel sizes, concatenated and mixed with a 1×1 conv, so one layer sees both narrow and wide structures), `DoubleConv`, and an unused `DoubleMultiKernelBlock`. `UNet`: stem convolution (kernel 7) → encoder with one `MultiKernelBlock` per entry in `features`, pooling (÷2) between levels, the last level acting as bottleneck → decoder that upsamples with `ConvTranspose1d`, concatenates the matching encoder output (skip connection) and applies `DoubleConv` → 1×1 conv to one output channel. Outputs **logits**. The spectrum length must be divisible by 2^(len(features)−1). |
| `Trainer.py` | `Trainer`: the training loop (mixed precision, gradient clipping at 1.0, per-channel weights in the loss). After each epoch it runs validation and `evaluateValidation()` (soft F0.5 plus the shared peak-level metrics), keeps the best `trackingMetric` (default `'peak_AP'`) and saves that checkpoint. `run()` is normal training, `runSearch(trial)` the Optuna/MLflow version. For prediction: `output(inputs)` (sigmoid of the network output) and `probabilities(loader)`. Helpers `createUNet(PARAMS)` and `createTrainer(model, PARAMS, meter=None, trainLoader=None, valLoader=None)`; `main()` trains with `uNetConfig.PARAMS`. |
| `uNetParameterSearch.ipynb` | The hyperparameter study: three grid sweeps in sequence, each fixing the winner of the previous one: (1) stem channels × base feature size × multi-kernel sizes, (2) encoder × decoder activation, (3) `TopKFBetaLoss` weight α × top-k percentage. Each run's history is saved as JSON and only retrained if missing (or `RERUN = True`); each sweep ends with a heatmap of best validation peak AP. |
| `evaluateFinalUNet.py` | `loadFinalUNet()` loads the newest (or `--run-dir`) run onto the available device; predictions for a split are cached in `Results/uNet/unet_<split>_probs.npy` and scored with `../evaluateModel.py: evaluateSavedProbs`. `--real-file` plots predictions for measured spectra stored as `.npy`/`.npz` (8192 channels). |

## Shared code it uses (in `Code/`)

- `config.py`: labels, significance, F-beta and all paths, shared by all models.
- `spectrum_loader.py`: `load_dataset` builds the dataloaders (targets and weights).
- `Cost.py`: the losses. `FBetaLoss` (soft 1 − F_β, also the validation metric), `BCE_FBetaLoss`,
  `PerSpectrumTopKLoss` (BCE over only the hardest k % of channels per spectrum) and
  `TopKFBetaLoss` (α·top-k BCE + (1−α)·F_β loss, used now).
- `data/datasets.py` (`loadSimulatedSplit`), `models/peakFinder.py`, `models/evaluation.py`,
  `models/matching.py`, `evaluateModel.py`, `plotParams.py`.
- Packages: `torch`, `numpy`, `matplotlib`, `seaborn`, `tqdm`, `mlflow`, `optuna`.

## Notes and things to check

Found by reading the code after the restructure, and by loading the newest run
(`UNet_20261211_153646`) on a computer without a GPU.

1. **`Trainer.loadPretrainModel` fails without CUDA** for runs trained on a GPU, because
   `torch.load` is called without `map_location`. Adding `map_location=self.device` fixes it and
   changes nothing on a GPU machine (`evaluateFinalUNet.py` already does this).
2. **`uNetParameterSearch.ipynb` still uses the old path names** `cf.METRICS_PATH` and
   `cf.FIGURES_PATH` (24 places); `uNetConfig.py` now calls them `METRICS_DIR` and `FIGURES_DIR`.
   Re-running the notebook stops at the first of them.
3. **`utils.loadParams(run, Cost)` fails** with `AttributeError: 'TopKFBetaLoss' object has no
   attribute '__name__'`: the loss is created first and then used as if it were the class.
   Without the second argument it works, and the criterion stays the string `'TopKFBetaLoss'`.
   That is fine for prediction, but continuing training from a saved run needs the loss rebuilt.
4. **`Trainer.main()` passes `weightSave=cf.WEIGHTS_DIR`**, a path where `True`/`False` is
   expected. A path counts as `True`, so weights are always saved and `cf.WEIGHTSSAVE = False` has
   no effect. Metrics are not saved (`METRICSAVE = False`).
5. **Kernel key spelling.** The code uses `'mkKernals'`; the first `PARAMS` cell in the notebook
   uses `'mkKernels'`. The notebook still works because it sets `'mkKernals'` after the first sweep.
6. **Peak positions are in channels of the simulated binning.** The kernel sizes and receptive field
   are tied to the channel width; spectra outside the training gain range would need rebinning.

This README was written by Claude for a reader who did not write the code
(see `../UsesOfGenerativeAIHannah.md`).
