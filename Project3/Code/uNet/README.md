# uNet

A 1D U-Net that finds peaks in simulated OSCAR LaBr₃ spectra. The network takes a whole spectrum
(counts per channel) and returns, for every channel, a logit for "a peak is centred here". A
sigmoid turns this into a score between 0 and 1, and peaks are read off that score curve with the
**same evaluation code as the random forest** (`../randomForest/models/`), so the two models are
compared on the same metrics.

The data come from `../oscarSimulator` (simulated spectra with exact peak labels; see its README).
Results (weights, metric histories, figures) are written outside `Code/`, in the repo-level
`Results/` and `Figures/` folders.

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
        │                               loss from ../Cost.py (e.g. BCE_FBetaLoss)
        │   after every epoch, on the validation split:
        │     sigmoid(logits) ─► randomForest/models/peakFinder.py: ExternalProbaPeakFinder
        │                      ─► randomForest/models/evaluation.py: evaluatePeakFinder
        │                         (peak AP, F0.5, precision, recall, ...)
        ▼
best epoch (by peak_AP) saved to  Results/Weights/UNet_<date_time>/
        trained_weights.pth + hyperparams.txt
        │
        ▼
evaluateFinalUNet.py                    load newest run, tune the probability threshold
                                        on validation, compare with find_peaks baseline
```

**Order of use:**

1. `uNetParameterSearch.ipynb`: grid sweeps over architecture, activation functions and loss
   settings (each run trained for 20 epochs, scored by best validation peak AP).
2. Put the chosen settings in `uNetConfig.py` (`PARAMS`) and train with `Trainer.py`.
3. `evaluateFinalUNet.py`: threshold tuning and comparison on the validation split.

## How to use a trained U-Net

Each training run that saves weights gets its own folder `Results/Weights/UNet_<date_time>/`
with `trained_weights.pth` (network + optimiser state) and `hyperparams.txt` (the settings needed
to rebuild the network). To load a run and get peak scores for a set of spectra:

```python
import torch
import uNetConfig as cf          # import first: puts Code/ on sys.path
import utils as u
import Trainer as t
from spectrum_loader import load_dataset

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 1. Pick a run (here: the newest one) and the data
uNetRunDir = sorted(cf.WEIGHTS_PATH.glob("UNet*"))[-1]
_, valLoader, testLoader = load_dataset(cf.LABELS, cf.SIGNIFICANCE, True)

# 2. Rebuild the network from hyperparams.txt and load the weights
PARAMS = u.loadParams(uNetRunDir)
model = t.createUNet(PARAMS).to(device)
checkpoint = torch.load(uNetRunDir / "trained_weights.pth", map_location=device, weights_only=True)
model.load_state_dict(checkpoint["net_state_dict"])
model.eval()

# 3. Predict: the network gives logits, the sigmoid turns them into scores in [0, 1]
probs = []
with torch.no_grad():
    for batch in valLoader:                      # batch = (counts, target, weight)
        probs.append(torch.sigmoid(model(batch[0].to(device))))
valProbs = torch.cat(probs).squeeze(1).cpu().numpy()   # shape (nSpectra, nChannels)
```

To turn one score curve into peak positions, use the shared random-forest code
(`randomForest/` must be on `sys.path`; importing `Trainer` already adds it):

```python
from models.matching import extractPeaksFromProbabilities
peakChannels, peakScores = extractPeaksFromProbabilities(valProbs[0], probThreshold=0.5)
```

For metrics over a whole split, wrap the scores in
`ExternalProbaPeakFinder(valProbs, probThreshold=...)` and pass it to `evaluatePeakFinder`, as
`evaluateFinalUNet.py` does. The threshold should be tuned on validation (that script does it).

Things to know:

- Run from inside `uNet/` (or put it on `sys.path`), since the files import each other by name.
- Importing `Trainer` needs `mlflow` and `optuna` installed, even if you only predict.
- Importing `uNetConfig` creates `Results/` and `Figures/` at the repo root if they don't exist.
- The spectra must be in the same channel binning as the simulated training data.

## Files

### Settings and helpers

| File | What it does |
|---|---|
| `uNetConfig.py` | Central settings. `SEED`, which peaks count as targets (`LABELS = (0, 1, 2)`, `SIGNIFICANCE = 7`), loss weights `ALPHA`/`BETA`, and `PARAMS`, the dict describing the model and training run (stem channels, feature sizes per level, activations, pooling, multi-kernel sizes, loss, learning rate, epochs). Also defines and **creates** `Results/`, `Results/Weights/`, `Results/Metrics/` and `Figures/` at the repo root on import, and seeds torch/numpy. |
| `utils.py` | `createHyperparameters` turns `PARAMS` into a plain dict of strings/numbers for `hyperparams.txt`. `loadParams(runFolder, Cost)` does the reverse: reads `hyperparams.txt` from a saved run and rebuilds the classes (`nn.ReLU`, `nn.AvgPool1d`, the loss) so the model can be recreated. |

### The network

| File | What it does |
|---|---|
| `UNet.py` | The model. Building blocks: `MultiKernelBlock` (parallel 1D convolutions with different kernel sizes, concatenated, then mixed with a 1×1 conv; lets one layer see both narrow and wide structures), `DoubleConv` (two conv + activation layers) and an unused `DoubleMultiKernelBlock`. `UNet`: a stem convolution (kernel 7) → encoder with one `MultiKernelBlock` per entry in `features`, pooling (÷2) between levels, the last level acting as bottleneck → decoder that upsamples with `ConvTranspose1d`, concatenates the matching encoder output (skip connection) and applies `DoubleConv` → 1×1 conv to one output channel. Outputs **logits** (no sigmoid). The spectrum length must be divisible by 2^(len(features)−1). |

### Training

| File | What it does |
|---|---|
| `Trainer.py` | `Trainer` class: the training loop. Per epoch it trains (mixed precision with bfloat16, gradient clipping at 1.0, per-channel weights passed to the loss), then runs validation and calls `evaluateValidation()`, which computes the soft F0.5 and the peak-level metrics through the random-forest evaluation code. It keeps the best value of `trackingMetric` (default `'mean_F0.5_loss'`, but `createTrainer` and the notebook use `'peak_AP'`) and saves that checkpoint. `run()` is normal training; `runSearch(trial)` is the Optuna/MLflow version with pruning. `MeterUNet` collects the batch F0.5 during an epoch. Helper functions `createUNet(PARAMS)` and `createTrainer(...)` build both from a `PARAMS` dict, and `main()` trains with the settings in `uNetConfig.py`. |

### Search and evaluation

| File | What it does |
|---|---|
| `uNetParameterSearch.ipynb` | The main hyperparameter study, done as three grid sweeps in sequence, each fixing the winner of the previous one: (1) stem channels × base feature size × multi-kernel sizes, (2) encoder × decoder activation (ReLU, GELU, Mish), (3) `TopKFBetaLoss` weight α × top-k percentage. Each run's metric history is saved to `Results/Metrics/UNet/*.json` and only re-trained if missing (or `RERUN = True`). Each sweep ends with a heatmap of best validation peak AP saved to `Figures/UNet/`. A learning-rate sweep is present but commented out. |
| `uNetParameterSearch.py` | A plain-script export of the notebook (same content, with `# In[n]:` markers). |
| `Search.py` | An earlier Optuna + MLflow search (study `unet_new` in `optuna.db`), here sampling only the activation functions. Seems superseded by the notebook. |
| `evaluateFinalUNet.py` | Loads the newest `Results/Weights/UNet*` run, rebuilds the model from `hyperparams.txt`, predicts on the validation split, sweeps the probability threshold (0.30–0.85) and picks the one with the best F0.5, then compares the U-Net with the `find_peaks` baseline and saves `Results/Metrics/val_unet_summary.json` plus figures. |
| `output.py` | A quick script that loads one set of weights and plots one test spectrum with the network output and the true peak positions. Looks like an early inspection tool. |

## Dependencies outside this folder

- `../spectrum_loader.py`: `load_dataset` builds the datasets and dataloaders (targets and weights).
  `output.py` uses the near-identical `../spectrum_loader_copy.py`.
- `../Cost.py`: the losses. `FBetaLoss` (soft 1 − F_β, also used as a metric), `BCE_FBetaLoss`
  (α·weighted BCE + (1−α)·F_β loss), `PerSpectrumTopKLoss` (BCE averaged over only the hardest k %
  of channels per spectrum) and `TopKFBetaLoss` (α·top-k BCE + (1−α)·F_β loss).
- `../randomForest/`: `data/datasets.py` (`loadSimulatedSplit`), `models/peakFinder.py`
  (`ExternalProbaPeakFinder`, `ScipyFindPeaksBaseline`), `models/evaluation.py`
  (`evaluatePeakFinder`, `saveEvaluationSummary`) and, in `evaluateFinalUNet.py`, `LABELS`,
  `SIGNIFICANCE` and `plotSpectrumPrediction` from `randomForestSearch.py`. The scripts add these
  folders to `sys.path` themselves.
- `../plotParams.py` (figure widths, in the notebook).
- Packages: `torch`, `numpy`, `matplotlib`, `seaborn`, `tqdm`, `mlflow`, `optuna`. A GPU is
  assumed in places (`GradScaler("cuda")`, `autocast('cuda')`).

## Notes and things to check

These are things I noticed while reading. I have not run the scripts or changed anything.

1. **Peak positions are in channels of the simulated binning.** The network has no explicit
   energy axis, so the receptive field and kernel sizes are tied to the simulated channel width.
   Real spectra with a different binning would need rebinning first.
2. **`Trainer.py`'s `main()` saves nothing.** It calls `trainer.run(metricSave=False, ...,
   weightSave=False)`, so running the file as is trains a model but writes no weights or history.
3. **`Search.py` and `output.py` look outdated.** They import `uNetConfig` as
   `firsstik.Project3.Code.uNet.uNetConfig` (only works from the home folder), and they pass
   *lists* of activation functions to `UNet`, which now expects a single class. `Trainer.output()`
   returns `nn.Sigmoid(outputs)`, which constructs a module rather than applying the sigmoid; it
   is only used by `output.py`.
4. **Loss-sweep cell in the notebook.** After the cost-function sweep the winner is rebuilt as
   `CRITERION(ALPHAS[a], F_kwargs={'beta': Ks[b]})`, so the top-k percentage ends up as β and k
   is not passed. This only matters if later cells use `PARAMS['criterion']`.
5. **β is written in several places.** `uNetConfig.BETA = 0.7` is what goes into
   `hyperparams.txt` and is used for the validation `FBeta_metric`, but the loss in `PARAMS` uses
   β = 0.5, and the notebook's loss sweep uses β = 0.4. `utils.loadParams` rebuilds the loss from
   the saved `beta`, so a reloaded loss may differ from the one used in training (this does not
   affect predictions, only further training).
6. **Spelling of the kernel key.** `uNetConfig.PARAMS` and `Trainer.createUNet` use
   `'mkKernals'`; the first `PARAMS` cell in the notebook uses `'mkKernels'`. The notebook works
   because it sets `'mkKernals'` itself after the first sweep.
7. **Label settings are shared with the random forest.** Both use `LABELS = (0, 1, 2)` and
   significance > 7 (from `uNetConfig.py` and `randomForestSearch.py` respectively), but they are
   defined in two places and must be kept in sync by hand.
8. `evaluateFinalUNet.py`'s docstring and some comments still say "Random Forest"; it evaluates
   the U-Net. It only uses the validation split; there is no test-split evaluation here yet.
