<div style="background-color:#F0DAE2; color:#823C55; border-radius:12px; padding:16px; width:90%;">

## FYS-STK4155 **Project 3**

The legendary ponies: Artis Birze, Hannah Westgaard & Maia Hermione Oppedal Starr
</div>

This project uses machine learning to find peaks in gamma-ray spectra from the
LaBr₃(Ce) detectors of the OSCAR array at the Oslo Cyclotron Laboratory. The models
are trained on simulated spectra, where every peak position is known exactly. Four
peak finders are compared:

- **`scipy.signal.find_peaks`**, a classical baseline without training
- **Logistic regression**, on 36 features per channel
- **Random forest**, on the same 36 features
- **1D U-Net**, a convolutional neural network that reads the whole spectrum

Each model gives every channel a score for how likely it is that a peak is there, and
the peaks are read off from these scores. All models use the same simulated data, the
same rules for which peaks count, and the same metrics (precision, recall, $F_{0.5}$ and
average precision per peak). Hyperparameters and thresholds are chosen on a validation
split, and the test split is kept for the final comparison. The models are also run on
measured spectra from ²⁷Al, ²⁸Si and ¹⁰⁶Pd, where Gaussian fits to known peaks are used
as the reference.

---

This project repository has the following structure:

| Folder | File | Description |
| --- | --- | --- |
| `Code` | `compareModels.ipynb` | Compares all four models: metrics table, precision-recall and ROC curves, and plots of simulated and measured spectra |
| -- | `config.py` | Setting default paths, seed, and which peaks count as labels |
| -- | `spectrum_loader.py` | Loads the simulated data as PyTorch dataloaders, with training targets and weights |
| -- | `tabularUtils.py` | Builds the feature tables for logistic regression and random forest |
| -- | `logisticRegression.py` | Trains, tunes and evaluates logistic regression |
| -- | `Cost.py` | Loss functions ($F_\beta$, BCE and top-k) |
| -- | `evaluateModel.py` | Threshold tuning and evaluation, shared by all models |
| -- | `plotting.py`, `plotParams.py` | Shared spectrum plots, and Matplotlib settings matching our LaTeX column width |
| `Code/data` | `datasets.py`, `features.py` | Loading the simulated splits, and computing the 36 features per channel |
| `Code/models` | `peakFinder.py`, `matching.py` | Turning scores into peaks, and matching found peaks to true peaks |
| -- | `evaluation.py`, `verification.py` | Peak metrics, and tests with known answers |
| `Code/randomForest` | `randomForestSearch.py`, `rfParameterSearch.ipynb`, `evaluateFinalRf.py` | Hyperparameter search, analysis of the search, and final evaluation |
| `Code/uNet` | `UNet.py`, `Trainer.py`, `uNetConfig.py`, `utils.py` | The U-Net, its training loop and its settings |
| -- | `uNetParameterSearch.ipynb`, `evaluateFinalUNet.py` | Hyperparameter search and final evaluation |
| `Code/oscarSimulator` | `simulate.py`, ... | Simulates labelled spectra, with backgrounds taken from measured data |
| `Code/dataProcessing` | `spectrum_labeler.py`, `data_processing.ipynb` | Fits Gaussians to known peaks in measured and simulated spectra, and checks the fits |

The `compareModels.ipynb` file is the main operating point, where the results of all models
are put together. It uses saved predictions, so each model has to be evaluated first; models
without saved predictions are left out of the metrics table. The order to run things in is
described in [`Code/README.md`](Code/README.md). The [simulator](Code/oscarSimulator/README.md),
[random forest](Code/randomForest/README.md) and [U-Net](Code/uNet/README.md) folders also have
their own README files with more detail.

Metrics and model weights are stored in the *Results* folder, and the figures in the
*Figures* folder, mostly as PDFs. The weights of the final U-Net are included, but the saved
predictions and the logistic regression and random forest models are not, and have to be
made again by running the code.

The simulated training, validation and test data are located at
`Code/oscarSimulator/data/datasets/seed2026/`. The measured `.root` files are unpublished and
not included. The parts that use measured spectra need them in
`Code/oscarSimulator/data/measured/`.

---

Installing all the required packages by running the command
```
pip3 install -r requirements.txt
```
from the project folder.
