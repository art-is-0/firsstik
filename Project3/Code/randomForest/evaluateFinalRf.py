"""
Tune probThreshold and inspect the runed Random Forest vs. find_peaks on
validation.npz.
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np

from config import FIGURES_DIR, METRICS_DIR, PROJECT_DIR
from data.datasets import loadSimulatedSplit
from data.features import extractChannelFeatures
from models.evaluation import evaluatePeakFinder, saveEvaluationSummary
from models.peakFinder import ExternalProbaPeakFinder, ScipyFindPeaksBaseline
from randomForestSearch import LABELS, SIGNIFICANCE, plotSpectrumPrediction

# 1. Point to saved full-data RF folder (automatically picks the newest
# RandomForest_* run)
weightsRoot = PROJECT_DIR / "Results" / "Weights"
rfRunDir = sorted(weightsRoot.glob("RandomForest_*"))[-1]
print(f"Loading model from: {rfRunDir}")

rfModel = joblib.load(rfRunDir / "trained_model.joblib")
valProbs = np.load(rfRunDir / "val_probs.npy")
valData = loadSimulatedSplit("validation", maxSpectra=valProbs.shape[0])

# 2. Sweep probthreshold on validation
thresholds = np.linspace(0.30, 0.85, 12)
valP, valR, valF1, valF05 = [], [], [], []

print(f"\n{'Thr':>5s} | {'Precision':>11s} | {'Recall':>11s} | {'F0.5':>11s} | {'F1':>11s} | {'Cal≥3':>7s}")
print("-" * 70)
for thr in thresholds:
    adapter = ExternalProbaPeakFinder(valProbs, name="RF-val", probThreshold=float(thr))
    res = evaluatePeakFinder(
        adapter, valData,
        minSignificance=float(SIGNIFICANCE),
        allowedPeakTypes=LABELS,
        computeChannelCurves=False
    )
    valP.append(res["meanPrecision"]); valR.append(res["meanRecall"])
    valF1.append(res["meanF1"]); valF05.append(res["meanFBeta"])
    print(
        f"{thr:5.2f} | {res['meanPrecision']:.3f}±{res['sePrecision']:.3f} | "
        f"{res['meanRecall']:.3f}±{res['seRecall']:.3f} | "
        f"{res['meanFBeta']:.3f}±{res['seFBeta']:.3f} | "
        f"{res['meanF1']:.3f}±{res['seF1']:.3f} | {100 * res['calReadyRate']:6.1f}%"
    )

bestThr = float(thresholds[int(np.argmax(valF05))])
print(f"\nSelected validation threshold (max F0.5): probThreshold = {bestThr:.2f}")

# Plot threshold trade-off curve
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(thresholds, valP, marker="o", label="Precision")
ax.plot(thresholds, valR, marker="s", label="Recall")
ax.plot(thresholds, valF05, marker="^", lw=1.8, label=r"$F_{0.5}$")
ax.plot(thresholds, valF1, ls="--", label=r"$F_1$")
ax.axvline(bestThr, color="0.4", ls=":", label=f"Best thr = {bestThr:.2f}")
ax.set_xlabel("Probability threshold")
ax.set_ylabel("Validation peak score")
ax.set_title("Validation threshold tuning (Random Forest)")
ax.legend()
fig.savefig(FIGURES_DIR / "RF-threshold_tuning.pdf")
plt.show()

# 3. Compare tuned RF vs. find_peaks on validation
rfVal = ExternalProbaPeakFinder(
    valProbs, name="Random Forest", probThreshold=bestThr,
    complexity=f"{rfModel.n_estimators} trees"
)
findPeaksBase = ScipyFindPeaksBaseline(prominenceSigma=3.5, heightSigma=3.0)

valResults = {}
print(f"\n{'Model':<18s} | {'Peak P':>11s} | {'Peak R':>11s} | {'F0.5':>11s} | {'F1':>11s} | "
      f"{'P@3':>6s} | {'Cal≥3':>7s} | {'AP':>6s} | {'MAE':>5s}")
print("-" * 110)

for model in [findPeaksBase, rfVal]:
    res = evaluatePeakFinder(
        model, valData,
        minSignificance=float(SIGNIFICANCE),
        allowedPeakTypes=LABELS,
        computeChannelCurves=True
    )
    valResults[model.name] = res
    print(
        f"{res['name']:<18s} | "
        f"{res['meanPrecision']:.3f}±{res['sePrecision']:.3f} | "
        f"{res['meanRecall']:.3f}±{res['seRecall']:.3f} | "
        f"{res['meanFBeta']:.3f}±{res['seFBeta']:.3f} | "
        f"{res['meanF1']:.3f}±{res['seF1']:.3f} | "
        f"{res['precisionAt3']:6.3f} | "
        f"{100 * res['calReadyRate']:6.1f}% | "
        f"{res['peakAp']:6.3f} | "
        f"{res['maeChannels']:5.2f}"
    )

saveEvaluationSummary(valResults, METRICS_DIR / "val_rf_summary.json")

# 4. Annotated ∆ch plot on validation spectrum #0 at the tuned threshold
plotSpectrumPrediction(
    valData["counts"][0], valProbs[0], valData,
    spectrumIndex=0, probThreshold=bestThr,
    savePath=FIGURES_DIR / "RF-tuned_val_example0.png"
)