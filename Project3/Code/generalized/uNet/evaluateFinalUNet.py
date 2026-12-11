"""
1D U-Net wrapper around evaluateModel.py for validation, held-out test.npz,
and real measured OSCAR spectra.

Usage
-----
    python evaluateFinalUNet.py --split validation
    python evaluateFinalUNet.py --split test --threshold 0.50
    python evaluateFinalUNet.py --real-file path/to/measured.npz --threshold 0.50
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

UNET_DIR = Path(__file__).resolve().parent
GEN_DIR = UNET_DIR.parent
if str(UNET_DIR) not in sys.path:
    sys.path.insert(0, str(UNET_DIR))
if str(GEN_DIR) not in sys.path:
    sys.path.insert(0, str(GEN_DIR))

import uNetConfig as cf
import utils as u
import Trainer as t
from config import FIGURES_DIR, RESULTS_DIR, WEIGHTS_DIR
from evaluateModel import evaluateSavedProbs, plotRealMeasuredComparison
from spectrum_loader import load_dataset

UNET_RESULTS_DIR = RESULTS_DIR / "uNet"
UNET_FIGURES_DIR = FIGURES_DIR / "uNet"
UNET_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
UNET_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def loadFinalUNet(runDir=None, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    uNetRunDir = Path(runDir) if runDir is not None else sorted(WEIGHTS_DIR.glob("UNet*"))[-1]
    print(f"Loading 1D U-Net from: {uNetRunDir} (device={device})")

    params = u.loadParams(uNetRunDir)
    model = t.createUNet(params).to(device)
    checkpoint = torch.load(uNetRunDir / "trained_weights.pth", map_location=device)
    model.load_state_dict(checkpoint["net_state_dict"])
    model.eval()
    return model, device


def predictLoaderProbs(model, loader, device, cachePath=None):
    if cachePath is not None and Path(cachePath).exists():
        print(f"Loading cached predictions from: {cachePath}")
        return np.load(cachePath)

    probsList = []
    sigmoid = nn.Sigmoid()
    with torch.no_grad():
        for batch in loader:
            inputs = batch[0].to(device)
            probsList.append(sigmoid(model(inputs)).cpu())
    probs = torch.cat(probsList, dim=0).squeeze(1).numpy().astype(np.float32)

    if cachePath is not None:
        np.save(cachePath, probs)
        print(f"Cached predictions -> {cachePath}")
    return probs


def main():
    parser = argparse.ArgumentParser(description="Evaluate final 1D U-Net on validation, test, or real spectra.")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--threshold", type=float, default=None, help="Frozen validation probThreshold (required for test).")
    parser.add_argument("--run-dir", type=str, default=None, help="Optional explicit Results/Weights/UNet_* folder.")
    parser.add_argument("--real-file", type=str, default=None, help="Optional .npy/.npz measured spectrum file.")
    args = parser.parse_args()

    model, device = loadFinalUNet(args.run_dir)

    if args.real_file is not None:
        if args.threshold is None:
            args.threshold = 0.50
        p = Path(args.real_file)
        raw = np.load(p)
        counts = np.atleast_2d(raw["counts"] if isinstance(raw, np.lib.npyio.NpzFile) else raw).astype(np.float32)
        with torch.no_grad():
            x = torch.from_numpy(counts).unsqueeze(1).to(device)
            probs = torch.sigmoid(model(x)).squeeze(1).cpu().numpy()
        for i in range(counts.shape[0]):
            plotRealMeasuredComparison(
                counts[i], [("1D U-Net", probs[i], args.threshold)],
                spectrumName=f"Measured ({p.stem} #{i})",
                savePath=UNET_FIGURES_DIR / f"UNet-real_{p.stem}_{i}.pdf",
            )
    else:
        _, valLoader, testLoader = load_dataset(cf.LABELS, cf.SIGNIFICANCE, True)
        loader = valLoader if args.split == "validation" else testLoader
        probs = predictLoaderProbs(
            model, loader, device,
            cachePath=UNET_RESULTS_DIR / f"unet_{args.split}_probs.npy",
        )
        evaluateSavedProbs(
            probs,
            modelName="1D U-Net",
            split=args.split,
            probThreshold=args.threshold,
            complexity="1D Multi-Kernel U-Net",
            savePrefix="unet",
        )


if __name__ == "__main__":
    main()