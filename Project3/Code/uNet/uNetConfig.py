from pathlib import Path
import torch.nn as nn
import sys
import torch
import numpy as np
import utils as u

SEED = 2026
LABELS = (0, 1, 2)
SIGNIFICANCE = 7
BETA = 0.4
ALPHA = 0.08
K = 55

ROOT = Path(__file__).resolve().parent.parent.parent   # Repo root
FIGURES_PATH = ROOT / "Figures"
RESULTS_PATH = ROOT / "Results"
WEIGHTS_PATH = RESULTS_PATH / 'Weights'
METRICS_PATH = RESULTS_PATH / 'Metrics'

FIGURES_PATH.mkdir(exist_ok=True)
RESULTS_PATH.mkdir(exist_ok=True)
WEIGHTS_PATH.mkdir(exist_ok=True)
METRICS_PATH.mkdir(exist_ok=True)


if str(ROOT / 'Code') not in sys.path:
    sys.path.insert(0, str(ROOT / 'Code'))
import Cost


torch.manual_seed(SEED)
np.random.seed(SEED)

PARAMS = {
    'inputChannels' : 1,
    'inChannels' : 32,
    'outChannels' : 1,
    'pooling' : nn.AvgPool1d,
    'features' : (64, 128, 256, 512),
    'aenc' : nn.Mish,
    'adec' : nn.GELU,
    'criterion' : Cost.TopKFBetaLoss(ALPHA, ce_kwargs={'k': K}, F_kwargs={'beta': BETA}),
    'lr' : 1.1e-3,
    'mkKernals': (3, 9, 21),
    'maxEpochs' : 40,
    'beta' : BETA,
    'alpha' : ALPHA,
    'k' : K
}

HYPERPARAMETERS = u.createHyperparameters(PARAMS)
METRICSFILENAME = None
METRICSAVE = True
WEIGHTSSAVE = True