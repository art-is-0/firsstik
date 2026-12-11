from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn as nn
import utils as u

UNET_DIR = Path(__file__).resolve().parent
GEN_DIR = UNET_DIR.parent
if str(GEN_DIR) not in sys.path:
    sys.path.insert(0, str(GEN_DIR))
import config as sharedConfig

SEED = sharedConfig.SEED
LABELS = sharedConfig.LABELS
SIGNIFICANCE = sharedConfig.SIGNIFICANCE
BETA = 0.4
ALPHA = 0.08
K = 55

ROOT = sharedConfig.PROJECT_DIR
FIGURES_PATH = sharedConfig.FIGURES_DIR
RESULTS_PATH = sharedConfig.RESULTS_DIR
WEIGHTS_PATH = sharedConfig.WEIGHTS_DIR
METRICS_PATH = sharedConfig.METRICS_DIR

if str(sharedConfig.CODE_DIR) not in sys.path:
    sys.path.append(str(sharedConfig.CODE_DIR))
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