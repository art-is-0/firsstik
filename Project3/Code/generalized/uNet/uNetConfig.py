from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn as nn
import utils as u


UNET_DIR = Path(__file__).resolve().parent
GEN_DIR = UNET_DIR.parent
CODE_DIR = GEN_DIR.parent
if str(GEN_DIR) not in sys.path:
    sys.path.insert(0, str(GEN_DIR))
    
import config as scf


SEED = scf.SEED
LABELS = scf.LABELS
SIGNIFICANCE = scf.SIGNIFICANCE
BETA = 0.4
ALPHA = 0.08
K = 55
FBETA = scf.FBETA
METRIC = 'peak_AP'

PROJECT_DIR = scf.PROJECT_DIR
FIGURES_DIR = scf.FIGURES_DIR
RESULTS_DIR = scf.RESULTS_DIR
WEIGHTS_DIR = scf.WEIGHTS_DIR
METRICS_DIR = scf.METRICS_DIR

if str(scf.CODE_DIR) not in sys.path:
    sys.path.append(str(scf.CODE_DIR))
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
METRICSAVE = False
WEIGHTSSAVE = False