#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import Trainer
from UNet import UNet

from spectrum_loader import load_dataset
import Cost
import uNetConfig as cf
from pathlib import Path
import json
import sys

if str(cf.ROOT / 'Code') not in sys.path:
    sys.path.insert(0, str(cf.ROOT / 'Code'))

import plotParams
COL = plotParams.COL_WIDTH
RERUN = True               # load saved results when they exist


# <div style="background-color:#F0DAE2; color:#823C55; border-radius:12px; padding:16px; width:90%;">
# 
# UNet: Parameter search
# 
# </div>
# 
# Synthetic spectrum data from OSCAR simulator
# 

# In[2]:


trainLoader, valLoader, testLoader = load_dataset(cf.LABELS, cf.SIGNIFICANCE, True)


# In[ ]:


PARAMS = PARAMS = {
    'inputChannels' : 1,
    'inChannels' : 16,
    'outChannels' : 1,
    'pooling' : nn.AvgPool1d,
    'features' : (64, 128, 256, 512),
    'aenc' : nn.ReLU,
    'adec' : nn.ReLU,
    'criterion' : Cost.BCE_FBetaLoss(0.5, F_kwargs={'beta':0.5}),
    'lr' : 3e-4,
    'mkKernels': (1, 3, 5),
    'maxEpochs' : 20
}


# Model features sweep

# In[4]:


STEM_FILTERS = [8, 16]
BASE_FEATURE = [16, 32, 64]
MK_KERNALS = ['7', '5-7', '1-3-5', '3-5-7', '3-7-9', '3-9-21', '3-5-7-9']
device = 'cuda' if torch.cuda.is_available() else 'cpu'
NUM_EPOCHS = 20
METRIC = 'peak_AP'
SEED = 2026
RERUN = False

def computeModelFeaturesSweep(stem, baseFeat, mkKernal, filename):
    kernels = tuple(int(k) for k in mkKernal.split("-"))
    features = tuple(baseFeat * m for m in (1, 2, 4, 8))
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = UNet(PARAMS['inputChannels'], 
                stem, 
                PARAMS['outChannels'], 
                PARAMS['pooling'],
                PARAMS['aenc'],
                PARAMS['adec'],
                features,
                kernels).to(device)

    trainer = Trainer.Trainer(model,
                            trainLoader,
                            valLoader,
                            Trainer.MeterUNet,
                            PARAMS['criterion'],
                            PARAMS['lr'], 
                            NUM_EPOCHS,
                            trackingMetric=METRIC,
                            metricMinMax='max')

    trainer.run(True, filename, False)

    torch.cuda.empty_cache()


bestFeatMetrics = np.zeros((len(STEM_FILTERS)*len(BASE_FEATURE)+1, len(MK_KERNALS)))

for i, stem in enumerate(STEM_FILTERS):
    for j, baseFeat in enumerate(BASE_FEATURE):
        for k, mkKernal in enumerate(MK_KERNALS):
            filename = f'UNet/Features_{stem}_{baseFeat}_{mkKernal}.json'

            (cf.METRICS_PATH / filename).parent.mkdir(exist_ok=True)
            if not Path.is_file(cf.METRICS_PATH / filename) or RERUN:
                computeModelFeaturesSweep(stem, baseFeat, mkKernal, filename)

            with open(cf.METRICS_PATH / filename, 'r') as infile:
                data = json.load(infile)
            valData = data['val']
            metricData = np.nanmax([epochData[METRIC] for epochData in valData])
            bestFeatMetrics[i*len(BASE_FEATURE) + j, k] = metricData

stem = 32; baseFeat = 64; 
for k, mkKernal in enumerate(MK_KERNALS):
    filename = f'UNet/Features_{stem}_{baseFeat}_{mkKernal}.json'

    (cf.METRICS_PATH / filename).parent.mkdir(exist_ok=True)
    if not Path.is_file(cf.METRICS_PATH / filename) or RERUN:
        computeModelFeaturesSweep(stem, baseFeat, mkKernal, filename)

    with open(cf.METRICS_PATH / filename, 'r') as infile:
        data = json.load(infile)
    valData = data['val']
    metricData = np.nanmax([epochData[METRIC] for epochData in valData])
    bestFeatMetrics[-1, k] = metricData


# In[5]:


bestAPIndex = np.argmax(bestFeatMetrics)
b, k = np.unravel_index(bestAPIndex, bestFeatMetrics.shape)

if b == (bestFeatMetrics.shape[0]-1):
    PARAMS['features'] = tuple(64 * m for m in (1, 2, 4, 8))
    PARAMS['inChannels'] = 32
else:
    PARAMS['features'] = tuple(BASE_FEATURE[b % len(BASE_FEATURE)] * m for m in (1, 2, 4, 8))
    PARAMS['inChannels'] = STEM_FILTERS[b // len(BASE_FEATURE)]

PARAMS['mkKernals'] = tuple(int(k) for k in MK_KERNALS[k].split("-"))


YLABELS = []
for stem in STEM_FILTERS:
    for baseFeat in BASE_FEATURE:
        YLABELS.append(f'{stem} | {baseFeat}')

YLABELS.append('32 | 64')

fig, ax = plt.subplots(figsize=(COL, COL))
sns.heatmap(bestFeatMetrics, ax=ax, cmap='magma_r', annot=True, fmt='.3f', cbar=False,
            xticklabels=MK_KERNALS, yticklabels=YLABELS)
ax.add_patch(plt.Rectangle((k, b), 1, 1, fill=False, ec="yellow", lw=1.5))
cbar = fig.colorbar(ax.collections[0], ax=ax, label='Peak AP')
cbar.set_ticks([])
# cbar.ax.invert_yaxis() 

path = cf.FIGURES_PATH / 'UNet'
path.mkdir(exist_ok=True)
fig.savefig(path / 'uNet_features.pdf')


# Activation function sweep

# In[6]:


ACTIVATION_FUNC = (nn.ReLU, nn.GELU, nn.Mish)

bestActMetrics = np.zeros((len(ACTIVATION_FUNC), len(ACTIVATION_FUNC)))

def computeActSweep(PARAMS, aenc, adec,filename):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = UNet(PARAMS['inputChannels'], 
                PARAMS['inChannels'],
                PARAMS['outChannels'], 
                PARAMS['pooling'],
                aenc,
                adec,
                PARAMS['features'],
                PARAMS['mkKernals']).to(device)

    trainer = Trainer.Trainer(model,
                            trainLoader,
                            valLoader,
                            Trainer.MeterUNet,
                            PARAMS['criterion'],
                            PARAMS['lr'], 
                            NUM_EPOCHS,
                            trackingMetric=METRIC,
                            metricMinMax='max')

    trainer.run(True, filename, False)

    torch.cuda.empty_cache()

for i, aenc in enumerate(ACTIVATION_FUNC):
    for j, adec in enumerate(ACTIVATION_FUNC):
        filename = f'UNet/ACT_{aenc.__name__}_{adec.__name__}.json'

        (cf.METRICS_PATH / filename).parent.mkdir(exist_ok=True)
        if not Path.is_file(cf.METRICS_PATH / filename) or RERUN:
            print(f'Computing: {filename}')
            computeActSweep(PARAMS, aenc, adec,filename)

        with open(cf.METRICS_PATH / filename, 'r') as infile:
            data = json.load(infile)
        valData = data['val']
        metricData = np.nanmax([epochData[METRIC] for epochData in valData])
        bestActMetrics[i, j] = metricData



# In[7]:


bestAPIndex = np.argmax(bestActMetrics)
e, d = np.unravel_index(bestAPIndex, bestActMetrics.shape)

PARAMS['aenc'] = ACTIVATION_FUNC[e]
PARAMS['adec'] = ACTIVATION_FUNC[d]


LABELS = [act.__name__ for act in ACTIVATION_FUNC]

fig, ax = plt.subplots(figsize=(COL, COL))
sns.heatmap(bestActMetrics, ax=ax, cmap='magma_r', annot=True, fmt='.3f', cbar=False,
            xticklabels=LABELS, yticklabels=LABELS)
ax.add_patch(plt.Rectangle((d, e), 1, 1, fill=False, ec="yellow", lw=1.5))
cbar = fig.colorbar(ax.collections[0], ax=ax, label='Peak AP')
cbar.set_ticks([])
# cbar.ax.invert_yaxis() 

path = cf.FIGURES_PATH / 'UNet'
path.mkdir(exist_ok=True)
fig.savefig(path / 'uNet_act.pdf')


# Cost function sweep

# In[8]:


ALPHAS = np.arange(0.04, 0.15, 0.02)
Ks = np.arange(35, 90, 10)
BETA = 0.4
CRITERION = Cost.TopKFBetaLoss

bestCritMetrics = np.zeros((len(ALPHAS), len(Ks)))

def computeCritSweep(PARAMS, CRITERION, ALPHA, K, filename):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = UNet(PARAMS['inputChannels'], 
                PARAMS['inChannels'],
                PARAMS['outChannels'], 
                PARAMS['pooling'],
                PARAMS['aenc'],
                PARAMS['adec'],
                PARAMS['features'],
                PARAMS['mkKernals']).to(device)

    trainer = Trainer.Trainer(model,
                            trainLoader,
                            valLoader,
                            Trainer.MeterUNet,
                            CRITERION(ALPHA, ce_kwargs={'k':K}, F_kwargs={'beta':BETA}),
                            PARAMS['lr'], 
                            NUM_EPOCHS,
                            trackingMetric=METRIC,
                            metricMinMax='max')

    trainer.run(True, filename, False)

    torch.cuda.empty_cache()

for i, alpha in enumerate(ALPHAS):
    for j, k in enumerate(Ks):
        filename = f'UNet/Crit_{CRITERION.__name__}_{alpha:.2f}_{k:.0f}.json'
        filename2 = f'UNet/Crit_{CRITERION.__name__}_{alpha:.1f}_{k:.0f}.json'

        (cf.METRICS_PATH / filename).parent.mkdir(exist_ok=True)
        if not Path.is_file(cf.METRICS_PATH / filename)or not Path.is_file(cf.METRICS_PATH / filename2) or RERUN:
            print(f'Computing: {filename}')
            computeCritSweep(PARAMS, CRITERION, alpha, k, filename)

        with open(cf.METRICS_PATH / filename, 'r') as infile:
            data = json.load(infile)
        valData = data['val']
        metricData = np.nanmax([epochData[METRIC] for epochData in valData])
        bestCritMetrics[i, j] = metricData


# In[9]:


bestAPIndex = np.argmax(bestCritMetrics)
a, b = np.unravel_index(bestAPIndex, bestCritMetrics.shape)


PARAMS['criterion'] = CRITERION(ALPHAS[a], F_kwargs={'beta': Ks[b]})

fig, ax = plt.subplots(figsize=(COL, COL))
sns.heatmap(bestCritMetrics, ax=ax, cmap='magma_r', annot=True, fmt='.3f', cbar=False,
            yticklabels=[f'{a:.1f}' for a in ALPHAS], xticklabels=[f'{b:.1f}' for b in Ks])
ax.add_patch(plt.Rectangle((b, a), 1, 1, fill=False, ec="yellow", lw=1.5))
cbar = fig.colorbar(ax.collections[0], ax=ax, label='Peak AP')
cbar.set_ticks([])
# cbar.ax.invert_yaxis() 

path = cf.FIGURES_PATH / 'UNet'
path.mkdir(exist_ok=True)
fig.savefig(path / 'uNet_crit_TopK.pdf')


# # Learning rate sweep

# # In[19]:


# LRS = np.logspace(-4, np.log10(2e-3), 6)
# np.append(LRS, PARAMS['lr'])
# NUM_EPOCHS = 40

# bestLrMetrics = np.zeros((len(LRS), NUM_EPOCHS))

# def computeLrSweep(PARAMS, LR, filename):
#     torch.manual_seed(SEED)
#     np.random.seed(SEED)

#     model = UNet(PARAMS['inputChannels'], 
#                 PARAMS['inChannels'],
#                 PARAMS['outChannels'], 
#                 PARAMS['pooling'],
#                 PARAMS['aenc'],
#                 PARAMS['adec'],
#                 PARAMS['features'],
#                 PARAMS['mkKernals']).to(device)

#     trainer = Trainer.Trainer(model,
#                             trainLoader,
#                             valLoader,
#                             Trainer.MeterUNet,
#                             PARAMS['criterion'],
#                             LR, 
#                             NUM_EPOCHS,
#                             trackingMetric=METRIC,
#                             metricMinMax='max')

#     trainer.run(True, filename, False)

#     torch.cuda.empty_cache()

# for i, lr in enumerate(LRS):
#     filename = f'UNet/LR_{float(lr):.4e}.json'

#     (cf.METRICS_PATH / filename).parent.mkdir(exist_ok=True)
#     if not Path.is_file(cf.METRICS_PATH / filename) or RERUN:
#         print(f'Computing: {filename}')
#         computeLrSweep(PARAMS, lr, filename)

#     with open(cf.METRICS_PATH / filename, 'r') as infile:
#         data = json.load(infile)
#     valData = data['val']
#     metricData = [epochData[METRIC] for epochData in valData]

#     bestLrMetrics[i] = metricData


# # In[28]:


# idx = np.argmax(np.mean(bestLrMetrics[:,-3:], axis=1))
# markers = ['v', '^', '<', '>', '8', 's']

# for i in range(len(LRS)):
#     plt.plot(bestLrMetrics[i], 'k-' if idx==i else f'--', alpha=1 if idx == i else 0.5,
#              label=f"{LRS[i]:.1e}")
# path = cf.FIGURES_PATH / 'UNet'
# path.mkdir(exist_ok=True)
# plt.legend()
# # plt.xscale('log')
# plt.savefig(path / 'uNet_lr.pdf')


# # In[15]:


# lr = LRS[2]
# filename = f'UNet/LR_{float(lr):.4e}.json'

# with open(cf.METRICS_PATH / filename, 'r') as infile:
#     data = json.load(infile)
# valData = data['val']
# metricData = [epochData[METRIC] for epochData in valData]
# plt.plot(metricData)
# path = cf.FIGURES_PATH / 'UNet'
# path.mkdir(exist_ok=True)
# plt.vlines(np.argmax(metricData), 0, 0.8)
# print(max(metricData))

# plt.savefig(path / 'uNet_lr2.pdf')


# In[ ]:




