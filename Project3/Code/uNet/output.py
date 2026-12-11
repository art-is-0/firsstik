# Imports
import torch
import torch.nn as nn

import Cost as cost
from UNet import UNet
from spectrum_loader_copy import load_dataset
import spectrum_loader
from Trainer import Trainer, MeterUNet
import numpy as np
import matplotlib.pyplot as plt


from firsstik.Project3.Code.uNet.uNetConfig import WEIGHTS_PATH, FIGURES_PATH


_, _, peak_test_loader = spectrum_loader.load_dataset((0,1,2), 6)
train_dataloader, val_dataloader, test_dataloader = load_dataset((0, 1, 2), 6)
train_loader = train_dataloader
val_loader = val_dataloader
test_loader = test_dataloader

# Model hyperparameters
input_channels = 1
in_channels = 16
out_channels = 1
pooling = nn.AvgPool1d
features = (64, 128, 256, 384, 512)
aenc = [nn.GELU]*len(features)
adec = [nn.GELU]*(len(features)-1)


# Training hyperparameters
criterion = cost.BCE_FBetaLoss(F_kwargs={'beta':0.5})
lr = 4.6e-05
max_epochs = 40
start_epoch = 0
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = UNet(input_channels, 
            in_channels, 
            out_channels, 
            pooling,
            aenc,
            adec,
            features,
            MK_kernel_sizes=(3,9, 21)).to(device)

# Trainer
trainer = Trainer(model, 
                    train_loader,
                    val_loader,
                    MeterUNet,
                    criterion,
                    lr,
                    max_epochs)

load_path = WEIGHTS_PATH / 'UNet_20261204_143100' / 'trained_weights.pth'
if load_path is not None:
    trainer.loadPretrainModel(load_path)
    


_, peak_labels = next(iter(peak_test_loader))
counts, labels = next(iter(test_loader))
index = 20


spectra = counts[index].unsqueeze(0)
output = trainer.output(spectra)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10,8))
ax1.plot(counts[index].squeeze(), 'k')
ax1.set_yscale('log')
# labels = np.nonzero(labels)
# plt.vlines(labels, counts.min(), counts.max(), linestyles='--', alpha=0.3, colors='green')
print(output[0][0].shape)
ax2.plot(torch.sigmoid(output[0][0]).cpu())

peak_labels = peak_labels[index].squeeze()
print(peak_labels.shape, peak_labels.sum())
peak_labels = np.nonzero(peak_labels)
print(peak_labels)
ax2.vlines(peak_labels, 0, 1, colors='green', alpha=0.5)
plt.savefig(FIGURES_PATH / 'test.pdf')