import numpy as np
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / 'Code' / 'oscarSimulator' / 'data' / 'datasets' / 'seed2026'

class SpectrumDataset(Dataset):
    def __init__(self, countsArray, labelArray, weightArray=None, transform=None, target_transform=None):
        self.counts = torch.from_numpy(countsArray).to(torch.float32)
        self.labels = torch.from_numpy(labelArray).to(torch.float32)
        self.weights = torch.from_numpy(weightArray).to(torch.float32)
        self.transform = transform
        self.target_transform = target_transform

        if self.counts.shape != self.labels.shape:
            raise ValueError('Spectrum and labels are not same dimensions')
        if (self.counts.shape[-1] % 16) != 0:
            raise ValueError('Spectrum is not divisible by 2^4')

        self.counts = torch.unsqueeze(self.counts, 1)
        self.labels = torch.unsqueeze(self.labels, 1)
        self.weights = torch.unsqueeze(self.weights, 1)

    def __len__(self):
        return self.counts.shape[0]

    def __getitem__(self, index):
        counts = self.counts[index]
        labels = self.labels[index]
        weights = self.weights[index]

        if self.transform:
            counts = self.transform(counts)
        if self.target_transform:
            labels = self.target_transform(labels)

        return counts, labels, weights


def load_dataset(labels=(0,1,2), significance=7, gaussian=True, upperClip=10):
    """
    Load the generated spectrum dataset
    
    Args:
        labels (tuple, optional): which peaks to use from labelPeakType. Defaults to (0,1,2).
        significance (int, optional): use peaks over significance. Defaults to 7.
        gaussian (bool, optional): if the peaks are one-hot or gaussian peaks. Defaults to True.
        upperClip (int, optional): upper clip value for weight map. Defaults to 10.

    Returns:
        tuple(Dataloader): training, validation and test dataloaders.
        
    LLM-assisted
    ------------
    Tool: Claude (December 2026)
    Role: Introducing how to add gaussian peaks and weight map
    """

    DATASET_NAMES = ['training', 'validation', 'test']

    DATASETS = {}

    for name in DATASET_NAMES:
        loadedData = np.load(DATASET_PATH / f'{name}.npz')

        countsArray = loadedData['counts']
        labelArray = np.zeros_like(countsArray, dtype=np.float32)
        weightsArray = np.ones_like(labelArray, dtype=np.float32)

        labelSignificance = loadedData['labelSignificance']
        peakMask = np.isin(loadedData['labelPeakType'], labels) & (labelSignificance > significance)
        rows, cols = np.where(peakMask)
        
        if gaussian:
            labelFwhmChannels = loadedData['labelFwhmChannels']
            mu = loadedData['labelChannel'][rows, cols]
            fwhm = labelFwhmChannels[rows, cols]
    
            sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    
            # window of +-5 sigma around each peak, same width for all peaks
            halfWidth = int(np.ceil(5 * sigma.max()))
            offsets = np.arange(-halfWidth, halfWidth + 1)                    # (W,)
            centers = np.round(mu).astype(int)                                # (n_peaks,)
            idx = centers[:, None] + offsets[None, :]                         # (n_peaks, W)
    
            bumps = np.exp(-(idx - mu[:, None]) ** 2 / (2 * sigma[:, None] ** 2)).astype(np.float32)

            # keep only window positions inside the spectrum
            inRange = (idx >= 0) & (idx < countsArray.shape[1])
            rowIdx = np.broadcast_to(rows[:, None], idx.shape)
    
            if name == 'training':
                sigmaRef = sigma.max()
                ratio = np.clip(sigmaRef / sigma, 1, upperClip)
                sigBumps = 1 + (ratio[:, None] - 1) * bumps
                weightsArray = np.ones_like(labelArray)
                np.maximum.at(weightsArray, (rowIdx[inRange], idx[inRange]), sigBumps[inRange])
            
    
            np.maximum.at(labelArray, (rowIdx[inRange], idx[inRange]), bumps[inRange])
        
        else:
            channels = np.round(loadedData['labelChannel'][rows, cols]).astype(int)

            labelArray[rows, channels] = 1.0

        dataset = SpectrumDataset(countsArray, labelArray, weightsArray)
        DATASETS[name] = DataLoader(dataset, batch_size=100, shuffle=True if name == 'training' else False) #if name == 'training' else False

    return DATASETS['training'], DATASETS['validation'], DATASETS['test']


if __name__ == '__main__':
    # trainDataloader, valDataloader, testDataloader = load_dataset([0, 1, 2], 20, True)

    # counts, labels, weights = next(iter(valDataloader))

    # counts = counts[0].squeeze()
    # labels = labels[0].squeeze()
    # weights = weights[0].squeeze()
    # # print(labels.sum())

    # fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10,8))
    # ax1.plot(counts, 'k')
    # ax1.set_yscale('log')
    # # labels = np.nonzero(labels)
    # ax1.vlines(np.isclose(labels, 1.0, 0.01), 1, counts.max(), linestyles='--', alpha=0.3, colors='green')
    # ax2.plot(labels)
    # ax3.plot(weights)
    # plt.savefig(ROOT / 'Figures' / 'spectrum_test.pdf')
    
    
    trainDataloader, valDataloader, testDataloader = load_dataset([0, 1, 2, 3, 4], 12, False)

    fig, axes = plt.subplots(4, 1, figsize=(10,8))

    for ax in axes:
        counts, labels, weights = next(iter(valDataloader))

        counts = counts[0].squeeze()
        labels = labels[0].squeeze()
        weights = weights[0].squeeze()
        # print(labels.sum())


        ax.plot(counts, 'k')
        ax.set_yscale('log')
        labels = np.nonzero(labels)
        ax.vlines(labels, 1, counts.max(), linestyles='-', alpha=0.3, colors='green', linewidths=0.5)
    plt.savefig(ROOT / 'Figures' / 'spectrum_test.pdf')