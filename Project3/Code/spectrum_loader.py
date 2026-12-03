import numpy as np
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets
from torchvision.transforms import v2

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / 'Code' / 'oscarSimulator' / 'data' / 'datasets' / 'seed2026'

class SpectrumDataset(Dataset):
    def __init__(self, countsArray, labelArray, transform=None, target_transform=None):
        self.counts = torch.from_numpy(countsArray).to(torch.float32)
        self.labels = torch.from_numpy(labelArray).to(torch.float32)
        self.transform = transform
        self.target_transform = target_transform

        if self.counts.shape != self.labels.shape:
            raise ValueError('Spectrum and labels are not same dimensions')
        if (self.counts.shape[-1] % 16) != 0:
            raise ValueError('Spectrum is not divisible by 2^4')

        self.counts = torch.unsqueeze(self.counts, 1)
        self.labels = torch.unsqueeze(self.labels, 1)

    def __len__(self):
        return self.counts.shape[0]

    def __getitem__(self, index):
        counts = self.counts[index]
        labels = self.labels[index]

        if self.transform:
            counts = self.transform(counts)
        if self.target_transform:
            labels = self.target_transform(labels)

        return counts, labels


def load_dataset(labels=(0,1,2)):
    DATASET_NAMES = ['training', 'validation', 'test']

    DATASETS = {}

    for name in DATASET_NAMES:
        loadedData = np.load(DATASET_PATH / f'{name}.npz')

        countsArray = loadedData['counts']
        labelArray = np.zeros_like(countsArray, dtype=np.float32)

        peakMask = np.isin(loadedData['labelPeakType'], labels)
        rows, cols = np.where(peakMask)

        channels = np.round(loadedData['labelChannel'][rows, cols]).astype(int)

        labelArray[rows, channels] = 1.0

        dataset = SpectrumDataset(countsArray, labelArray)
        DATASETS[name] = DataLoader(dataset, batch_size=100, shuffle=True if name == 'training' else False)

    return DATASETS['training'], DATASETS['validation'], DATASETS['test']


if __name__ == '__main__':
    trainDataloader, valDataloader, testDataloader = load_dataset([0])

    counts, labels = next(iter(valDataloader))

    counts = counts[0].squeeze()
    labels = labels[0].squeeze()
    print(labels.sum())

    plt.plot(counts, 'k')
    labels = np.nonzero(labels)
    plt.vlines(labels, counts.min(), counts.max(), linestyles='--', alpha=0.3, colors='green')
    plt.yscale('log')
    plt.show()