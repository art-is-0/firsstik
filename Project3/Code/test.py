import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent

TRAIN_PATH = ROOT / 'oscarSimulator' / 'data' / 'datasets' / 'seed2026' / 'training.npz'

data = np.load(TRAIN_PATH)
print(data['counts'].shape)

# print(data['numberOfLabels'], data['numberOfLabels'].shape)

print(data['labelChannel'], data['labelChannel'].shape)

print(data['labelPeakType'], data['labelPeakType'].shape)

# peakIndices = np.isin(data['labelPeakType'], [0,1, 2])
# print(peakIndices)

# print(data['labelChannel'][0])