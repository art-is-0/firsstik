import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent

TRAIN_PATH = ROOT / 'oscarSimulator' / 'data' / 'datasets' / 'seed2026' / 'validation.npz'

data = np.load(TRAIN_PATH)
# print(data['counts'].shape)

# print(data['numberOfLabels'], data['numberOfLabels'].shape)

# print(data['labelChannel'], data['labelChannel'].shape)

peakType = data['labelPeakType'][0]

amount_data = {}

print(np.isin(peakType, [0]).sum())

for entry in peakType:
    if entry not in amount_data.keys():
        amount_data[entry] = 1

    else:
        amount_data[entry] += 1

print(amount_data)

# peakIndices = np.isin(data['labelPeakType'], [0,1, 2])
# print(peakIndices)

# print(data['labelChannel'][0])