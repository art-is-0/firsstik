from pathlib import Path

SEED = 67
K_FOLDS = 5

ROOT = Path(__file__).resolve().parent.parent   # Repo root
FIGURES_PATH = ROOT / "Figures"
RESULTS_PATH = ROOT / "Results"
DATA_PATH = ROOT / "Code" / "Data" / "mnist.npz"
WEIGHTS_PATH = RESULTS_PATH / 'Weights'
METRICS_PATH = RESULTS_PATH / 'Metrics'

FIGURES_PATH.mkdir(exist_ok=True)
RESULTS_PATH.mkdir(exist_ok=True)
WEIGHTS_PATH.mkdir(exist_ok=True)
METRICS_PATH.mkdir(exist_ok=True)