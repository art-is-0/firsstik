# Imports
import torch
import torch.nn as nn

import mlflow
import optuna

from firsstik.Project3.Code.uNet.uNetConfig import WEIGHTS_PATH, METRICS_PATH
import Trainer
from UNet import UNet

from spectrum_loader import load_dataset
import Cost

train_dataloader, val_dataloader, _= load_dataset((0, 1, 2), 7)
train_loader = train_dataloader
val_loader = val_dataloader


def objective(trial: optuna.Trial) -> float:
    # 1. Sample hyperparameters
    torch.cuda.empty_cache()
    params = {
        # "lr": trial.suggest_float("lr", 5e-6, 1e-4, log=True),
        'lr' : 4.6-5,
        'base': 16,
        'base_features' : 64,
        'mk_kernels': '3-9-21',
        'pooling' : 'avg',
        
        'k' : 50,
        'alpha':0.1,
        # 'k' : trial.suggest_int('k', 10, 50, step=5),
        # 'alpha': trial.suggest_float("alpha", 0.1, 0.9, step=0.1),
        # 'base': trial.suggest_categorical('base', [8, 16]),
        # "base_features": trial.suggest_categorical("base_features", [64, 16, 32]),
        # "mk_kernels": trial.suggest_categorical("mk_kernels", ["3-7-15", "1-3-7", "3-9-21", '1-3-5', '3-7', '1-3-7-15', '5-7', '1-3']),
        # 'pooling': trial.suggest_categorical('pooling', ['max', 'avg']),
        'aenc' : trial.suggest_categorical('aenc', ['relu', 'gelu', 'relu6', 'mish']),
        'adec' : trial.suggest_categorical('adec', ['relu', 'gelu', 'relu6', 'mish']),   
    }
    
    pools = {'max': nn.MaxPool1d, 'avg': nn.AvgPool1d}
    act = {'relu':nn.ReLU, 'gelu':nn.GELU, 'relu6':nn.ReLU6, 'mish': nn.Mish}
    kernels = tuple(int(k) for k in params["mk_kernels"].split("-"))
    features = tuple(params['base_features'] * m for m in (1, 2, 4, 6, 8))
    # 2. One nested MLflow run per trial
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
        mlflow.log_params(params)

        model = UNet(1, 
                     params['base'], 
                     1, 
                     pools[params['pooling']],
                     [act[params['aenc']]]*5,
                     [act[params['adec']]]*4,
                     features,
                     kernels).to(device)
        
        trainer = Trainer.Trainer(model, 
                            train_loader,
                            val_loader,
                            Trainer.MeterUNet,
                            Cost.TopKFBetaLoss(params['alpha'], {'k': params['k']},{'beta':0.5}),
                            4.6e-05,
                            20)
        best_val = trainer.runSearch(trial)
        
        return best_val


if __name__ == "__main__":
    mlflow.set_experiment("gamma-peaks-unet")

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10),
        study_name="unet_new",
        storage="sqlite:///optuna.db",   # lets you resume and inspect later
        load_if_exists=True,
    )

    with mlflow.start_run(run_name="optimize_shape"):   # parent run
        study.optimize(objective, n_trials=20)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_value", study.best_value)