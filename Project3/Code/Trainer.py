# Imports
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
import os
import json

import mlflow
import optuna

from typing import Literal
from Cost import FBetaLoss
from datetime import datetime

from torch.optim.lr_scheduler import CosineAnnealingLR 
from torch.amp import GradScaler, autocast  

from config import WEIGHTS_PATH, METRICS_PATH


device = 'cuda' if torch.cuda.is_available() else 'cpu'
FBeta_metric = FBetaLoss(beta=0.5).to(device)

class Meter:
    """Base metric creation class"""
    def update(self, outputs: torch.Tensor, targets: torch.Tensor):
        raise NotImplementedError("Meter Subclass must implement update method")
    
    def create_metrics(self, loss_metric: float) -> dict:
        raise NotImplementedError("Meter Subclass must implement create_metrics method")


class MeterUNet(Meter):
    """
    Class to generalize the creation on metrics for the different neural networks.
    """
    def __init__(self):
        self.dice_scores = []

    def update(self, outputs: torch.Tensor, targets: torch.Tensor):
        """Takes: logits from output model and targets
        Computes dice and iou scores for the batch and saves them to dicts
        """
        outputs = outputs.float().detach().cpu()
        targets = targets.float().detach().cpu()

        batch_dice = FBeta_metric(outputs, targets)
        self.dice_scores.append(batch_dice.item())

    def get_metrics(self) -> tuple[np.ndarray]:
        mean_dice = np.mean(self.dice_scores)
        return mean_dice

    def create_metrics(self, loss_metric: float) -> dict:
        mean_dice = self.get_metrics()

        metrics = {
                    "loss": loss_metric,
                    'mean_F0.5': mean_dice,
                }            

        return metrics 

class Trainer:
    """
    Factory for training proccess.

    Attributes
    ----------
    net: nn.Module
        UNet model
    criterion: nn.Module
        Initialized cost function
    optimizer : torch.optim.AdamW
        Initialized AdamW optimizer
    scheduler : torch.optim.lr_scheduler.CosineAnnealingLR
        Initialized CosineAnnealingLR scheduler
    scalar : torch.amp.GradScalar
        GradScalar for scaling of loss
    meter : Meter
        Meter class to generate metrics for current model
    phases : list
        List with train and validation phases
    best_accuracy : float
        Best accuracy for tracking_metric
    num_epochs : int
        Number of epoches to run to
    metrics : dict
        Stores metric for each phase
    dataloaders : dict
        Datasets for each phase
    
    Methods
    -------
    run()
        Runs number of epoches specified by start_epoch and num_epochs and saves weights and metrics
    run_ray()
        Runs number of epoches specified by start_epoch and num_epochs and saves final weights and reports metrics to tune
    load_pretrain_model(state_path: str)
        Loads pretrained model from weights
    """
    def __init__(self,
                 net: nn.Module,
                 train_loader,
                 val_loader,
                 meter: Meter,
                 criterion: nn.Module,
                 lr: float,
                 num_epochs: int,
                 start_epoch: int = 0,
                 save_hyperparams: dict | None = None,
                 tracking_metric = 'mean_F0.5',
                 metric_min_max = 'min'
                 ):

        # Initialization
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Device : {self.device}")

        # Attributes
        self.start_epoch = start_epoch
        self.phases = ["train", "val"]
        self.num_epochs = num_epochs

        self.dataloaders = {"train" : train_loader, "val" : val_loader}
        self.metrics = {phase: [] for phase in self.phases}

        self.weights_folder = WEIGHTS_PATH / f"{type(net).__name__}_{datetime.now().strftime("%Y%m%d_%H%M%S")}"

        self.save_hyperparams = save_hyperparams
        self.tracking_metric = tracking_metric

        self.meter = meter # expects Meter class, not instance

        # Attribute methods
        self.net = net.to(self.device)
        self.criterion = criterion
        self.optimizer = optim.AdamW(self.net.parameters(), lr=lr)

        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=num_epochs, eta_min=1e-4)
        self.scalar = GradScaler("cuda")

        self._comparator_initialization(metric_min_max)

    def _comparator_initialization(self, metric_min_max: Literal["max", "min"] = "max"):
        """
        Creates is_better attribute based on if tracking_metric is a maximum or minimum
        """
        if metric_min_max == "max":
            self.is_better = lambda current, best: current > best
            self.best_accuracy = -np.inf
        elif metric_min_max == "min":
            self.is_better = lambda current, best: current < best
            self.best_accuracy = np.inf
        else:
            raise ValueError("metric_min_max must be 'min' or 'max'")

    def _save_weights(self, epochs: int | None = None, final: bool = False):
        """Saves weights for current epoch in a dict in the weights_folder"""
        if epochs is None:
            epochs = self.num_epochs

        weights_folder = self.weights_folder
        if final:  
            weights_folder = WEIGHTS_PATH / f"{type(self.net).__name__}_{datetime.now().strftime("%Y%m%d_%H%M%S")}"

        # Checks if folder exists
        os.makedirs(weights_folder, exist_ok=True)
        
        # Saves
        torch.save({
                'epoch': epochs,
                'net_state_dict': self.net.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict()
            }, os.path.join(weights_folder, "trained_weights.pth"))
        
        #Saving hyperparams in txt file.
        self.save_hyperparams["Epochs"] = epochs

        with open(os.path.join(weights_folder, 'hyperparams.txt'), 'w') as f:
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("-" * 30 + "\n")
            for key, value in self.save_hyperparams.items():
                f.write(f"{key}: {value}\n")

    def _compute_loss_and_outputs(self, inputs: torch.Tensor, targets: torch.Tensor):
        """Computes loss and outputs for training"""
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)
        with autocast('cuda', dtype = torch.bfloat16):
            outputs = self.net(inputs)
            loss = self.criterion(outputs, targets)

        return loss, outputs


    def _do_epoch(self, epoch: int, phase: Literal["train", "val"] = "train"):
        """Computes one epoch for either training or validation and saves metrics"""
        # Setup
        self.net.train() if phase == "train" else self.net.eval()
        meter = self.meter()
        dataloader = self.dataloaders[phase]
        self.optimizer.zero_grad()

        val_loss = 0.0
        val_steps = 0

        # Main loop
        loop = tqdm(dataloader, total=len(dataloader), leave=False)
        for batch in loop:
            inputs, targets = batch[0], batch[1]
            if phase == "train":
                loss, logits = self._compute_loss_and_outputs(inputs, targets)
                self.optimizer.zero_grad()

                # Updates weights and bias
                self.scalar.scale(loss).backward()
                self.scalar.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
                self.scalar.step(self.optimizer)
                self.scalar.update()

                # self.global_step += 1
            else: 
                loss, logits = self._compute_loss_and_outputs(inputs, targets)
                
            val_loss += loss.detach().cpu().numpy()
            val_steps += 1
            # Computes metrics
            meter.update(logits, targets)
            loop.set_description(f"Epoch [{epoch+1}/{self.num_epochs}]")
            loop.set_postfix(loss=loss.item())

        # Creates and saves metrics
        metrics = meter.create_metrics(val_loss / val_steps)
        self.metrics[phase].append(metrics)
        
        return metrics
            

    def run(self):
        """Runs the model through all the epoches, while saving weights"""
        for epoch in range(self.start_epoch, self.num_epochs):
            self._do_epoch(epoch, "train")
            with torch.no_grad():
                metrics = self._do_epoch(epoch, "val")
                self.scheduler.step()
                current_metric = metrics[self.tracking_metric]
                print(f"\n{self.tracking_metric} = {current_metric}\n")

            if self.is_better(current_metric, self.best_accuracy):
                print(f"\n{'#'*20}\nSaved new checkpoint, epoch={epoch}\n{'#'*20}\n")
                print(f"{self.tracking_metric} = {current_metric}")
                self.best_accuracy = current_metric

                self._save_weights(epoch)
    
        print(f"\n{'#'*20}\nSaved final checkpoint, epoch={epoch}\n{'#'*20}\n")
        print(f"{self.tracking_metric} = {current_metric}")
        self.best_accuracy = current_metric
        
        self._save_weights(epoch, True)        

    def run_search(self, trial):
        for epoch in range(self.start_epoch, self.num_epochs):
            train_metrics = self._do_epoch(epoch, "train")
            with torch.no_grad():
                metrics = self._do_epoch(epoch, "val")
                self.scheduler.step()

            current_metric = metrics[self.tracking_metric]
            trial.report(current_metric, step=epoch)
            mlflow.log_metrics({f'val_{k}':v for k, v in metrics} + train_metrics, step=epoch)

            if trial.should_prune():
                raise optuna.TrialPruned()
                


    def load_pretrain_model(self, state_path: str):
        """Load pretrained model"""
        checkpoint = torch.load(state_path, weights_only=True)

        self.net.load_state_dict(checkpoint["net_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.start_epoch = checkpoint['epoch'] + 1

    
    def _save_train_history(self, filename: str):
        """Saving metrics"""
        try:
            path = METRICS_PATH / filename
            with open(path, "w") as outfile:
                json.dump(self.metrics, outfile)

        except Exception as e:
            print(f"Failed to save metrics: {e}")



def BraTS_Learn():
    """Changeable function to run Trainer for BraTS dataset"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    from UNet import UNet
    from spectrum_loader import load_dataset

    train_dataloader, val_dataloader, _= load_dataset((0))
    train_loader = train_dataloader
    val_loader = val_dataloader

    # Model hyperparameters
    input_channels = 1
    in_channels = 16
    out_channels = 1
    pooling = nn.MaxPool1d
    features = (16, 32, 64, 96, 128)
    aenc = [nn.GELU]*len(features)
    adec = [nn.GELU]*(len(features)-1)


    # Training hyperparameters
    criterion = FBetaLoss(beta=0.5)
    lr = 0.0001
    max_epochs = 50
    start_epoch = 0

    # Saving hyperparameters
    hyperparameters = {
            "Loss Function": type(criterion).__name__,
            "Lr" : lr,
            "Activation Function Encoder and Bottleneck": aenc[0].__name__,
            "Activation Function Decoder": adec[0].__name__,
            "Input channels": input_channels,
            "In channels": in_channels,
            "Out channels": out_channels,
            "Features": features,
            "Pooling" : pooling
        }

    # Model
    model = UNet(input_channels, 
                in_channels, 
                out_channels, 
                pooling,
                aenc,
                adec,
                features,
                MK_kernel_sizes=(3,7,15)).to(device)

    # Trainer
    trainer = Trainer(model, 
                      train_loader,
                      val_loader,
                      MeterUNet,
                      criterion,
                      lr,
                      max_epochs,
                      start_epoch=start_epoch,
                      save_hyperparams=hyperparameters)

    # GELU Mish
    # load_path = r"/home/mlproject/ray_results/train_UNet_2026-05-23_16-58-55/train_UNet_af073_00000_0_ActivationDec=ref_ph_16d9e6cf___ref_ph_683b1f3b___ref_ph_568ce765___ref_ph_4099f609___ref_ph_c7ba983e___r_2026-05-23_16-58-55/checkpoint_000000/checkpoint.pt"
    load_path = None

    metrics_filename = f"GELU-GELU_{max_epochs}.json"
    if load_path is not None:
        trainer.load_pretrain_model(load_path)

    trainer.run()
    trainer._save_train_history(metrics_filename)
    print(trainer.metrics)

# Check main
if __name__ == '__main__':
     # This code won't run if this file is imported.
    BraTS_Learn()