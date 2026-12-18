# Imports
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
import os
import json
from pathlib import Path

import mlflow
import optuna
import sys

import uNetConfig as cf
import utils as u
from UNet import UNet

# for p in (str(cf.UNET_DIR), str(cf.GEN_DIR), str(cf.CODE_DIR)):
#     if p not in sys.path:
#         sys.path.insert(0, p)

import Cost  
from data.datasets import loadSimulatedSplit
from models.evaluation import evaluatePeakFinder
from models.peakFinder import ExternalProbaPeakFinder

from typing import Literal
from datetime import datetime
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torch.amp import GradScaler, autocast  


device = 'cuda' if torch.cuda.is_available() else 'cpu'
FBeta_metric = Cost.FBetaLoss(beta=cf.FBETA).to(device)

class Meter:
    """Base metric creation class"""
    def update(self, outputs: torch.Tensor, targets: torch.Tensor):
        raise NotImplementedError("Meter Subclass must implement update method")
    
    def createMetrics(self, lossMetric: float) -> dict:
        raise NotImplementedError("Meter Subclass must implement create_metrics method")


class MeterUNet(Meter):
    """
    Class to generalize the creation on metrics for the different neural networks.
    """
    def __init__(self):
        self.fBetaScores = []

    def update(self, outputs: torch.Tensor, targets: torch.Tensor):
        """Takes: logits from output model and targets
        Computes dice and iou scores for the batch and saves them to dicts
        """
        outputs = outputs.float().detach().cpu()
        targets = targets.float().detach().cpu()

        batchFBeta = FBeta_metric(outputs, targets)
        self.fBetaScores.append(batchFBeta.item())

    def getMetrics(self) -> tuple[np.ndarray]:
        meanBeta = np.mean(self.fBetaScores)
        return meanBeta

    def createMetrics(self, lossMetric: float) -> dict:
        meanBeta = self.getMetrics()

        metrics = {
                    "loss": float(lossMetric),
                    'mean_F0.5_loss': float(meanBeta),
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
                 trainLoader,
                 valLoader,
                 meter: Meter,
                 criterion: nn.Module,
                 lr: float,
                 numEpochs: int,
                 startEpoch: int = 0,
                 saveHyperparams: dict | None = None,
                 trackingMetric = 'peak_AP',
                 metricMinMax = 'max',
                 warmupEpochs = 3
                 ):

        # Initialization
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Device : {self.device}")

        # Attributes
        self.startEpoch = startEpoch
        self.phases = ["train", "val"]
        self.numEpochs = numEpochs

        self.dataloaders = {"train" : trainLoader, "val" : valLoader}
        self.metrics = {phase: [] for phase in self.phases}

        folder = f"{type(net).__name__}_{datetime.now().strftime("%Y%m%d_%H%M%S")}"
        self.weightsFolder = cf.WEIGHTS_DIR / folder
        self.metricFile = cf.METRICS_DIR / (folder + '.json') 

        self.saveHyperparams = saveHyperparams
        self.trackingMetric = trackingMetric

        self.meter = meter # expects Meter class, not instance
        self.valRawDataset = loadSimulatedSplit("validation")

        # Attribute methods
        self.net = net.to(self.device)
        self.criterion = criterion
        self.optimizer = optim.AdamW(self.net.parameters(), lr=lr)

        warmup = LinearLR(self.optimizer,
                            start_factor=0.1,          # first epoch runs at 0.1 * lr, then ramps up
                            end_factor=1.0,
                            total_iters=warmupEpochs)
        
        cosine = CosineAnnealingLR(self.optimizer, T_max=numEpochs-warmupEpochs, eta_min=0.05*lr)
        
        self.scheduler = SequentialLR(
                self.optimizer,
                schedulers=[warmup, cosine],
                milestones=[warmupEpochs],        # switch to cosine after the warmup
            )
        
        self.scalar = GradScaler("cuda")

        self._comparatorInitialization(metricMinMax)

    def _comparatorInitialization(self, metricMinMax: Literal["max", "min"] = "max"):
        """
        Creates is_better attribute based on if tracking_metric is a maximum or minimum
        
        LLM-assisted
        ------------
        Tool: Claude Sonnet 4.6 (April 2026)
        Role: Generated the code in the function.
        Modifications: Changed that metric_min_max must equal 'max' and 'min' and changed the comment".
        """
        if metricMinMax == "max":
            self.isBetter = lambda current, best: current > best
            self.bestMetric = -np.inf
        elif metricMinMax == "min":
            self.isBetter = lambda current, best: current < best
            self.bestMetric = np.inf
        else:
            raise ValueError("metric_min_max must be 'min' or 'max'")

    def _saveWeights(self, epochs: int | None = None, final: bool = False):
        """Saves weights for current epoch in a dict in the weights_folder"""
        if epochs is None:
            epochs = self.numEpochs

        weightsFolder = self.weightsFolder
        if final:  
            weightsFolder = cf.WEIGHTS_DIR / f"{type(self.net).__name__}_{datetime.now().strftime("%Y%m%d_%H%M%S")}"

        weightsFolder.mkdir(exist_ok=True)
        # Saves
        torch.save({
                'epoch': epochs,
                'net_state_dict': self.net.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict()
            }, os.path.join(weightsFolder, "trained_weights.pth"))
        
        #Saving hyperparams in txt file.
        self.saveHyperparams["epochs"] = epochs

        with open(os.path.join(weightsFolder, 'hyperparams.txt'), 'w') as f:
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("-" * 30 + "\n")
            f.write(f"Model: {type(self.net).__name__}\n")
            f.write(f"Labels: {cf.LABELS}, Significance: > {cf.SIGNIFICANCE}\n")
            for key, value in self.saveHyperparams.items():
                f.write(f"{key}: {value}\n")

    def _computeLossAndOutputs(self, inputs: torch.Tensor, targets: torch.Tensor, weights=None):
        """Computes loss and outputs for training"""
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)
        if weights is not None:
            weights = weights.to(self.device)
        with autocast('cuda', dtype = torch.bfloat16):
            outputs = self.net(inputs)
            loss = self.criterion(outputs, targets, weights)

        return loss, outputs


    def _doEpoch(self, epoch: int, phase: Literal["train", "val"] = "train"):
        """Computes one epoch for either training or validation and saves metrics"""
        # Setup
        self.net.train() if phase == "train" else self.net.eval()
        meter = self.meter()
        dataloader = self.dataloaders[phase]
        self.optimizer.zero_grad()

        self.allProbs = []
        self.allTargets = []
        
        val_loss = 0.0
        val_steps = 0

        # Main loop
        loop = tqdm(dataloader, total=len(dataloader), leave=False)
        for batch in loop:
            inputs, targets, weights = batch[0], batch[1], batch[2]
            if phase == "train":
                loss, logits = self._computeLossAndOutputs(inputs, targets, weights)
                self.optimizer.zero_grad()

                # Updates weights and bias
                self.scalar.scale(loss).backward()
                self.scalar.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
                self.scalar.step(self.optimizer)
                self.scalar.update()
            else: 
                loss, logits = self._computeLossAndOutputs(inputs, targets)
                self.allProbs.append(logits.float().detach().cpu())
                self.allTargets.append(targets.float().detach().cpu())
                
            val_loss += loss.detach().cpu().numpy()
            val_steps += 1
            # Computes metrics
            meter.update(logits, targets)
            loop.set_description(f"Epoch [{epoch+1}/{self.numEpochs}]")
            loop.set_postfix(loss=loss.item())

        # Creates and saves metrics
        metrics = meter.createMetrics(val_loss / val_steps)
        if phase == 'val':
            self.allProbs = torch.cat(self.allProbs, 0)
            self.allTargets = torch.cat(self.allTargets, 0)
            metrics = self.evaluateValidation()
        self.metrics[phase].append(metrics)
 
        
        return metrics
            

    def run(self, metricSave=True, metricFilename=None, weightSave=True, finalWeightSave=False):
        """Runs the model through all the epoches, while saving weights"""
        for epoch in range(self.startEpoch, self.numEpochs):
            self._doEpoch(epoch, "train")
            with torch.no_grad():
                metrics = self._doEpoch(epoch, "val")
                self.scheduler.step()
                currentMetric = metrics[self.trackingMetric]
                print(f"\n{self.trackingMetric} = {currentMetric}\n")

            if self.isBetter(currentMetric, self.bestMetric):
                self.bestMetric = currentMetric
                
                if weightSave:
                    print(f"\n{'#'*20}\nSaved new checkpoint, epoch={epoch}\n{'#'*20}\n")
                    print(f"{self.trackingMetric} = {currentMetric}")
                    self._saveWeights(epoch)
    
        if finalWeightSave:
            print(f"\n{'#'*20}\nFinal checkpoint, epoch={epoch}\n{'#'*20}\n")
            print(f"{self.trackingMetric} = {currentMetric}")
            self._saveWeights(epoch, True)
    
        self.bestMetric = currentMetric
        if metricSave:  
            self._saveTrainHistory(metricFilename)  

        return self.bestMetric

    def runSearch(self, trial):
        for epoch in range(self.startEpoch, self.numEpochs):
            train_metrics = self._doEpoch(epoch, "train")
            with torch.no_grad():
                metrics = self._doEpoch(epoch, "val")
                self.scheduler.step()

            currentMetric = metrics[self.trackingMetric]
            if self.isBetter(currentMetric, self.bestMetric):
                self.bestMetric = currentMetric
            
            trial.report(currentMetric, step=epoch)
            mlflow.log_metrics({f'val_{k}':v for k, v in metrics.items()} | train_metrics, step=epoch)

            if trial.should_prune():
                mlflow.set_tag("pruned", "true")
                mlflow.log_metric('best_tracked_metric', self.bestMetric)
                raise optuna.TrialPruned()
                
        mlflow.log_metric('best_tracked_metric', self.bestMetric)
        return self.bestMetric

    def output(self, inputs):
        self.net.eval()
        with torch.no_grad():
            inputs = inputs.to(self.device)
            outputs = self.net(inputs)
            
        return nn.Sigmoid()(outputs)
    
    def probabilities(self, dataloader):
        probs = []
        for batch in dataloader:
            inputs = batch[0]
            probs.append(self.output(inputs))
        
        probs = torch.cat(probs, 0).squeeze().cpu().numpy()
        return probs
            
        
    def loadPretrainModel(self, statePath):
        """Load pretrained model"""
        statePath = Path(statePath) / 'trained_weights.pth'
        checkpoint = torch.load(statePath, map_location=self.device, weights_only=True)

        self.net.load_state_dict(checkpoint["net_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.startEpoch = checkpoint['epoch'] + 1

    def _saveTrainHistory(self, filename=None):
        """Saving metrics"""
        try:
            path = self.metricFile
            if filename is not None:
                path = cf.METRICS_DIR / filename
            with open(path, "w") as outfile:
                json.dump(self.metrics, outfile)

        except Exception as e:
            print(f"Failed to save metrics: {e}")
            
    def evaluateValidation(self):
        """Compute exact FBetaLoss (1 - soft F0.5) plus peak-level metrics."""
        FBetaLoss = float(FBeta_metric(self.allProbs, self.allTargets))
        
        valMetrics = {
            "mean_F0.5_loss": FBetaLoss,        # lower is better
            "mean_F0.5_soft": 1.0 - FBetaLoss,  # higher is better
        }
        
        # print( torch.sigmoid(self.allProbs).shape)
        if self.valRawDataset is not None:
            adapter = ExternalProbaPeakFinder(
                torch.sigmoid(self.allProbs).squeeze()
            )
            peakRes = evaluatePeakFinder(
                adapter,
                self.valRawDataset,
                minSignificance=float(cf.SIGNIFICANCE),
                allowedPeakTypes=cf.LABELS,
                computeChannelCurves=False
            )
            valMetrics.update({
                "peak_F0.5": float(peakRes["meanFBeta"]),
                "peak_F1": float(peakRes["meanF1"]),
                "peak_precision": float(peakRes["meanPrecision"]),
                "peak_recall": float(peakRes["meanRecall"]),
                "peak_AP": float(peakRes["peakAp"]),
                "precision_at_3": float(peakRes["precisionAt3"]),
                "cal_ready_rate": float(peakRes["calReadyRate"]),
                'maeChannels' : float(peakRes['maeChannels']),
                # 'seMaeChannels' : float(peakRes['seMaeChanels']),
            })
            
        return valMetrics


def createUNet(PARAMS):
    model = UNet(PARAMS['inputChannels'], 
            PARAMS['inChannels'], 
            PARAMS['outChannels'], 
            PARAMS['pooling'],
            PARAMS['aenc'],
            PARAMS['adec'],
            PARAMS['features'],
            PARAMS['mkKernals'])
    
    return model

def createTrainer(model, PARAMS, meter=None, trainLoader=None, valLoader=None, metric='peak_AP'):
    
    HYPERPARAMETERS = u.createHyperparameters(PARAMS)
    # Trainer
    trainer = Trainer(model, 
                      trainLoader,
                      valLoader,
                      meter,
                      PARAMS["criterion"],
                      PARAMS['lr'],
                      PARAMS.get('maxEpochs', 100),
                      saveHyperparams=HYPERPARAMETERS,
                      trackingMetric=metric,
                      startEpoch=PARAMS.get('epochs', 0)
                      )
    return trainer

def main():
    from spectrum_loader import load_dataset

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    trainLoader, valLoader, _= load_dataset(cf.LABELS, cf.SIGNIFICANCE, True)

    model = createUNet(cf.PARAMS).to(device)
    
    trainer = createTrainer(model, cf.PARAMS, MeterUNet, trainLoader,
                            valLoader, cf.METRIC)
    
    trainer.run(metricSave=cf.METRICSAVE, metricFilename=cf.METRICSFILENAME, weightSave=cf.WEIGHTSSAVE, finalWeightSave=cf.FINALWEIGHTSAVE)


if __name__ == '__main__':
    main()