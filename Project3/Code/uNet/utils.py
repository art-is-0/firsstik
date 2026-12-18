import ast
from pathlib import Path
import torch.nn as nn

def createHyperparameters(PARAMS: dict):
    """Create hyperparameters for saving"""
    HYPERPARAMETERS = {
            "lr" : PARAMS['lr'],
            "aenc": PARAMS['aenc'].__name__,
            "adec": PARAMS['adec'].__name__,
            "inputChannels": PARAMS['inputChannels'],
            "inChannels": PARAMS['inChannels'],
            "outChannels": PARAMS['outChannels'],
            "features": PARAMS['features'],
            "pooling" : PARAMS['pooling'].__name__,
            'mkKernals' : PARAMS['mkKernals'],
            'beta' : PARAMS['beta'],
            'alpha' : PARAMS['alpha'],
            'maxEpochs' : PARAMS.get('maxEpochs', 1)
        }
    
    if PARAMS.get('k', None) is not None:
        HYPERPARAMETERS['k'] = PARAMS['k']
    
    HYPERPARAMETERS["criterion"] = type(PARAMS['criterion']).__name__
    
    return HYPERPARAMETERS


def _parseValue(text: str):
    """Turn '0.00033' -> float, '(3, 9, 21)' -> tuple, 'Mish' -> 'Mish' (unchanged)."""
    # LLM generated (Claude, Descember 2026)
    try:
        return ast.literal_eval(text)       # safe: only literals, no code execution
    except (ValueError, SyntaxError):
        return text


def _lookup(module, name: str, key: str):
    # LLM generated (Claude, Descember 2026)
    cls = getattr(module, name, None)
    if not (isinstance(cls, type)):
        raise ValueError(f"{key}: '{name}' not found in {module.__name__}")
    return cls


def loadParams(source, criterion_module=None) -> dict:
    """
    source: the saved text itself (multi-line) or a path to a file holding it.
    criterion_module: the module that defines your loss classes (e.g. Cost).
    
    LLM generated (Claude, Descember 2026)
    ---
    Adjusted it to take into account for the different loss functions and parse the correct
    hyperparams in
    """
    source = Path(source) / 'hyperparams.txt'

    params = {}
    with open(source, 'r') as infile:
        for line in infile:
            if not line.strip() or ":" not in line:
                continue
            key, value = line.split(":", 1)  
            params[key.strip()] = _parseValue(value.strip())

    # Names -> classes
    for key in ("aenc", "adec", "pooling"):
        if key in params:
            params[key] = _lookup(nn, params[key], key)

    if "criterion" in params and criterion_module is not None:
        lossClass = _lookup(criterion_module, params["criterion"], "criterion")
        if lossClass.__name__ == "TopKFBetaLoss" and "k" in params:
            params["criterion"] = lossClass(params["alpha"], {"k": params["k"]}, {"beta": params["beta"]})
        else:
            params["criterion"] = lossClass(params["alpha"], {"beta": params["beta"]})

    return params

