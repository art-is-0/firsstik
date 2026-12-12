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
    try:
        return ast.literal_eval(text)       # safe: only literals, no code execution
    except (ValueError, SyntaxError):
        return text


def _lookup(module, name: str, key: str):
    cls = getattr(module, name, None)
    if not (isinstance(cls, type)):
        raise ValueError(f"{key}: '{name}' not found in {module.__name__}")
    return cls


def loadParams(source, criterion_module=None) -> dict:
    """
    source: the saved text itself (multi-line) or a path to a file holding it.
    criterion_module: the module that defines your loss classes (e.g. Cost).
    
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
    if criterion_module is not None and "criterion" in params:
        criterion = _lookup(criterion_module, params["criterion"], "criterion")(params['alpha'], F_kwargs={'beta': params['beta']})
        if 'TopKFBetaLoss' in criterion.__name__ and 'k' in params:
            params['criterion'] = criterion(params['beta'], {'k': params['k']}, {'beta': params['beta']})
        else:
            params['criterion'] = criterion(params['beta'], {'beta': params['beta']})

    return params

