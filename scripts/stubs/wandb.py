"""No-op stand-in for wandb, so the paper's scripts run offline without the package."""
_history = []
def init(*args, **kwargs):
    return None
def log(d, *args, **kwargs):
    _history.append(dict(d))
