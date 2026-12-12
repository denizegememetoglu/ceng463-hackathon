"""hackkit: small, readable helpers for the CENG 463 hackathons.

Modules:
    io        load phyphox exports and folders of recordings
    signal    trim, resample, filter, windows, peak counting
    features  per-window time- and frequency-domain features
    models    scikit-learn pipelines and small parameter grids
    evaluate  group-wise cross-validation, model comparison, leakage demo
    plots     the standard figures
    repro     seeds, versions, saving results
"""
from . import evaluate, features, io, models, plots, repro, signal

__all__ = ["evaluate", "features", "io", "models", "plots", "repro", "signal"]
__version__ = "0.1.0"
