"""Reproducibility: fixed seeds and a saved record of every run."""
from __future__ import annotations

import json
import os
import platform
import random
from datetime import datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "seaborn", "lightgbm")


def seed_everything(seed: int = 42) -> int:
    """Seed Python and NumPy. scikit-learn models still need random_state=seed explicitly."""
    os.environ["PYTHONHASHSEED"] = str(seed)  # only affects subprocesses started from here
    random.seed(seed)
    np.random.seed(seed)
    return seed


def versions() -> dict[str, str]:
    """Python and package versions, so a result can be reproduced with the same software."""
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "not installed"
    return out


def save_run(config: dict, tables: dict[str, pd.DataFrame] | None = None, root: str | Path = "results",
             figures: dict | None = None) -> Path:
    """Write config.json, versions.json, <name>.csv tables and <name>.png figures to results/<timestamp>/."""
    out = Path(root) / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str))
    (out / "versions.json").write_text(json.dumps(versions(), indent=2))
    for name, table in (tables or {}).items():
        table.to_csv(out / f"{name}.csv", index=False)
    for name, fig in (figures or {}).items():
        fig.savefig(out / f"{name}.png", dpi=120, bbox_inches="tight")
    return out
