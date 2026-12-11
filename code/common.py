"""Shared helpers for the AR/VR revision experiments."""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(ROOT, "figs")
SEED = 20260728

for _d in (RESULTS, FIGS):
    os.makedirs(_d, exist_ok=True)


def load_dutch():
    """ARETE Pilot-3 Dutch student social-skills file (the file used in v1)."""
    p = os.path.join(DATA, "arete", "Pilot 3 Dutch Data Student Social Skills.csv")
    d = pd.read_csv(p, sep=";", encoding="utf-8-sig", decimal=",", low_memory=False)
    d.columns = [c.strip().lstrip("﻿") for c in d.columns]
    return d.replace(99, np.nan)


def load_def():
    """ARETE Pilot-3 definitive pooled student questionnaire file (IT + NL)."""
    p = os.path.join(DATA, "arete", "st_questionnaires_def.csv")
    d = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
    d.columns = [c.strip() for c in d.columns]
    return d


def block(cols, prefix, suffix):
    return [c for c in cols if c.lower().startswith(prefix.lower()) and c.endswith(suffix)]


def dump(obj, name):
    p = os.path.join(RESULTS, name)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=float)
    print(f"[wrote] {p}")
    return p


def boot_ci(vals, n=10000, alpha=0.05, rng=None):
    rng = rng or np.random.default_rng(SEED)
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return (np.nan, np.nan)
    idx = rng.integers(0, len(vals), size=(n, len(vals)))
    means = vals[idx].mean(axis=1)
    return (float(np.percentile(means, 100 * alpha / 2)),
            float(np.percentile(means, 100 * (1 - alpha / 2))))
