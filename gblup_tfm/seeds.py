"""Fold-local random states for the five cohorts in the benchmark."""

from importlib.resources import files
import json
import numpy as np


def model_seeds(cohort, trait, model):
    """Return the study's 5 by 4 seed matrix, or use the caller's generator for new traits."""
    resource = files("gblup_tfm").joinpath("study_seeds.json")
    registry = json.loads(resource.read_text(encoding="utf-8"))
    selected = registry.get(cohort, {}).get(trait)
    if selected is None:
        return None
    states = np.asarray(selected[model], dtype=np.int64)
    if states.shape != (5, 4) or not np.all((0 <= states) & (states < 2**32)):
        raise ValueError("Invalid study seed matrix")
    return states
