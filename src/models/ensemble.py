import numpy as np


class EnsembleWrapper:
    """Average the probabilities of several trained models."""

    def __init__(self, models, weights=None):
        if not models:
            raise ValueError("EnsembleWrapper needs at least one model")
        self.models = list(models)
        if weights is None:
            weights = [1.0] * len(self.models)
        weights = np.asarray(weights, dtype=np.float32)
        self.weights = weights / weights.sum()

    def predict_proba(self, batch):
        probs = None
        for weight, model in zip(self.weights, self.models):
            current = model.predict_proba(batch)
            probs = weight * current if probs is None else probs + weight * current
        return probs

    def __call__(self, batch):
        return self.predict_proba(batch).argmax(axis=1).tolist()
