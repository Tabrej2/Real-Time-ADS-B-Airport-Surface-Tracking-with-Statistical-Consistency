"""Apply trained reliability model to feature vectors."""
import numpy as np

from .model import TinyMLP


class NormedML:
    def __init__(self, base: TinyMLP, mu: np.ndarray, sd: np.ndarray):
        self.base = base
        self.mu = mu
        self.sd = sd
        # feature set metadata carried from training if present
        self.feature_set = getattr(base, "feature_set", "full")
        self.feature_names = getattr(base, "feature_names", None)

    def predict_log_alpha(self, feat: np.ndarray) -> float:
        x = (feat - self.mu) / self.sd
        return self.base.predict_log_alpha(x)
