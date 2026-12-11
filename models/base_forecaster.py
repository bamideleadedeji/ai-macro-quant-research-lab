from abc import ABC, abstractmethod
import numpy as np
import pandas as pd

class BaseForecaster(ABC):
    """Unified institutional forecaster interface supporting point predictions & prediction intervals."""

    name: str = "BaseForecaster"
    family: str = "abstract"

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseForecaster":
        pass

    @abstractmethod
    def predict_with_intervals(self, X: pd.DataFrame, alpha: float = 0.10) -> pd.DataFrame:
        """Returns DataFrame with columns ['y_pred', 'lower', 'upper'] aligned to X.index."""
        pass
