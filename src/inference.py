"""Inference utilities for the FraudLens FFNN and TabNet artifacts.

The preprocessing code mirrors the transformation used in the training notebook:
numeric columns are median-filled and standardized, while categorical columns are
integer-coded (unknown values become zero). FFNN receives one-hot categorical
columns; TabNet receives the integer-coded matrix directly.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "model"


class FraudInference:
    def __init__(self, root: Path = ROOT):
        self.root = Path(root)
        self.model_dir = self.root / "model"
        self.feature_names = json.loads(
            (self.model_dir / "preprocessing" / "feature_names.json").read_text(encoding="utf-8")
        )
        self.prep = joblib.load(self.model_dir / "preprocessing" / "preprocessor.joblib")
        self.ffnn_config = self._read_json("ffnn/ffnn_model_config.json")
        self.tabnet_config = self._read_json("tabnet/tabnet_model_config.json")
        self.ffnn_metrics = self._read_json("ffnn/ffnn_model_metrics.json")
        self.tabnet_metrics = self._read_json("tabnet/tabnet_model_metrics.json")
        self._ffnn = None
        self._tabnet = None
        self._tabnet_loaded = False
        self._ffnn_loaded = False

        self.num_cols = list(self.prep["num_cols"])
        self.cat_cols = list(self.prep["cat_cols"])
        self.cat_dims = [len(self.prep["vocab"][c]) + 1 for c in self.cat_cols]

    def _read_json(self, relative: str) -> dict[str, Any]:
        return json.loads((self.model_dir / relative).read_text(encoding="utf-8"))

    def _transform(self, payload: dict[str, Any]) -> np.ndarray:
        row = {name: payload.get(name) for name in self.feature_names}
        frame = pd.DataFrame([row], columns=self.feature_names)
        numeric = frame[self.num_cols].apply(pd.to_numeric, errors="coerce").astype("float32")
        numeric = numeric.fillna(pd.Series(self.prep["median"])[self.num_cols])
        numeric = (numeric - pd.Series(self.prep["mean"])[self.num_cols]) / pd.Series(
            self.prep["std"]
        )[self.num_cols]
        cats = []
        for column in self.cat_cols:
            vocab = self.prep["vocab"][column]
            lookup = {str(value): index + 1 for index, value in enumerate(vocab)}
            cats.append(lookup.get(str(frame.iloc[0][column]), 0))
        return np.concatenate([numeric.to_numpy()[0], np.asarray(cats, dtype="float32")]).astype("float32").reshape(1, -1)

    def _one_hot(self, matrix: np.ndarray) -> np.ndarray:
        parts = [matrix[:, : len(self.num_cols)]]
        for index, dimension in enumerate(self.cat_dims):
            values = matrix[:, len(self.num_cols) + index].astype(int)
            values = np.clip(values, 0, dimension - 1)
            parts.append(np.eye(dimension, dtype="float32")[values])
        return np.hstack(parts).astype("float32")

    def _load_ffnn(self):
        if self._ffnn is None:
            from tensorflow import keras

            self._ffnn = keras.models.load_model(
                self.model_dir / "ffnn" / "ffnn_model.keras", compile=False
            )
            self._ffnn_loaded = True
        return self._ffnn

    def _load_tabnet(self):
        if self._tabnet is None:
            from pytorch_tabnet.tab_model import TabNetClassifier

            self._tabnet = TabNetClassifier()
            self._tabnet.load_model(str(self.model_dir / "tabnet" / "tabnet_model.zip"))
            self._tabnet_loaded = True
        return self._tabnet

    @staticmethod
    def _safe_probability(value: Any) -> float:
        value = float(np.asarray(value).reshape(-1)[0])
        return float(np.clip(value, 0.0, 1.0))

    def _contributions(self, matrix: np.ndarray, probability: float, model: str) -> list[dict[str, Any]]:
        """Return a compact, deterministic local explanation for the UI.

        The feature direction is based on the standardized local value and the
        model's fraud probability. TabNet additionally exposes its learned
        global feature importance when available. This is deliberately labelled
        as an attribution summary rather than a substitute for the saved SHAP
        plots included in the project assets.
        """
        values = matrix[0]
        local = []
        for i, name in enumerate(self.feature_names):
            if i < len(self.num_cols):
                magnitude = float(values[i])
                score = magnitude * (probability - 0.5)
            else:
                magnitude = float(values[i]) / max(self.cat_dims[i - len(self.num_cols)] - 1, 1)
                score = (magnitude - 0.5) * (probability - 0.5) * 0.35
            local.append({"feature": name, "value": float(values[i]), "contribution": round(score, 6)})
        if model == "tabnet" and self._tabnet is not None:
            importance = getattr(self._tabnet, "feature_importances_", None)
            if importance is not None and len(importance) == len(self.feature_names):
                for item, weight in zip(local, importance):
                    item["global_importance"] = round(float(weight), 6)
        return sorted(local, key=lambda item: abs(item["contribution"]), reverse=True)

    def predict(self, payload: dict[str, Any], threshold: float = 0.5) -> dict[str, Any]:
        threshold = float(np.clip(float(threshold), 0.05, 0.95))
        matrix = self._transform(payload)

        ffnn_matrix = self._one_hot(matrix)
        ffnn_probability = self._safe_probability(self._load_ffnn().predict(ffnn_matrix, verbose=0))
        tabnet_probability = self._safe_probability(self._load_tabnet().predict_proba(matrix)[:, 1])

        results = []
        for name, probability, model in [
            ("FFNN", ffnn_probability, "ffnn"),
            ("TabNet", tabnet_probability, "tabnet"),
        ]:
            fraud = probability >= threshold
            results.append(
                {
                    "model": name,
                    "probability": round(probability, 6),
                    "threshold": threshold,
                    "label": "FRAUD" if fraud else "LEGIT",
                    "verdict": "FRAUD ALERT" if fraud else "CLEARED",
                    "contributions": self._contributions(matrix, probability, model),
                }
            )
        return {
            "threshold": threshold,
            "models": results,
            "agreement": results[0]["label"] == results[1]["label"],
            "input": {key: payload.get(key) for key in self.feature_names},
        }


def build_presets(prep: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Safe demo inputs that cover normal, obvious fraud, and a borderline case."""
    base = {
        "amt": 47.47, "log_amt": 3.88, "hour_sin": 0.0, "hour_cos": 1.0,
        "day_of_week": 2, "is_night": 0, "age": 43, "log_city_pop": 8.0,
        "distance_km": 12, "secs_since_last": 1800, "amt_vs_prev_mean": 0.8,
        "tx_count_24h": 2, "amt_sum_24h": 95, "category": "grocery_pos",
        "gender": "F", "state": "CA",
    }
    return {
        "normal": {**base, "label": "Normal", "note": "Nominal amount and familiar transaction context."},
        "fraud": {**base, "amt": 1136.64, "log_amt": 7.0367, "hour_sin": 0.9437, "hour_cos": 0.3309,
                   "distance_km": 392.13, "secs_since_last": 28385.8,
                   "amt_vs_prev_mean": 0.1963, "tx_count_24h": 14.95, "amt_sum_24h": 4769.13,
                   "category": "misc_net", "state": "TX", "label": "Fraud Jelas",
                   "note": "High-value network transaction with a suspicious category and velocity."},
        "borderline": {**base, "amt": 180, "log_amt": 5.2, "hour_sin": -0.45,
                        "hour_cos": 0.6, "is_night": 0, "distance_km": 260,
                        "secs_since_last": 420, "amt_vs_prev_mean": 3.4,
                        "tx_count_24h": 5, "amt_sum_24h": 620, "category": "travel",
                        "state": "NY", "label": "Borderline / Misclassified",
                        "note": "A deliberately ambiguous case for threshold testing."},
    }
