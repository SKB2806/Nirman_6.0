
"""Experimental ML inference service for AlarmSense.

Loads experimental Isolation Forest, PCA, Random Forest and XGBoost
artifacts without modifying the production PredictorService.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.services.features import extract_single_window


DEFAULT_EXPERIMENTAL_DIR = (
    Path(__file__).resolve().parents[2]
    / "artifacts"
    / "experimental_ml"
)


class ExperimentalMLService:

    def __init__(self, artifacts_dir=DEFAULT_EXPERIMENTAL_DIR):
        self.artifacts_dir = Path(artifacts_dir)

        required_files = [
            "metadata.json",
            "isolation_forest.joblib",
            "pca.joblib",
            "random_forest.joblib",
            "xgboost.joblib",
            "normal_feature_scaler.joblib",
        ]

        missing = [
            name for name in required_files
            if not (self.artifacts_dir / name).is_file()
        ]

        if missing:
            raise FileNotFoundError(
                f"Missing experimental ML artifacts: {missing}"
            )

        with open(
            self.artifacts_dir / "metadata.json",
            "r",
            encoding="utf-8",
        ) as file:
            self.metadata = json.load(file)

        self.window_size = int(self.metadata["window_size"])
        self.sensor_columns = self.metadata["sensor_columns"]
        self.feature_names = self.metadata["feature_names"]

        self.index_to_fault = {
            int(index): int(fault)
            for index, fault in self.metadata["index_to_fault"].items()
        }

        # Isolation Forest was saved as a sklearn model.
        self.isolation_forest = joblib.load(
            self.artifacts_dir / "isolation_forest.joblib"
        )

        # PCA was saved as a dictionary.
        pca_saved = joblib.load(
            self.artifacts_dir / "pca.joblib"
        )
        self.pca = pca_saved["model"]
        self.pca_threshold = float(
            pca_saved["error_threshold"]
        )

        # Random Forest was saved as a sklearn model.
        self.random_forest = joblib.load(
            self.artifacts_dir / "random_forest.joblib"
        )

        # XGBoost was saved as a dictionary.
        xgb_saved = joblib.load(
            self.artifacts_dir / "xgboost.joblib"
        )
        self.xgboost = xgb_saved["model"]

        # Only anomaly detectors use this scaler.
        self.scaler = joblib.load(
            self.artifacts_dir / "normal_feature_scaler.joblib"
        )

        expected_features = len(self.sensor_columns) * 6

        if len(self.feature_names) != expected_features:
            raise ValueError(
                "Metadata feature count does not match sensor columns."
            )

        self.available = True

    def _extract_features(self, rows):
        if len(rows) < self.window_size:
            raise ValueError(
                f"At least {self.window_size} rows are required."
            )

        frame = pd.DataFrame(rows)

        missing = [
            column for column in self.sensor_columns
            if column not in frame.columns
        ]

        if missing:
            raise ValueError(
                f"Missing sensor columns: {missing}"
            )

        frame = frame[self.sensor_columns].apply(
            pd.to_numeric,
            errors="raise",
        )

        values = frame.to_numpy(dtype=np.float64)

        if not np.isfinite(values).all():
            raise ValueError(
                "Sensor data contains NaN or infinite values."
            )

        features = extract_single_window(
            frame,
            sensor_cols=self.sensor_columns,
            window_size=self.window_size,
        )

        if features.shape[1] != len(self.feature_names):
            raise ValueError(
                "Extracted feature count does not match training metadata."
            )

        return features

    def detect_anomalies(self, rows):
        features = self._extract_features(rows)

        scaled = self.scaler.transform(features)

        # sklearn Isolation Forest: -1 = anomaly, 1 = normal.
        isolation_raw = int(
            self.isolation_forest.predict(scaled)[0]
        )

        isolation_score = float(
            -self.isolation_forest.score_samples(scaled)[0]
        )

        isolation_prediction = (
            1 if isolation_raw == -1 else 0
        )

        # PCA reconstruction error.
        reconstructed = self.pca.inverse_transform(
            self.pca.transform(scaled)
        )

        reconstruction_error = float(
            np.mean(np.square(scaled - reconstructed))
        )

        pca_prediction = int(
            reconstruction_error > self.pca_threshold
        )

        return {
            "isolation_forest": {
                "prediction": isolation_prediction,
                "label": (
                    "Anomaly"
                    if isolation_prediction
                    else "Normal"
                ),
                "anomaly_score": isolation_score,
            },
            "pca": {
                "prediction": pca_prediction,
                "label": (
                    "Anomaly"
                    if pca_prediction
                    else "Normal"
                ),
                "reconstruction_error": reconstruction_error,
                "threshold": self.pca_threshold,
            },
        }

    def classify_faults(self, rows):
        features = self._extract_features(rows)

        results = {}

        classifiers = {
            "random_forest": self.random_forest,
            "xgboost": self.xgboost,
        }

        for name, model in classifiers.items():
            predicted_index = int(
                model.predict(features)[0]
            )

            probabilities = model.predict_proba(features)[0]

            class_indices = [
                int(value) for value in model.classes_
            ]

            ranking = []

            for index, probability in zip(
                class_indices,
                probabilities,
            ):
                fault_id = self.index_to_fault.get(index)

                if fault_id is None:
                    continue

                ranking.append({
                    "fault_id": fault_id,
                    "probability": float(probability),
                })

            ranking.sort(
                key=lambda item: item["probability"],
                reverse=True,
            )

            predicted_fault = self.index_to_fault.get(
                predicted_index
            )

            results[name] = {
                "predicted_class_index": predicted_index,
                "predicted_fault_id": predicted_fault,
                "confidence": float(
                    max(probabilities)
                ),
                "probabilities": ranking,
            }

        return results

    def get_status(self):
        return {
            "available": self.available,
            "window_size": self.window_size,
            "sensor_count": len(self.sensor_columns),
            "feature_count": len(self.feature_names),
            "models": [
                "Isolation Forest",
                "PCA",
                "Random Forest",
                "XGBoost",
            ],
        }
