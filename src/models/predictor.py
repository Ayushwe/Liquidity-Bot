"""
Machine Learning Predictive Engine for Liquidity Sweeps vs Runs
Trains a calibrated classifier on empirical pre-event market features
with strict chronological out-of-sample evaluation.
"""

import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score, brier_score_loss

class LiquidityPredictiveModel:
    """
    Predicts live calibrated probabilities:
      P(Sweep | pre-event features)
      P(Run   | pre-event features)
      Uncertainty & confidence score
    """

    def __init__(
        self,
        feature_cols: Optional[List[str]] = None,
        model_path: str = r"d:\Liquidity-Bot\models\liquidity_sweep_model.joblib"
    ):
        self.feature_cols = feature_cols or [
            "approach_velocity_3b",
            "approach_velocity_5b",
            "candle_body_ratio",
            "upper_wick_ratio",
            "lower_wick_ratio",
            "pre_event_rsi",
            "bollinger_bandwidth",
            "atr_compression_ratio",
            "pre_event_volume_ratio"
        ]
        self.model_path = model_path
        self.model = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.05,
            max_depth=5,
            min_samples_leaf=30,
            l2_regularization=1.5,
            random_state=42
        )
        self.is_trained = False

    def train(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None
    ) -> Dict[str, float]:
        """
        Trains model on chronological historical data.
        Target: 1 for SWEEP, 0 for RUN.
        """
        X_train = train_df[self.feature_cols].fillna(0).values
        # label 1 -> Sweep (1), label 2 -> Run (0)
        y_train = (train_df["outcome_label"] == 1).astype(int).values
        
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        metrics = {}
        # Training metrics
        p_train = self.model.predict_proba(X_train)[:, 1]
        metrics["train_roc_auc"] = float(roc_auc_score(y_train, p_train))
        metrics["train_log_loss"] = float(log_loss(y_train, p_train))
        metrics["train_acc"] = float(accuracy_score(y_train, p_train >= 0.5))
        
        # Validation metrics (Out-of-sample)
        if val_df is not None and len(val_df) > 0:
            X_val = val_df[self.feature_cols].fillna(0).values
            y_val = (val_df["outcome_label"] == 1).astype(int).values
            p_val = self.model.predict_proba(X_val)[:, 1]
            
            metrics["roc_auc"] = float(roc_auc_score(y_val, p_val))
            metrics["log_loss"] = float(log_loss(y_val, p_val))
            metrics["accuracy"] = float(accuracy_score(y_val, p_val >= 0.5))
            metrics["brier_score"] = float(brier_score_loss(y_val, p_val))
            
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        joblib.dump({"model": self.model, "features": self.feature_cols}, self.model_path)
        return metrics

    def predict_probabilities(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """
        Outputs calibrated probabilities and uncertainty metrics for inference.
        """
        if not self.is_trained:
            if os.path.exists(self.model_path):
                saved = joblib.load(self.model_path)
                self.model = saved["model"]
                self.feature_cols = saved["features"]
                self.is_trained = True
            else:
                raise RuntimeError("Model is not trained yet.")
                
        X = features_df[self.feature_cols].fillna(0).values
        probs = self.model.predict_proba(X)
        p_run = probs[:, 0]
        p_sweep = probs[:, 1]
        
        # Uncertainty metric: 0.5 means complete uncertainty, 1.0 or 0.0 means high certainty
        confidence = np.abs(p_sweep - 0.5) * 2.0
        
        res = pd.DataFrame({
            "p_sweep": p_sweep,
            "p_run": p_run,
            "confidence": confidence,
            "predicted_regime": np.where(p_sweep >= 0.5, "SWEEP", "RUN")
        }, index=features_df.index)
        
        return res
