"""
ThoughtLink - Real-time Inference Pipeline

Handles: preprocessing → feature extraction → Bayesian prediction → 
         confidence thresholding → robot command
"""

import numpy as np
import time
import torch
from typing import Tuple, Dict, Optional
from modules.config import (
    CONFIDENCE_THRESHOLD, MC_DROPOUT_SAMPLES,
    IDX_TO_LABEL, LABEL_TO_COMMAND, MODELS_DIR
)
from modules.preprocessing import preprocess_eeg
from modules.features import extract_all_features


class BayesianInferencePipeline:
    """Unified inference pipeline with uncertainty-aware command generation."""
    
    def __init__(
        self,
        model_type: str = "bayesian_lr",
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        n_mc_samples: int = MC_DROPOUT_SAMPLES,
        models_dir: str = MODELS_DIR,
    ):
        self.model_type = model_type
        self.confidence_threshold = confidence_threshold
        self.n_mc_samples = n_mc_samples
        self.models_dir = models_dir
        self.model = None
        self.scaler = None
        
        # Metrics tracking
        self.inference_times = []
        self.predictions_log = []
    
    def load_model(self):
        """Load trained model from disk."""
        import joblib
        
        # Load scaler if exists
        scaler_path = f"{self.models_dir}/scaler.joblib"
        try:
            self.scaler = joblib.load(scaler_path)
            print(f"Loaded scaler from {scaler_path}")
        except FileNotFoundError:
            print("No scaler found, proceeding without normalization")
        
        if self.model_type == "bayesian_lr":
            # Load posterior samples (no PyMC needed)
            from modules.bayesian_models import load_and_predict_bayesian_lr
            self._posterior_dir = f"{self.models_dir}/bayesian_lr"
            print(f"Loaded Bayesian LR posteriors from {self._posterior_dir}")
            
        elif self.model_type == "mc_dropout":
            from modules.bayesian_models import BayesianEEGNet
            model_path = f"{self.models_dir}/mc_dropout_cnn.pt"
            
            checkpoint = torch.load(model_path, map_location="cpu")
            self.model = BayesianEEGNet(
                n_channels=checkpoint.get("n_channels", 6),
                n_classes=checkpoint.get("n_classes", 5),
                dropout_rate=checkpoint.get("dropout_rate", 0.3),
            )
            self.model.load_state_dict(checkpoint["model_state_dict"])
            print(f"Loaded MC Dropout CNN from {model_path}")
    
    def predict(
        self, eeg_raw: np.ndarray
    ) -> Dict:
        """Full inference: raw EEG → command with uncertainty.
        
        Args:
            eeg_raw: (n_timepoints, n_channels) single EEG chunk or window
        
        Returns:
            dict with prediction, probabilities, uncertainty, command, latency
        """
        t_start = time.time()
        
        # 1. Preprocess
        eeg_processed = preprocess_eeg(eeg_raw)
        
        # 2. Predict based on model type
        if self.model_type == "bayesian_lr":
            y_pred, y_prob, y_uncertainty = self._predict_bayesian_lr(eeg_processed)
        elif self.model_type == "mc_dropout":
            y_pred, y_prob, y_uncertainty = self._predict_mc_dropout(eeg_processed)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        t_end = time.time()
        latency_ms = (t_end - t_start) * 1000
        
        # 3. Apply confidence threshold
        max_prob = y_prob.max()
        predicted_label = IDX_TO_LABEL[int(y_pred)]
        
        if max_prob >= self.confidence_threshold:
            command = LABEL_TO_COMMAND.get(predicted_label, "NO_ACTION")
            action_taken = True
        else:
            command = "NO_ACTION"
            action_taken = False
        
        result = {
            "predicted_class": int(y_pred),
            "predicted_label": predicted_label,
            "probabilities": y_prob.tolist(),
            "max_probability": float(max_prob),
            "uncertainty": float(y_uncertainty),
            "command": command,
            "action_taken": action_taken,
            "confidence_threshold": self.confidence_threshold,
            "latency_ms": latency_ms,
        }
        
        # Track
        self.inference_times.append(latency_ms)
        self.predictions_log.append(result)
        
        return result
    
    def _predict_bayesian_lr(
        self, eeg_processed: np.ndarray
    ) -> Tuple[int, np.ndarray, float]:
        """Bayesian LR prediction on extracted features."""
        from modules.bayesian_models import load_and_predict_bayesian_lr
        
        features = extract_all_features(eeg_processed)
        features = features.reshape(1, -1)
        
        if self.scaler is not None:
            features = self.scaler.transform(features)
        
        y_pred, y_prob, y_unc = load_and_predict_bayesian_lr(
            features,
            save_dir=self._posterior_dir,
            n_posterior_samples=self.n_mc_samples,
        )
        
        return y_pred[0], y_prob[0], y_unc[0]
    
    def _predict_mc_dropout(
        self, eeg_processed: np.ndarray
    ) -> Tuple[int, np.ndarray, float]:
        """MC Dropout CNN prediction on raw preprocessed EEG."""
        # Shape: (1, n_channels, n_timepoints)
        x = torch.FloatTensor(eeg_processed.T).unsqueeze(0)
        
        y_pred, y_prob, y_unc = self.model.predict_with_uncertainty(
            x, n_samples=self.n_mc_samples
        )
        
        return y_pred[0], y_prob[0], y_unc[0]
    
    def get_latency_stats(self) -> Dict:
        """Return latency statistics."""
        if not self.inference_times:
            return {}
        
        times = np.array(self.inference_times)
        return {
            "mean_ms": float(times.mean()),
            "std_ms": float(times.std()),
            "median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "min_ms": float(times.min()),
            "max_ms": float(times.max()),
            "n_predictions": len(times),
        }
