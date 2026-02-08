"""
ThoughtLink - Bayesian Classification Models

Two approaches:
1. Bayesian Logistic Regression (PyMC) - interpretable, proper posteriors
2. MC Dropout CNN - scalable Bayesian approximation for raw EEG
"""

import numpy as np
import joblib
import json
import os
from typing import Tuple, Dict, Optional

# ============================================================================
# 1. Bayesian Logistic Regression with PyMC
# ============================================================================

def train_bayesian_lr(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_classes: int = 5,
    n_samples_mcmc: int = 1000,
    n_tune: int = 500,
    target_accept: float = 0.9,
    random_seed: int = 42,
) -> dict:
    """Train Bayesian Multinomial Logistic Regression with PyMC.
    
    Uses weakly informative priors on weights.
    Returns posterior samples for prediction.
    
    Args:
        X_train: (n_samples, n_features) feature matrix
        y_train: (n_samples,) integer labels
        n_classes: number of output classes
        n_samples_mcmc: posterior samples to draw
        n_tune: tuning steps for NUTS
        target_accept: target acceptance rate
        random_seed: reproducibility
    
    Returns:
        dict with 'trace', 'model', and metadata
    """
    import pymc as pm
    import arviz as az
    
    n_features = X_train.shape[1]
    print(f"Training Bayesian LR: {X_train.shape[0]} samples, {n_features} features, {n_classes} classes")
    
    with pm.Model() as model:
        # Data
        X_data = pm.Data("X", X_train)
        y_data = pm.Data("y", y_train)
        
        # Priors - weakly informative
        # Shape: (n_features, n_classes-1) for identifiability
        weights = pm.Normal("weights", mu=0, sigma=2, shape=(n_features, n_classes - 1))
        intercept = pm.Normal("intercept", mu=0, sigma=5, shape=(n_classes - 1,))
        
        # Add zero column for reference class
        zeros_w = np.zeros((n_features, 1))
        zeros_i = np.zeros(1)
        
        # Logits
        logits_partial = pm.math.dot(X_data, weights) + intercept
        logits = pm.math.concatenate([logits_partial, pm.math.zeros((X_data.shape[0], 1))], axis=1)
        
        # Likelihood
        p = pm.math.softmax(logits, axis=1)
        y_obs = pm.Categorical("y_obs", p=p, observed=y_data)
        
        # Sample
        trace = pm.sample(
            n_samples_mcmc,
            tune=n_tune,
            target_accept=target_accept,
            random_seed=random_seed,
            return_inferencedata=True,
            progressbar=True,
        )
    
    # Summary
    summary = az.summary(trace, var_names=["intercept"])
    print(f"\nIntercept summary:\n{summary}")
    
    return {
        "trace": trace,
        "model": model,
        "n_features": n_features,
        "n_classes": n_classes,
    }


def predict_bayesian_lr(
    X_new: np.ndarray,
    trace,
    n_classes: int = 5,
    n_posterior_samples: int = 200,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict with uncertainty using posterior samples.
    
    Args:
        X_new: (n_samples, n_features)
        trace: ArviZ InferenceData from training
        n_classes: number of classes
        n_posterior_samples: how many posterior draws to use
    
    Returns:
        y_pred: (n_samples,) predicted class (mode of posterior)
        y_prob: (n_samples, n_classes) mean posterior probabilities
        y_uncertainty: (n_samples,) predictive entropy
    """
    # Extract posterior samples
    weights_samples = trace.posterior["weights"].values  # (chains, draws, features, classes-1)
    intercept_samples = trace.posterior["intercept"].values  # (chains, draws, classes-1)
    
    # Flatten chains
    n_chains, n_draws = weights_samples.shape[:2]
    weights_flat = weights_samples.reshape(-1, *weights_samples.shape[2:])
    intercept_flat = intercept_samples.reshape(-1, *intercept_samples.shape[2:])
    
    # Subsample for speed
    total = weights_flat.shape[0]
    indices = np.random.choice(total, min(n_posterior_samples, total), replace=False)
    
    # Compute probabilities for each posterior sample
    all_probs = []
    for idx in indices:
        w = weights_flat[idx]   # (features, classes-1)
        b = intercept_flat[idx] # (classes-1,)
        
        logits_partial = X_new @ w + b  # (n_samples, classes-1)
        logits = np.concatenate([logits_partial, np.zeros((X_new.shape[0], 1))], axis=1)
        
        # Softmax
        exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        all_probs.append(probs)
    
    all_probs = np.array(all_probs)  # (n_posterior, n_samples, n_classes)
    
    # Mean posterior probabilities
    y_prob = all_probs.mean(axis=0)  # (n_samples, n_classes)
    
    # Predicted class
    y_pred = y_prob.argmax(axis=1)
    
    # Predictive entropy (uncertainty)
    y_uncertainty = -np.sum(y_prob * np.log(y_prob + 1e-12), axis=1)
    
    return y_pred, y_prob, y_uncertainty


def save_bayesian_lr_for_inference(trace, save_dir: str):
    """Save posterior samples as numpy arrays for lightweight inference (no PyMC needed)."""
    os.makedirs(save_dir, exist_ok=True)
    
    weights = trace.posterior["weights"].values
    intercept = trace.posterior["intercept"].values
    
    # Flatten chains
    weights_flat = weights.reshape(-1, *weights.shape[2:])
    intercept_flat = intercept.reshape(-1, *intercept.shape[2:])
    
    np.save(os.path.join(save_dir, "posterior_weights.npy"), weights_flat)
    np.save(os.path.join(save_dir, "posterior_intercept.npy"), intercept_flat)
    print(f"Saved posterior samples to {save_dir}")


def load_and_predict_bayesian_lr(
    X_new: np.ndarray,
    save_dir: str,
    n_classes: int = 5,
    n_posterior_samples: int = 200,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load saved posteriors and predict WITHOUT PyMC dependency."""
    weights_flat = np.load(os.path.join(save_dir, "posterior_weights.npy"))
    intercept_flat = np.load(os.path.join(save_dir, "posterior_intercept.npy"))
    
    total = weights_flat.shape[0]
    indices = np.random.choice(total, min(n_posterior_samples, total), replace=False)
    
    all_probs = []
    for idx in indices:
        w = weights_flat[idx]
        b = intercept_flat[idx]
        
        logits_partial = X_new @ w + b
        logits = np.concatenate([logits_partial, np.zeros((X_new.shape[0], 1))], axis=1)
        
        exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        all_probs.append(probs)
    
    all_probs = np.array(all_probs)
    y_prob = all_probs.mean(axis=0)
    y_pred = y_prob.argmax(axis=1)
    y_uncertainty = -np.sum(y_prob * np.log(y_prob + 1e-12), axis=1)
    
    return y_pred, y_prob, y_uncertainty


# ============================================================================
# 2. MC Dropout CNN (Bayesian Approximation)
# ============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class BayesianEEGNet(nn.Module):
    """Lightweight 1D CNN with MC Dropout for Bayesian uncertainty.
    
    Architecture optimized for:
    - 6 EEG channels
    - ~2250 timepoints (4.5s @ 500Hz)
    - Fast inference (< 50ms target)
    """
    
    def __init__(self, n_channels: int = 6, n_classes: int = 5, dropout_rate: float = 0.3):
        super().__init__()
        
        self.dropout_rate = dropout_rate
        
        # Temporal convolutions
        self.conv1 = nn.Conv1d(n_channels, 32, kernel_size=25, stride=2, padding=12)
        self.bn1 = nn.BatchNorm1d(32)
        self.drop1 = nn.Dropout(dropout_rate)
        
        self.conv2 = nn.Conv1d(32, 64, kernel_size=15, stride=2, padding=7)
        self.bn2 = nn.BatchNorm1d(64)
        self.drop2 = nn.Dropout(dropout_rate)
        
        self.conv3 = nn.Conv1d(64, 64, kernel_size=7, stride=2, padding=3)
        self.bn3 = nn.BatchNorm1d(64)
        self.drop3 = nn.Dropout(dropout_rate)
        
        # Global average pooling + classifier
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.drop_fc = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(64, n_classes)
    
    def forward(self, x):
        """Forward pass. Input: (batch, n_channels, n_timepoints)"""
        x = self.drop1(F.elu(self.bn1(self.conv1(x))))
        x = self.drop2(F.elu(self.bn2(self.conv2(x))))
        x = self.drop3(F.elu(self.bn3(self.conv3(x))))
        
        x = self.gap(x).squeeze(-1)  # (batch, 64)
        x = self.drop_fc(x)
        x = self.fc(x)
        return x
    
    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        n_samples: int = 30,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """MC Dropout inference: N forward passes with dropout active.
        
        Args:
            x: (batch, n_channels, n_timepoints)
            n_samples: number of stochastic forward passes
        
        Returns:
            y_pred: predicted class
            y_prob: mean posterior probabilities
            y_uncertainty: predictive entropy
        """
        self.train()  # Keep dropout active!
        
        all_probs = []
        with torch.no_grad():
            for _ in range(n_samples):
                logits = self.forward(x)
                probs = F.softmax(logits, dim=1)
                all_probs.append(probs.cpu().numpy())
        
        all_probs = np.array(all_probs)  # (n_samples, batch, n_classes)
        y_prob = all_probs.mean(axis=0)
        y_pred = y_prob.argmax(axis=1)
        y_uncertainty = -np.sum(y_prob * np.log(y_prob + 1e-12), axis=1)
        
        return y_pred, y_prob, y_uncertainty


def train_mc_dropout_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray = None,
    y_val: np.ndarray = None,
    n_classes: int = 5,
    n_epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-3,
    dropout_rate: float = 0.3,
    device: str = "cpu",
) -> BayesianEEGNet:
    """Train BayesianEEGNet with standard cross-entropy.
    
    Args:
        X_train: (n_samples, n_timepoints, n_channels) - will be transposed
        y_train: (n_samples,) integer labels
    """
    # Transpose to (n_samples, n_channels, n_timepoints) for Conv1d
    X_t = torch.FloatTensor(X_train.transpose(0, 2, 1)).to(device)
    y_t = torch.LongTensor(y_train).to(device)
    
    model = BayesianEEGNet(
        n_channels=X_train.shape[2],
        n_classes=n_classes,
        dropout_rate=dropout_rate,
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    criterion = nn.CrossEntropyLoss()
    
    dataset = torch.utils.data.TensorDataset(X_t, y_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    best_val_acc = 0
    history = {"train_loss": [], "train_acc": [], "val_acc": []}
    
    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0
        correct = 0
        total = 0
        
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * X_batch.size(0)
            correct += (logits.argmax(1) == y_batch).sum().item()
            total += X_batch.size(0)
        
        scheduler.step()
        train_loss = epoch_loss / total
        train_acc = correct / total
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        
        # Validation
        val_acc = None
        if X_val is not None:
            X_v = torch.FloatTensor(X_val.transpose(0, 2, 1)).to(device)
            y_v = torch.LongTensor(y_val).to(device)
            
            model.eval()
            with torch.no_grad():
                val_logits = model(X_v)
                val_acc = (val_logits.argmax(1) == y_v).float().mean().item()
            history["val_acc"].append(val_acc)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = model.state_dict().copy()
        
        if (epoch + 1) % 10 == 0:
            val_str = f", val_acc={val_acc:.3f}" if val_acc else ""
            print(f"Epoch {epoch+1}/{n_epochs} | loss={train_loss:.4f}, acc={train_acc:.3f}{val_str}")
    
    # Load best model if validation was used
    if X_val is not None and best_val_acc > 0:
        model.load_state_dict(best_state)
        print(f"Loaded best model with val_acc={best_val_acc:.3f}")
    
    model.history = history
    return model
