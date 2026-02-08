"""
ThoughtLink - Feature Extraction for EEG signals
Extracts frequency-domain and time-domain features for Bayesian classification.
"""

import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis, skew
from typing import Dict, Tuple
from modules.config import EEG_SAMPLE_RATE, FREQ_BANDS, N_EEG_CHANNELS


def compute_band_power(
    eeg_window: np.ndarray,
    fs: float = EEG_SAMPLE_RATE,
    bands: Dict[str, Tuple[float, float]] = FREQ_BANDS,
    nperseg: int = 256,
) -> np.ndarray:
    """Compute power spectral density in frequency bands for each channel.
    
    Args:
        eeg_window: (n_timepoints, n_channels) preprocessed EEG
        fs: sampling rate
        bands: dict of {band_name: (low_freq, high_freq)}
        nperseg: FFT window length for Welch's method
    
    Returns:
        features: (n_bands * n_channels,) flattened band power vector
    """
    n_channels = eeg_window.shape[1]
    features = []
    
    for ch in range(n_channels):
        freqs, psd = welch(eeg_window[:, ch], fs=fs, nperseg=nperseg)
        
        for band_name, (low, high) in bands.items():
            band_mask = (freqs >= low) & (freqs <= high)
            band_power = np.trapz(psd[band_mask], freqs[band_mask])
            features.append(band_power)
    
    return np.array(features)


def compute_relative_band_power(
    eeg_window: np.ndarray,
    fs: float = EEG_SAMPLE_RATE,
    bands: Dict[str, Tuple[float, float]] = FREQ_BANDS,
    nperseg: int = 256,
) -> np.ndarray:
    """Band power normalized by total power per channel (relative power)."""
    n_channels = eeg_window.shape[1]
    features = []
    
    for ch in range(n_channels):
        freqs, psd = welch(eeg_window[:, ch], fs=fs, nperseg=nperseg)
        total_power = np.trapz(psd, freqs)
        
        if total_power < 1e-12:
            total_power = 1.0
        
        for band_name, (low, high) in bands.items():
            band_mask = (freqs >= low) & (freqs <= high)
            band_power = np.trapz(psd[band_mask], freqs[band_mask])
            features.append(band_power / total_power)
    
    return np.array(features)


def compute_time_domain_features(eeg_window: np.ndarray) -> np.ndarray:
    """Extract statistical time-domain features per channel.
    
    Features per channel: mean, std, variance, kurtosis, skewness,
    peak-to-peak, RMS, zero-crossing rate.
    """
    n_channels = eeg_window.shape[1]
    features = []
    
    for ch in range(n_channels):
        signal = eeg_window[:, ch]
        
        features.extend([
            np.mean(signal),
            np.std(signal),
            np.var(signal),
            kurtosis(signal),
            skew(signal),
            np.ptp(signal),                          # peak-to-peak
            np.sqrt(np.mean(signal ** 2)),            # RMS
            np.sum(np.diff(np.sign(signal)) != 0),   # zero-crossings
        ])
    
    return np.array(features)


def compute_asymmetry_features(
    eeg_window: np.ndarray,
    fs: float = EEG_SAMPLE_RATE,
    bands: Dict[str, Tuple[float, float]] = FREQ_BANDS,
) -> np.ndarray:
    """Compute hemispheric asymmetry in band power.
    
    Key for motor imagery: left vs right hemisphere differences.
    Channels: [AFF6(R), AFp2(R), AFp1(L), AFF5(L), FCz(C), CPz(C)]
    
    Asymmetry = log(right) - log(left) for paired channels.
    """
    features = []
    
    # Channel pairs: (right_idx, left_idx)
    pairs = [
        (0, 3),  # AFF6 (right) vs AFF5 (left)
        (1, 2),  # AFp2 (right) vs AFp1 (left)
    ]
    
    for ch_r, ch_l in pairs:
        freqs_r, psd_r = welch(eeg_window[:, ch_r], fs=fs, nperseg=256)
        freqs_l, psd_l = welch(eeg_window[:, ch_l], fs=fs, nperseg=256)
        
        for band_name, (low, high) in bands.items():
            band_mask = (freqs_r >= low) & (freqs_r <= high)
            power_r = np.trapz(psd_r[band_mask], freqs_r[band_mask])
            power_l = np.trapz(psd_l[band_mask], freqs_l[band_mask])
            
            # Log asymmetry (positive = more right activation)
            asym = np.log(power_r + 1e-12) - np.log(power_l + 1e-12)
            features.append(asym)
    
    return np.array(features)


def extract_all_features(eeg_window: np.ndarray) -> np.ndarray:
    """Extract complete feature vector from a preprocessed EEG window.
    
    Combines: band power + relative band power + time domain + asymmetry.
    
    Returns:
        1D feature vector
    """
    feat_bp = compute_band_power(eeg_window)
    feat_rbp = compute_relative_band_power(eeg_window)
    feat_td = compute_time_domain_features(eeg_window)
    feat_asym = compute_asymmetry_features(eeg_window)
    
    return np.concatenate([feat_bp, feat_rbp, feat_td, feat_asym])


def extract_features_batch(X: np.ndarray) -> np.ndarray:
    """Extract features for all samples.
    
    Args:
        X: (n_samples, n_timepoints, n_channels)
    
    Returns:
        features: (n_samples, n_features)
    """
    features = []
    for i in range(X.shape[0]):
        feat = extract_all_features(X[i])
        features.append(feat)
    
    return np.array(features)


def get_feature_names() -> list:
    """Return human-readable feature names for interpretability."""
    from modules.config import EEG_CHANNELS
    
    names = []
    
    # Band power
    for ch in EEG_CHANNELS:
        for band in FREQ_BANDS:
            names.append(f"bp_{ch}_{band}")
    
    # Relative band power
    for ch in EEG_CHANNELS:
        for band in FREQ_BANDS:
            names.append(f"rbp_{ch}_{band}")
    
    # Time domain
    td_feats = ["mean", "std", "var", "kurtosis", "skew", "ptp", "rms", "zcr"]
    for ch in EEG_CHANNELS:
        for feat in td_feats:
            names.append(f"td_{ch}_{feat}")
    
    # Asymmetry
    pairs = ["AFF6_AFF5", "AFp2_AFp1"]
    for pair in pairs:
        for band in FREQ_BANDS:
            names.append(f"asym_{pair}_{band}")
    
    return names
