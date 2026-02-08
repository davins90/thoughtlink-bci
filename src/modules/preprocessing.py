"""
ThoughtLink - EEG Preprocessing Pipeline
"""

import numpy as np
import os
import glob
from scipy.signal import butter, filtfilt, iirnotch
from typing import Tuple, List, Dict, Optional
from modules.config import (
    EEG_SAMPLE_RATE, N_EEG_CHANNELS, STIMULUS_ONSET_SEC,
    BANDPASS_LOW, BANDPASS_HIGH, NOTCH_FREQ,
    WINDOW_START_SEC, WINDOW_END_SEC, RAW_DATA_DIR,
    LABEL_TO_IDX
)


def load_chunk(filepath: str) -> dict:
    """Load a single .npz chunk and return structured dict."""
    arr = np.load(filepath, allow_pickle=True)
    label_info = arr["label"].item()
    
    return {
        "eeg": arr["feature_eeg"],            # (7499, 6)
        "nirs": arr["feature_moments"],         # (72, 40, 3, 2, 3)
        "label": label_info["label"],
        "subject_id": label_info["subject_id"],
        "session_id": label_info["session_id"],
        "duration": label_info["duration"],
    }


def load_all_chunks(data_dir: str = RAW_DATA_DIR) -> List[dict]:
    """Load all .npz chunks from directory."""
    files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
    print(f"Found {len(files)} chunks in {data_dir}")
    
    chunks = []
    for f in files:
        try:
            chunk = load_chunk(f)
            chunks.append(chunk)
        except Exception as e:
            print(f"Error loading {f}: {e}")
    
    print(f"Successfully loaded {len(chunks)} chunks")
    return chunks


def bandpass_filter(
    signal: np.ndarray,
    low: float = BANDPASS_LOW,
    high: float = BANDPASS_HIGH,
    fs: float = EEG_SAMPLE_RATE,
    order: int = 4
) -> np.ndarray:
    """Apply bandpass Butterworth filter to EEG signal.
    
    Args:
        signal: (n_samples, n_channels) EEG data
        low: low cutoff frequency
        high: high cutoff frequency
        fs: sampling rate
        order: filter order
    
    Returns:
        Filtered signal, same shape
    """
    nyq = 0.5 * fs
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, signal, axis=0)


def notch_filter(
    signal: np.ndarray,
    freq: float = NOTCH_FREQ,
    fs: float = EEG_SAMPLE_RATE,
    quality: float = 30.0
) -> np.ndarray:
    """Apply notch filter to remove power line noise."""
    b, a = iirnotch(freq, quality, fs)
    return filtfilt(b, a, signal, axis=0)


def extract_window(
    eeg: np.ndarray,
    start_sec: float = WINDOW_START_SEC,
    end_sec: float = WINDOW_END_SEC,
    fs: float = EEG_SAMPLE_RATE
) -> np.ndarray:
    """Extract time window from EEG signal.
    
    Focuses on post-stimulus active motor imagery period.
    """
    start_idx = int(start_sec * fs)
    end_idx = int(end_sec * fs)
    return eeg[start_idx:end_idx, :]


def normalize_channel(signal: np.ndarray) -> np.ndarray:
    """Z-score normalize each channel independently."""
    mean = signal.mean(axis=0, keepdims=True)
    std = signal.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0  # avoid division by zero
    return (signal - mean) / std


def preprocess_eeg(
    eeg: np.ndarray,
    apply_bandpass: bool = True,
    apply_notch: bool = True,
    apply_window: bool = True,
    apply_normalize: bool = True,
) -> np.ndarray:
    """Full preprocessing pipeline for a single EEG chunk.
    
    Args:
        eeg: raw EEG data (n_samples, n_channels)
    
    Returns:
        Preprocessed EEG segment
    """
    x = eeg.copy()
    
    if apply_notch:
        x = notch_filter(x)
    
    if apply_bandpass:
        x = bandpass_filter(x)
    
    if apply_window:
        x = extract_window(x)
    
    if apply_normalize:
        x = normalize_channel(x)
    
    return x


def prepare_dataset(
    chunks: List[dict],
    labels_to_include: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """Preprocess all chunks and return arrays ready for modeling.
    
    Args:
        chunks: list of loaded chunk dicts
        labels_to_include: if provided, filter only these labels
    
    Returns:
        X: (n_samples, n_timepoints, n_channels) preprocessed EEG
        y: (n_samples,) integer labels
        subjects: list of subject_ids (for cross-validation)
        label_names: list of original label strings
    """
    X_list = []
    y_list = []
    subjects = []
    label_names = []
    
    for chunk in chunks:
        label = chunk["label"]
        
        # Filter labels if specified
        if labels_to_include and label not in labels_to_include:
            continue
        
        # Skip if label not in mapping
        if label not in LABEL_TO_IDX:
            continue
        
        try:
            eeg_processed = preprocess_eeg(chunk["eeg"])
            X_list.append(eeg_processed)
            y_list.append(LABEL_TO_IDX[label])
            subjects.append(chunk["subject_id"])
            label_names.append(label)
        except Exception as e:
            print(f"Error processing chunk (label={label}): {e}")
    
    X = np.array(X_list)
    y = np.array(y_list)
    
    print(f"Dataset shape: X={X.shape}, y={y.shape}")
    print(f"Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")
    print(f"Unique subjects: {len(set(subjects))}")
    
    return X, y, subjects, label_names
