"""
ThoughtLink - Configuration constants
"""

# =============================================================================
# EEG Configuration (from KernelCo/robot_control dataset)
# =============================================================================
EEG_SAMPLE_RATE = 500  # Hz
EEG_CHANNELS = ["AFF6", "AFp2", "AFp1", "AFF5", "FCz", "CPz"]
N_EEG_CHANNELS = 6
CHUNK_DURATION_SEC = 15
STIMULUS_ONSET_SEC = 3  # stimulus appears at t=3s

# TD-NIRS Configuration
NIRS_SAMPLE_RATE = 4.76  # Hz
N_NIRS_MODULES = 40

# =============================================================================
# Labels
# =============================================================================
LABELS = ["Right Fist", "Left Fist", "Both Fists", "Tongue Tapping", "Relax"]
LABEL_TO_IDX = {label: idx for idx, label in enumerate(LABELS)}
IDX_TO_LABEL = {idx: label for idx, label in enumerate(LABELS)}

# Binary mapping for simplified task
BINARY_LABELS = {"Right Fist": 1, "Left Fist": 0}

# Robot command mapping
LABEL_TO_COMMAND = {
    "Right Fist": "MOVE_RIGHT",
    "Left Fist": "MOVE_LEFT",
    "Both Fists": "MOVE_FORWARD",
    "Tongue Tapping": "STOP",
    "Relax": "NO_ACTION",
}

# =============================================================================
# Preprocessing
# =============================================================================
BANDPASS_LOW = 0.5    # Hz - high-pass cutoff
BANDPASS_HIGH = 45.0  # Hz - low-pass cutoff
NOTCH_FREQ = 50.0     # Hz - power line noise (EU)

# =============================================================================
# Feature Extraction - Frequency Bands
# =============================================================================
FREQ_BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "mu": (8, 12),      # motor imagery specific
    "beta": (13, 30),
    "low_gamma": (30, 45),
}

# =============================================================================
# Model Configuration
# =============================================================================
# Analysis window: use post-stimulus data
WINDOW_START_SEC = 3.5   # slightly after stimulus onset
WINDOW_END_SEC = 8.0     # 4.5s window of active imagery

# Bayesian inference
CONFIDENCE_THRESHOLD = 0.80   # min posterior prob to issue command
MC_DROPOUT_SAMPLES = 30       # N forward passes for MC Dropout
MC_DROPOUT_RATE = 0.3         # dropout probability

# =============================================================================
# Paths
# =============================================================================
DATA_DIR = "/src/data"
MODELS_DIR = "/src/models"
RAW_DATA_DIR = "/src/data/raw"
