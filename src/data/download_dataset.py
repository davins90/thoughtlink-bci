"""
Download the KernelCo/robot_control dataset from HuggingFace.
Run this once to populate /src/data/raw/ with .npz files.
"""

import os
from huggingface_hub import snapshot_download

DATA_DIR = "/src/data/raw"

def download_dataset():
    """Download all .npz files from KernelCo/robot_control."""
    os.makedirs(DATA_DIR, exist_ok=True)
    
    print("Downloading KernelCo/robot_control dataset from HuggingFace...")
    
    local_dir = snapshot_download(
        repo_id="KernelCo/robot_control",
        repo_type="dataset",
        local_dir=DATA_DIR,
    )
    
    # Count files
    npz_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".npz")]
    print(f"\nDownload complete! {len(npz_files)} .npz files in {DATA_DIR}")
    
    # Quick check
    if npz_files:
        import numpy as np
        sample = np.load(os.path.join(DATA_DIR, npz_files[0]), allow_pickle=True)
        label = sample["label"].item()
        print(f"Sample check - label: {label['label']}, subject: {label['subject_id']}")
        print(f"EEG shape: {sample['feature_eeg'].shape}")
        print(f"NIRS shape: {sample['feature_moments'].shape}")


if __name__ == "__main__":
    download_dataset()
