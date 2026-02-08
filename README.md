# 🧠 ThoughtLink — From Brain to Robot

**Bayesian EEG classification for uncertainty-aware humanoid robot control.**

Built for the ThoughtLink hackathon challenge (Kernel & Dimensional).

## Architecture

```
EEG Signal → Preprocessing → Feature Extraction → Bayesian Classification → Confidence Gate → Robot Command
                                                         ↓
                                                  Uncertainty Estimate
                                                  (posterior entropy)
```

Two Bayesian approaches:
1. **Bayesian Logistic Regression** (PyMC) — proper posteriors, interpretable
2. **MC Dropout CNN** — scalable Bayesian approximation, raw EEG input

## Quick Start

```bash
# 1. Build and start
docker-compose up --build -d

# 2. Open JupyterLab
open http://localhost:8888

# 3. In Jupyter, download the dataset
# Run: python /src/data/download_dataset.py

# 4. Open and run the training notebook
# notebooks/01_exploration.ipynb

# 5. Open Streamlit dashboard
open http://localhost:8501
```

## Project Structure

```
thoughtlink/
├── docker-compose.yml
├── Dockerfile_jupyter
├── Dockerfile_streamlit
├── packages/
│   ├── requirements_jupyter.txt
│   └── requirements_streamlit.txt
└── src/
    ├── notebooks/          # Exploration & training
    ├── modules/            # Shared Python code
    │   ├── config.py       # Constants & configuration
    │   ├── preprocessing.py # EEG filtering & windowing
    │   ├── features.py     # Band power, asymmetry, time-domain
    │   ├── bayesian_models.py # PyMC BLR + MC Dropout CNN
    │   └── inference.py    # Real-time pipeline with uncertainty
    ├── models/             # Saved models (shared volume)
    ├── data/               # EEG dataset
    │   └── download_dataset.py
    └── app/
        └── app.py          # Streamlit dashboard
```

## Dataset

**KernelCo/robot_control** — Kernel Flow headset (EEG + TD-NIRS)

- 5 classes: Right Fist, Left Fist, Both Fists, Tongue Tapping, Relax
- 6 EEG channels @ 500Hz
- 40 TD-NIRS modules @ 4.76Hz
- 15s chunks with stimulus onset at t=3s

## Key Design Decisions

- **Bayesian over deterministic**: natural uncertainty → confidence thresholding → fewer false triggers
- **Posterior entropy as uncertainty**: high entropy = "I don't know" → NO_ACTION sent to robot
- **Hemispheric asymmetry features**: mu/beta lateralization is the gold standard for motor imagery BCI
- **MC Dropout for deep model**: keeps inference fast while providing calibrated uncertainty
