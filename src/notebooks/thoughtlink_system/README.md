# ThoughtLink BCI System
## Brain-to-Robot Interface via Frontal EEG

Generated: 2026-02-08 11:34

### Architecture
- **Input**: 6 EEG channels (AFF6, AFp2, AFp1, AFF5, FCz, CPz) @ 500Hz
- **Window**: 3.5-8s post-cue (4.5s)
- **Features**: 141 (band power, relative BP, time-domain, asymmetry, covariance)
- **Model**: Random Forest (300 trees), calibrated per-subject
- **Decision**: Bayesian Decision Theory with asymmetric cost matrix

### 3-Class System (Stage 1)
| Class | Robot Action |
|-------|-------------|
| Hand  | Move arm    |
| Tongue| Grip/release|
| Relax | Stop/idle   |

### Performance (pooled, 6 subjects)
| Operating Point | Accuracy | Coverage | Errors |
|----------------|----------|----------|--------|
| Raw classifier | 68.6%    | 100%     | 71     |
| BDT scale=1.0  | 97.6%    | 18.1%    | 1      |
| **BDT scale=1.2** | **96.6%** | **25.7%** | **2** |
| BDT scale=1.3  | 94.1%    | 30.1%    | 4      |

### Latency
- Feature extraction: 8.1ms
- Predict + decide: 58.0ms
- **Total: 66.1ms** (12% of 500ms real-time budget)

### Key Finding
Frontal electrodes cannot lateralize motor imagery (Left ≠ Right impossible).
But Rest/Hand/Tongue are separable via cognitive planning signatures.
Bayesian Decision Theory reduces errors by 97% (71→2) by abstaining when uncertain.

### Files
- `stage1_models.pkl` — Per-subject RF models + scalers
- `bdt_config.json` — Cost matrix, operating points, latency
- `subject_performance.json` — Per-subject accuracy breakdown
- `thoughtlink_system_analysis.png` — 6-panel visualization

### Usage
```python
import pickle, json, numpy as np

# Load
models = pickle.load(open('stage1_models.pkl', 'rb'))
config = json.load(open('bdt_config.json'))

# Predict for a subject
subj = '37dfbd76'
features = extract_features(eeg_chunk)  # (141,)
x = models[subj]['scaler'].transform(features.reshape(1, -1))
probs = models[subj]['rf_model'].predict_proba(x)[0]

# BDT decision
cost_matrix = np.array(config['cost_matrix'])
scale = config['recommended_scale']
cm = cost_matrix.copy()
cm[:, 3] *= scale
expected_costs = probs @ cm
action = config['action_names'][np.argmin(expected_costs)]
print(f'Action: {action}')
```
