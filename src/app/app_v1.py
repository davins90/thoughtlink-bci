# =============================================================================
# ThoughtLink BCI — Demo Dashboard
# =============================================================================
import streamlit as st
import numpy as np
import pickle
import json
import time
import os

st.set_page_config(page_title="ThoughtLink BCI", page_icon="🧠", layout="wide")

# ─── Paths (inside Docker container, working_dir=/src) ───
SYSTEM_DIR = 'thoughtlink_system'

# ─── Load System ───
@st.cache_resource
def load_system():
    with open(os.path.join(SYSTEM_DIR, 'stage1_models.pkl'), 'rb') as f:
        models = pickle.load(f)
    with open(os.path.join(SYSTEM_DIR, 'bdt_config.json'), 'r') as f:
        config = json.load(f)
    with open(os.path.join(SYSTEM_DIR, 'subject_performance.json'), 'r') as f:
        perf = json.load(f)
    data = np.load(os.path.join(SYSTEM_DIR, 'demo_data.npz'), allow_pickle=True)
    return models, config, perf, data

models, config, perf, demo_data = load_system()

COST_MATRIX = np.array(config['cost_matrix'])
STAGE1_NAMES = config['stage1_names']
ACTION_NAMES = config['action_names']
STAGE1_MAP = {0: 0, 1: 0, 2: 0, 3: 1, 4: 2}  # 5-class → 3-class

EMOJI = {'Hand': '✋', 'Tongue': '👅', 'Relax': '😌', 'NO_ACTION': '⏸️'}
ROBOT_CMD = {'Hand': '⬆️ FORWARD', 'Tongue': '↩️ TURN LEFT', 'Relax': '⏹️ STOP', 'NO_ACTION': '⏳ WAITING'}
COLORS = {'Hand': '#e74c3c', 'Tongue': '#3498db', 'Relax': '#2ecc71', 'NO_ACTION': '#7f8c8d'}

ROBOT_VISUAL = {
    'Hand':      '🤖➡️ Walking forward...',
    'Tongue':    '🤖↩️ Turning left...',
    'Relax':     '🤖🧍 Standing still.',
    'NO_ACTION': '🤖💭 Uncertain — holding position.',
}

def bayesian_decide(prob_vector, cost_matrix, scale=1.0):
    cm = cost_matrix.copy()
    cm[:, 3] = cost_matrix[:, 3] * scale
    expected_costs = prob_vector @ cm
    return int(np.argmin(expected_costs)), expected_costs

# ═══════════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════════
st.markdown("""
<div style="text-align:center; padding: 10px 0 5px 0;">
<h1 style="margin-bottom:0;">🧠 ThoughtLink BCI</h1>
<p style="font-size:1.2em; color:#888;">Brain-to-Robot Interface — Bayesian Decision Theory Demo</p>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════
with st.sidebar:
    st.header("⚙️ Configuration")
    
    subject = st.selectbox(
        "Subject",
        sorted(models.keys()),
        index=sorted(models.keys()).index('37dfbd76'),
        format_func=lambda s: f"{s[:8]} ({perf[s]['accuracy']:.0%} acc)"
    )
    
    scale = st.slider(
        "BDT Cost Scale", 0.5, 2.0, 1.2, 0.1,
        help="Lower = more conservative. Recommended: 1.2"
    )
    
    trial_speed = st.slider("Trial speed (seconds)", 0.5, 5.0, 1.5, 0.5)
    
    st.markdown("---")
    st.markdown("**Operating Points:**")
    for name, op in config['operating_points'].items():
        marker = " ◄" if abs(op['scale'] - scale) < 0.05 else ""
        st.markdown(f"**{name}** (×{op['scale']}): {op['accuracy']:.0%} acc, "
                   f"{op['coverage']:.0%} cov{marker}")
    
    st.markdown("---")
    st.markdown(f"⚡ **Latency**: {config['latency']['total_pipeline_ms']}ms")
    st.markdown("📡 **Input**: 6 frontal EEG @ 500Hz")
    st.markdown("🌲 **Model**: RF 300 trees, 141 features")

# ═══════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════
tab_demo, tab_system, tab_analysis = st.tabs(["🎮 Live Demo", "📋 System Card", "📊 Analysis"])

# ─── TAB 1: LIVE DEMO ───
with tab_demo:
    
    # Controls
    ctrl_cols = st.columns([1, 1, 2])
    run_demo = ctrl_cols[0].button("▶️ Run Demo", use_container_width=True, type="primary")
    n_trials = ctrl_cols[1].number_input("Trials", 5, 180, 30, 5)
    ctrl_cols[2].markdown(f"*Replaying real EEG from subject {subject[:8]} through BDT pipeline*")
    
    if run_demo:
        # Load subject model
        rf = models[subject]['rf_model']
        scaler = models[subject]['scaler']
        X_demo = demo_data['X_features']
        y_demo = demo_data['y_labels']
        
        n_trials = min(n_trials, len(X_demo))
        
        # Placeholders
        status_ph = st.empty()
        cols_ph = st.empty()
        robot_ph = st.empty()
        log_ph = st.empty()
        summary_ph = st.empty()
        
        stats = {'actions': 0, 'abstentions': 0, 'correct': 0, 'wrong': 0}
        log_entries = []
        
        progress = st.progress(0)
        
        for trial_idx in range(n_trials):
            # 1. Predict
            x_scaled = scaler.transform(X_demo[trial_idx:trial_idx+1])
            probs = rf.predict_proba(x_scaled)[0]
            confidence = float(probs.max())
            
            # 2. BDT decide
            action_idx, expected_costs = bayesian_decide(probs, COST_MATRIX, scale)
            action_name = ACTION_NAMES[action_idx]
            
            # 3. Ground truth
            true_5class = int(y_demo[trial_idx])
            true_stage1 = STAGE1_MAP.get(true_5class, 0)
            true_name = STAGE1_NAMES[true_stage1]
            
            # 4. Stats
            if action_name != 'NO_ACTION':
                stats['actions'] += 1
                if action_idx == true_stage1:
                    stats['correct'] += 1
                else:
                    stats['wrong'] += 1
            else:
                stats['abstentions'] += 1
            
            # ─── Render ───
            with status_ph.container():
                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Trial", f"{trial_idx+1}/{n_trials}")
                s2.metric("Confidence", f"{confidence:.0%}")
                act_acc = stats['correct']/stats['actions'] if stats['actions'] > 0 else 0
                s3.metric("Accuracy (acting)", f"{act_acc:.0%}")
                s4.metric("Errors", stats['wrong'])
            
            with cols_ph.container():
                c_prob, c_decide, c_cost = st.columns([1, 1, 1])
                
                with c_prob:
                    st.markdown("##### Class Probabilities")
                    for i, name in enumerate(STAGE1_NAMES):
                        st.progress(float(probs[i]), text=f"{EMOJI[name]} {name}: {probs[i]:.1%}")
                    st.caption(f"True class: **{true_name}** {EMOJI[true_name]}")
                
                with c_decide:
                    st.markdown("##### BDT Decision")
                    color = COLORS[action_name]
                    is_correct = action_idx == true_stage1
                    result_icon = "✅" if is_correct else ("⏸️" if action_name == 'NO_ACTION' else "❌")
                    st.markdown(
                        f'<div style="background:{color}; padding:25px; border-radius:12px; '
                        f'text-align:center; color:white; margin:10px 0;">'
                        f'<div style="font-size:2.5em;">{EMOJI[action_name]}</div>'
                        f'<div style="font-size:1.4em; font-weight:bold;">{action_name}</div>'
                        f'<div style="font-size:0.9em; opacity:0.9;">conf: {confidence:.0%} {result_icon}</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                
                with c_cost:
                    st.markdown("##### Expected Costs")
                    for i, a_name in enumerate(ACTION_NAMES):
                        marker = " ◄" if i == action_idx else ""
                        st.text(f"{a_name:>10s}: {expected_costs[i]:.3f}{marker}")
            
            with robot_ph.container():
                st.markdown(
                    f'<div style="background:#1a1a2e; padding:20px; border-radius:12px; '
                    f'text-align:center; color:white; font-size:1.5em;">'
                    f'{ROBOT_VISUAL[action_name]}'
                    f'<br><span style="font-size:0.6em; color:#aaa;">'
                    f'Robot command: {ROBOT_CMD[action_name]}</span>'
                    f'</div>',
                    unsafe_allow_html=True
                )
            
            # Log
            correct_str = '✓' if is_correct else ('—' if action_name == 'NO_ACTION' else '✗')
            log_entries.append(
                f"Trial {trial_idx+1:3d} │ P=[{probs[0]:.2f} {probs[1]:.2f} {probs[2]:.2f}] │ "
                f"conf={confidence:.2f} │ BDT→{action_name:>10s} │ "
                f"True={true_name:<7s} {correct_str}"
            )
            
            with log_ph.container():
                with st.expander(f"📜 Trial Log ({len(log_entries)} entries)", expanded=False):
                    st.code('\n'.join(log_entries[-15:]), language=None)
            
            progress.progress((trial_idx + 1) / n_trials)
            time.sleep(trial_speed)
        
        # ─── Summary ───
        progress.empty()
        with summary_ph.container():
            st.markdown("---")
            st.markdown("### 🏁 Demo Complete")
            total = stats['actions'] + stats['abstentions']
            rc1, rc2, rc3, rc4 = st.columns(4)
            rc1.metric("Total Trials", total)
            rc2.metric("Actions Taken", f"{stats['actions']} ({stats['actions']/total:.0%})")
            rc3.metric("Abstentions", f"{stats['abstentions']} ({stats['abstentions']/total:.0%})")
            if stats['actions'] > 0:
                rc4.metric("Final Accuracy", f"{stats['correct']/stats['actions']:.0%}",
                          f"{stats['wrong']} errors")
            
            st.markdown(
                f"> **Bayesian Decision Theory** reduced potential errors by abstaining on "
                f"{stats['abstentions']}/{total} uncertain trials. "
                f"When the system acted, it was correct "
                f"{stats['correct']}/{stats['actions']} times."
            )

# ─── TAB 2: SYSTEM CARD ───
with tab_system:
    st.markdown("""
    ## ThoughtLink BCI — System Card
    
    ### Architecture
    | Component | Detail |
    |-----------|--------|
    | **Input** | 6 EEG channels (AFF6, AFp2, AFp1, AFF5, FCz, CPz) @ 500Hz |
    | **Window** | 3.5–8s post-cue (4.5s) |
    | **Features** | 141 (band power, relative BP, time-domain, asymmetry, covariance) |
    | **Model** | Random Forest (300 trees), calibrated per-subject |
    | **Decision** | Bayesian Decision Theory with asymmetric cost matrix |
    
    ### 3-Class Mapping
    | Brain State | Robot Action | Description |
    |-------------|-------------|-------------|
    | ✋ Hand imagery | ⬆️ FORWARD | Robot walks forward |
    | 👅 Tongue tapping | ↩️ TURN LEFT | Robot turns left |
    | 😌 Relax | ⏹️ STOP | Robot stands still |
    | ⏸️ NO_ACTION | ⏳ HOLD | System abstains (uncertain) |
    
    ### Performance (pooled, 6 subjects)
    | Operating Point | Accuracy | Coverage | Errors |
    |----------------|----------|----------|--------|
    | Raw classifier | 68.6% | 100% | 71 |
    | BDT ×1.0 (conservative) | 97.6% | 18.1% | 1 |
    | **BDT ×1.2 (recommended)** | **96.6%** | **25.7%** | **2** |
    | BDT ×1.3 (balanced) | 94.1% | 30.1% | 4 |
    
    ### Key Insight
    > Frontal electrodes cannot lateralize motor imagery (Left ≠ Right is impossible).
    > But **Rest / Hand / Tongue** are separable via cognitive planning signatures.
    > Bayesian Decision Theory reduces errors by **97%** (71 → 2) by abstaining when uncertain.
    > For a BCI, *"I don't know"* is safer than a wrong command.
    """)
    
    st.markdown(f"""
    ### Latency
    - Feature extraction: **{config['latency']['feature_extraction_ms']}ms**
    - Predict + decide: **{config['latency']['predict_decide_ms']}ms**
    - Total pipeline: **{config['latency']['total_pipeline_ms']}ms** 
      (12% of 500ms real-time budget) ✅
    """)
    
    st.markdown("### Cost Matrix")
    import pandas as pd
    cost_df = pd.DataFrame(COST_MATRIX, index=STAGE1_NAMES, 
                           columns=ACTION_NAMES)
    st.dataframe(cost_df)

# ─── TAB 3: ANALYSIS ───
with tab_analysis:
    img_path = os.path.join(SYSTEM_DIR, 'thoughtlink_system_analysis.png')
    if os.path.exists(img_path):
        st.image(img_path, caption="ThoughtLink BCI — System Analysis", use_container_width=True)
    
    st.markdown("### Per-Subject Performance")
    perf_data = []
    for subj in sorted(perf.keys()):
        p = perf[subj]
        row = {
            'Subject': subj[:8],
            'Accuracy': f"{p['accuracy']:.0%}",
            'Confidence': f"{p['mean_confidence']:.3f}",
            'Samples': p['n_samples'],
        }
        for cls, recall in p['per_class_recall'].items():
            row[f'{cls} Recall'] = f"{recall:.0%}"
        perf_data.append(row)
    st.dataframe(perf_data, use_container_width=True)
    
    st.markdown("### Confidence-Accuracy Tradeoff")
    st.markdown("""
    | Threshold | Coverage | Accuracy | Samples |
    |-----------|----------|----------|---------|
    | 0.0 | 100% | 68.6% | 226 |
    | 0.5 | 82.7% | 74.9% | 187 |
    | 0.6 | 61.9% | 79.3% | 140 |
    | 0.7 | 38.9% | 89.8% | 88 |
    | 0.8 | 19.5% | 97.7% | 44 |
    | 0.9 | 7.1% | 100% | 16 |
    """)