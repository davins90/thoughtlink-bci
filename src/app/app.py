# =============================================================================
# ThoughtLink BCI — Full Demo with HMM + Safe/Active Modes
# =============================================================================
import streamlit as st
import numpy as np
import pickle
import json
import time
import os
import math
import pandas as pd

st.set_page_config(page_title="ThoughtLink BCI", page_icon="🧠", layout="wide")

SYSTEM_DIR = '/src/thoughtlink_system'

@st.cache_resource
def load_system():
    with open(os.path.join(SYSTEM_DIR, 'stage1_models.pkl'), 'rb') as f:
        models = pickle.load(f)
    with open(os.path.join(SYSTEM_DIR, 'bdt_config.json'), 'r') as f:
        config = json.load(f)
    with open(os.path.join(SYSTEM_DIR, 'subject_performance.json'), 'r') as f:
        perf = json.load(f)
    data = np.load(os.path.join(SYSTEM_DIR, 'demo_data.npz'), allow_pickle=True)
    scenario = np.load(os.path.join(SYSTEM_DIR, 'scenario_data.npz'), allow_pickle=True)
    # Load calibrated models (Platt scaling)
    cal_path = os.path.join(SYSTEM_DIR, 'stage1_models_calibrated.pkl')
    if os.path.exists(cal_path):
        with open(cal_path, 'rb') as f:
            cal_models = pickle.load(f)
    else:
        cal_models = None
    return models, config, perf, data, scenario, cal_models

models, config, perf, demo_data, scenario_data, cal_models = load_system()

COST_MATRIX = np.array(config['cost_matrix'])
STAGE1_NAMES = config['stage1_names']
ACTION_NAMES = config['action_names']
STAGE1_MAP = {0: 0, 1: 0, 2: 0, 3: 1, 4: 2}
TRANSITION_MATRIX = np.array(config['hmm']['transition_matrix'])

EMOJI = {'Hand': '✋', 'Tongue': '👅', 'Relax': '😌', 'NO_ACTION': '⏸️'}
ROBOT_CMD = {'Hand': 'FORWARD', 'Tongue': 'LEFT', 'Relax': 'STOP', 'NO_ACTION': 'HOLD'}
COLORS = {'Hand': '#e74c3c', 'Tongue': '#3498db', 'Relax': '#2ecc71', 'NO_ACTION': '#7f8c8d'}

def bayesian_decide(prob_vector, cost_matrix, scale=1.0):
    cm = cost_matrix.copy()
    cm[:, 3] = cost_matrix[:, 3] * scale
    expected_costs = prob_vector @ cm
    return int(np.argmin(expected_costs)), expected_costs

def hmm_step(prior, observation, transition_matrix):
    predicted = transition_matrix.T @ prior
    posterior = observation * predicted
    total = posterior.sum()
    if total > 0:
        posterior /= total
    else:
        posterior = np.ones_like(posterior) / len(posterior)
    return posterior

def render_robot_arena(x, y, angle, trail, action_name, trial_num, phase_name=""):
    import math
    W, H = 550, 420
    sx = 50 + (x / 20) * 450
    sy = H - (50 + (y / 15) * 320)
    
    grid_lines = ""
    for gx in range(0, W+1, 40):
        grid_lines += f'<line x1="{gx}" y1="0" x2="{gx}" y2="{H}" stroke="#2a2a4e" stroke-width="0.5"/>'
    for gy in range(0, H+1, 40):
        grid_lines += f'<line x1="0" y1="{gy}" x2="{W}" y2="{gy}" stroke="#2a2a4e" stroke-width="0.5"/>'
    
    trail_svg = ""
    for i, (tx, ty) in enumerate(trail):
        tsx = 50 + (tx / 20) * 450
        tsy = H - (50 + (ty / 15) * 320)
        opacity = 0.15 + 0.65 * (i / max(len(trail), 1))
        r = 2 + 2 * (i / max(len(trail), 1))
        trail_svg += f'<circle cx="{tsx}" cy="{tsy}" r="{r:.1f}" fill="#3498db" opacity="{opacity}"/>'
        if i > 0:
            ptx = 50 + (trail[i-1][0] / 20) * 450
            pty = H - (50 + (trail[i-1][1] / 15) * 320)
            trail_svg += f'<line x1="{ptx}" y1="{pty}" x2="{tsx}" y2="{tsy}" stroke="#3498db" stroke-width="1" opacity="{opacity*0.5}"/>'
    if trail:
        ltx = 50 + (trail[-1][0] / 20) * 450
        lty = H - (50 + (trail[-1][1] / 15) * 320)
        trail_svg += f'<line x1="{ltx}" y1="{lty}" x2="{sx}" y2="{sy}" stroke="#3498db" stroke-width="1.5" opacity="0.6"/>'
        s0x = 50 + (trail[0][0] / 20) * 450
        s0y = H - (50 + (trail[0][1] / 15) * 320)
        trail_svg += f'<circle cx="{s0x}" cy="{s0y}" r="6" fill="none" stroke="#f39c12" stroke-width="2"/>'
        trail_svg += f'<text x="{s0x+10}" y="{s0y+4}" fill="#f39c12" font-size="10" font-family="monospace">START</text>'
    
    arrow_len = 28
    ax = sx + arrow_len * math.cos(math.radians(angle))
    ay = sy - arrow_len * math.sin(math.radians(angle))
    color = COLORS.get(action_name, '#7f8c8d')
    
    status_map = {'Hand': 'FORWARD', 'Tongue': 'TURN LEFT', 'Relax': 'STOP', 'NO_ACTION': 'HOLD'}
    status_text = status_map.get(action_name, '')
    
    eye1x = sx + 5 * math.cos(math.radians(angle + 20))
    eye1y = sy - 5 * math.sin(math.radians(angle + 20))
    eye2x = sx + 5 * math.cos(math.radians(angle - 20))
    eye2y = sy - 5 * math.sin(math.radians(angle - 20))
    
    phase_text = f' | {phase_name}' if phase_name else ''
    
    svg = f"""<svg width="{W}" height="{H}" xmlns="http://www.w3.org/2000/svg" style="border-radius:12px; display:block; margin:auto;">
    <rect width="{W}" height="{H}" fill="#1a1a2e" rx="12"/>
    {grid_lines}
    {trail_svg}
    <circle cx="{sx}" cy="{sy}" r="24" fill="{color}" opacity="0.2"/>
    <circle cx="{sx}" cy="{sy}" r="16" fill="#e8e8e8" stroke="{color}" stroke-width="2.5"/>
    <line x1="{sx}" y1="{sy}" x2="{ax}" y2="{ay}" stroke="{color}" stroke-width="3" stroke-linecap="round"/>
    <circle cx="{ax}" cy="{ay}" r="4.5" fill="{color}"/>
    <circle cx="{eye1x}" cy="{eye1y}" r="2.5" fill="#333"/>
    <circle cx="{eye2x}" cy="{eye2y}" r="2.5" fill="#333"/>
    <rect x="10" y="8" width="280" height="28" rx="6" fill="#0d0d1a" opacity="0.8"/>
    <text x="20" y="27" fill="{color}" font-family="monospace" font-size="13" font-weight="bold">Trial {trial_num} | {status_text}{phase_text}</text>
    <rect x="{W-190}" y="8" width="180" height="28" rx="6" fill="#0d0d1a" opacity="0.8"/>
    <text x="{W-180}" y="27" fill="#888" font-family="monospace" font-size="12">pos ({x:.1f},{y:.1f}) {angle:.0f}deg</text>
    </svg>"""
    return svg

# ═══════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════
st.markdown("""
<div style="text-align:center; padding: 10px 0 5px 0;">
<h1 style="margin-bottom:0;">🧠 ThoughtLink BCI</h1>
<p style="font-size:1.2em; color:#888;">Brain-to-Robot Interface — Calibrated RF + HMM + Bayesian Decision Theory</p>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════
with st.sidebar:
    st.header("⚙️ Configuration")
    
    mode = st.radio("Operating Mode",
        ["🛡️ Safe Mode (RF+BDT)", "🚀 Active Mode (RF+HMM+BDT)"],
        help="Safe = zero errors, less action. Active = smooth & responsive.")
    
    hmm_enabled = "Active" in mode
    
    subject = st.selectbox("Subject", sorted(models.keys()),
        index=sorted(models.keys()).index('37dfbd76'),
        format_func=lambda s: f"{s[:8]} ({perf[s]['accuracy']:.0%} acc)")
    
    scale = st.slider("BDT Cost Scale", 0.5, 2.0, 1.2, 0.1)
    trial_speed = st.slider("Trial speed (sec)", 0.5, 5.0, 1.5, 0.5)
    
    demo_type = st.radio("Demo Type",
        ["🎬 Scenario (ordered phases)", "🔀 Random (shuffled trials)"],
        help="Scenario shows realistic BCI session with phase transitions.")
    
    st.markdown("---")
    if hmm_enabled:
        st.markdown("**🚀 Active Mode:**")
        st.markdown(f"HMM stay prob: {config['hmm']['stay_prob']}")
        st.markdown("Smooth transitions, high coverage")
    else:
        st.markdown("**🛡️ Safe Mode:**")
        st.markdown("No HMM, pure confidence gating")
        st.markdown("Zero tolerance for errors")
    
    st.markdown("---")
    st.markdown(f"⚡ Latency: {config['latency']['total_pipeline_ms']}ms")
    st.markdown("📡 6 frontal EEG @ 500Hz")
    st.markdown("🌲 RF 300 trees, 141 features")

# ═══════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════
tab_demo, tab_system, tab_analysis = st.tabs(["🎮 Live Demo", "📋 System Card", "📊 Analysis"])

with tab_demo:
    ctrl_cols = st.columns([1, 1, 2])
    run_demo = ctrl_cols[0].button("▶️ Run Demo", use_container_width=True, type="primary")
    n_trials_input = ctrl_cols[1].number_input("Trials", 5, 180, 30, 5)
    mode_label = "Active (HMM+BDT)" if hmm_enabled else "Safe (BDT only)"
    demo_label = "scenario" if "Scenario" in demo_type else "random"
    ctrl_cols[2].markdown(f"*Mode: **{mode_label}** | Demo: **{demo_label}** | Subject: {subject[:8]}*")
    
    if run_demo:
        if cal_models and subject in cal_models:
            rf = cal_models[subject]['rf_model']
            scaler = cal_models[subject]['scaler']
            st.caption("📐 Using Platt-calibrated model")
        else:
            rf = models[subject]['rf_model']
            scaler = models[subject]['scaler']
        
        # Choose data source
        if "Scenario" in demo_type:
            sc_probs = scenario_data['scenario_probs']
            sc_labels = scenario_data['scenario_labels']
            sc_phases = list(scenario_data['phase_names'])
            n_trials = min(n_trials_input, len(sc_probs))
            if n_trials < len(sc_probs):
                st.info(f"🎬 Scenario: {n_trials}/{len(sc_probs)} trials (increase to {len(sc_probs)} for full scenario)")
            else:
                st.info(f"🎬 Scenario: Approach → Stop → Turn Left → Resume → Rest ({n_trials} trials)")
        else:
            X_demo = demo_data['X_features']
            y_demo = demo_data['y_labels']
            n_trials = min(n_trials_input, len(X_demo))
            sc_phases = [""] * n_trials
        
        # Robot state
        robot_x, robot_y, robot_angle = 3.0, 7.0, 90.0
        trail = []
        STEP_SIZE = 1.0
        TURN_DEGREES = 30.0
        
        # HMM state
        hmm_prior = np.ones(3) / 3
        
        # Placeholders
        status_ph = st.empty()
        col_main = st.columns([2, 1])
        robot_ph = col_main[0].empty()
        panel_ph = col_main[1].empty()
        log_ph = st.empty()
        summary_ph = st.empty()
        
        stats = {'actions': 0, 'abstentions': 0, 'correct': 0, 'wrong': 0, 'flicker': 0}
        log_entries = []
        prev_action = -1
        progress = st.progress(0)
        
        for trial_idx in range(n_trials):
            # 1. Get RF probabilities
            if "Scenario" in demo_type:
                probs = sc_probs[trial_idx]
                true_stage1 = int(sc_labels[trial_idx])
                phase_name = sc_phases[trial_idx]
            else:
                x_scaled = scaler.transform(X_demo[trial_idx:trial_idx+1])
                probs = rf.predict_proba(x_scaled)[0]
                true_5class = int(y_demo[trial_idx])
                true_stage1 = STAGE1_MAP.get(true_5class, 0)
                phase_name = ""
            
            true_name = STAGE1_NAMES[true_stage1]
            
            # 2. Apply HMM if active mode
            if hmm_enabled:
                hmm_prior = hmm_step(hmm_prior, probs, TRANSITION_MATRIX)
                decision_probs = hmm_prior.copy()
            else:
                decision_probs = probs.copy()
            
            confidence = float(decision_probs.max())
            
            # 3. BDT decide
            action_idx, expected_costs = bayesian_decide(decision_probs, COST_MATRIX, scale)
            action_name = ACTION_NAMES[action_idx]
            is_correct = action_idx == true_stage1
            
            # 4. Stats
            if action_name != 'NO_ACTION':
                stats['actions'] += 1
                if is_correct:
                    stats['correct'] += 1
                else:
                    stats['wrong'] += 1
            else:
                stats['abstentions'] += 1
            
            if action_idx != prev_action and prev_action >= 0:
                stats['flicker'] += 1
            prev_action = action_idx
            
            # 5. Update robot
            trail.append((robot_x, robot_y))
            if len(trail) > 60:
                trail = trail[-60:]
            
            if action_name == 'Hand':
                robot_x += STEP_SIZE * math.cos(math.radians(robot_angle))
                robot_y += STEP_SIZE * math.sin(math.radians(robot_angle))
            elif action_name == 'Tongue':
                robot_angle += TURN_DEGREES
            robot_x = max(0, min(20, robot_x))
            robot_y = max(0, min(15, robot_y))
            
            # ─── RENDER ───
            with status_ph.container():
                s1, s2, s3, s4, s5 = st.columns(5)
                s1.metric("Trial", f"{trial_idx+1}/{n_trials}")
                s2.metric("Confidence", f"{confidence:.0%}")
                act_acc = stats['correct']/stats['actions'] if stats['actions'] > 0 else 0
                s3.metric("Accuracy", f"{act_acc:.0%}")
                s4.metric("Errors", stats['wrong'])
                s5.metric("Flicker", stats['flicker'])
            
            with robot_ph.container():
                svg = render_robot_arena(robot_x, robot_y, robot_angle, trail,
                                        action_name, trial_idx + 1, phase_name)
                st.markdown(svg, unsafe_allow_html=True)
            
            with panel_ph.container():
                st.markdown("##### 🧠 EEG Decode" + (" + HMM" if hmm_enabled else ""))
                for i, name in enumerate(STAGE1_NAMES):
                    rf_p = float(probs[i])
                    dec_p = float(decision_probs[i])
                    if hmm_enabled:
                        bar = "█" * int(dec_p * 20) + "░" * (20 - int(dec_p * 20))
                        st.markdown(f"`{EMOJI[name]} {name:>6s} {bar} {dec_p:.0%}` *(RF:{rf_p:.0%})*")
                    else:
                        bar = "█" * int(rf_p * 20) + "░" * (20 - int(rf_p * 20))
                        st.markdown(f"`{EMOJI[name]} {name:>6s} {bar} {rf_p:.0%}`")
                
                st.markdown(f"**True:** {EMOJI[true_name]} {true_name}")
                if phase_name:
                    st.markdown(f"**Phase:** {phase_name}")
                
                st.markdown("##### 🎯 Decision")
                color = COLORS[action_name]
                result_icon = "✅" if is_correct else ("⏸️" if action_name == 'NO_ACTION' else "❌")
                st.markdown(
                    f'<div style="background:{color}; padding:15px; border-radius:10px; '
                    f'text-align:center; color:white;">'
                    f'<div style="font-size:1.8em;">{EMOJI[action_name]}</div>'
                    f'<b>{action_name}</b> → {ROBOT_CMD[action_name]}<br>'
                    f'conf: {confidence:.0%} {result_icon}'
                    f'</div>',
                    unsafe_allow_html=True
                )
            
            correct_str = '✓' if is_correct else ('—' if action_name == 'NO_ACTION' else '✗')
            hmm_tag = " [HMM]" if hmm_enabled else ""
            log_entries.append(
                f"T{trial_idx+1:3d} | [{decision_probs[0]:.2f} {decision_probs[1]:.2f} {decision_probs[2]:.2f}]{hmm_tag} | "
                f"conf={confidence:.2f} | {action_name:>10s} | {ROBOT_CMD[action_name]:<8s} | "
                f"True:{true_name:<6s} {correct_str}"
                + (f" | {phase_name}" if phase_name else "")
            )
            
            with log_ph.container():
                with st.expander(f"📜 Trial Log ({len(log_entries)} entries)", expanded=False):
                    st.code('\n'.join(log_entries[-20:]), language=None)
            
            progress.progress((trial_idx + 1) / n_trials)
            time.sleep(trial_speed)
        
        # ─── Summary ───
        progress.empty()
        with summary_ph.container():
            st.markdown("---")
            st.markdown("### 🏁 Demo Complete")
            total = stats['actions'] + stats['abstentions']
            rc = st.columns(5)
            rc[0].metric("Trials", total)
            rc[1].metric("Actions", f"{stats['actions']} ({stats['actions']/total:.0%})")
            rc[2].metric("Abstentions", f"{stats['abstentions']}")
            if stats['actions'] > 0:
                rc[3].metric("Accuracy", f"{stats['correct']/stats['actions']:.0%}")
            rc[4].metric("Stability", f"{stats['flicker']} changes")
            
            if hmm_enabled:
                st.success(
                    f"**Active Mode (HMM+BDT):** {stats['actions']}/{total} actions, "
                    f"{stats['correct']}/{stats['actions']} correct, "
                    f"{stats['flicker']} state changes (ideal={4 if 'Scenario' in demo_type else 'N/A'}). "
                    f"HMM reduced flicker while maintaining high coverage."
                )
            else:
                st.success(
                    f"**Safe Mode (BDT):** {stats['actions']}/{total} actions, "
                    f"{stats['correct']}/{stats['actions']} correct, {stats['wrong']} errors. "
                    f"System abstained on {stats['abstentions']} uncertain trials."
                )

# ─── TAB 2: SYSTEM CARD ───
with tab_system:
    st.markdown("""
    ## ThoughtLink BCI — System Card
    
    ### Pipeline Architecture
```
    EEG Signal (6 channels, 500Hz)
         │
         ▼
    Feature Extraction (141 features, ~8ms)
         │
         ▼
    Random Forest + Platt Calibration (300 trees, ~50ms)
         │  calibrated P(Hand), P(Tongue), P(Relax)
         ▼
    HMM Forward Filter (<1ms)  ← Active Mode only
         │  temporal smoothing via transition matrix
         ▼
    Bayesian Decision Theory (<1ms)
         │  asymmetric cost matrix, abstain when uncertain
         ▼
    Robot Action: FORWARD / LEFT / STOP / HOLD
```
    
    ### Two Operating Modes
    | | 🛡️ Safe Mode | 🚀 Active Mode |
    |---|---|---|
    | **Pipeline** | RF → BDT | RF → HMM → BDT |
    | **Coverage** | ~26% | ~87% |
    | **Accuracy** | ~97-100% | ~88% |
    | **Flicker** | Higher | 50% less |
    | **Errors** | ~0 | Few, at transitions |
    | **Use case** | Surgical, hazardous | Navigation, exploration |
    
    ### Brain State → Robot Action
    | Brain State | Robot Command | `bri.Action` |
    |-------------|---------------|-------------|
    | ✋ Hand imagery | Walk forward | `Action.FORWARD` |
    | 👅 Tongue tapping | Turn left | `Action.LEFT` |
    | 😌 Relax | Stop | `Action.STOP` |
    | ⏸️ Uncertain | Hold position | *(no command)* |
    
    ### Performance
    | Metric | Raw RF | Safe Mode | Active Mode |
    |--------|--------|-----------|-------------|
    | Accuracy (acting) | 68.6% | 96.6% | 88% |
    | Coverage | 100% | 25.7% | 87% |
    | Errors (of 226) | 71 | 2 | 3* |
    | Flicker (30-trial scenario) | — | 10 | 5 |
    
    *\\*Active mode errors occur at phase transitions (expected HMM lag)*
    
    ### Why Two Modes?
    > **One size doesn't fit all.** A surgical robot needs zero errors (Safe Mode).
    > A warehouse navigation robot needs responsiveness (Active Mode).
    > The operator selects the mode. The system adapts.
    """)
    
    st.markdown(f"""
    ### Latency Budget
    | Stage | Time |
    |-------|------|
    | Feature extraction | {config['latency']['feature_extraction_ms']}ms |
    | RF prediction | {config['latency']['predict_decide_ms']}ms |
    | HMM + BDT | <1ms |
    | **Total** | **{config['latency']['total_pipeline_ms']}ms** (12% of 500ms budget) ✅ |
    """)
    
    st.markdown("### Cost Matrix")
    cost_df = pd.DataFrame(COST_MATRIX, index=STAGE1_NAMES, columns=ACTION_NAMES)
    st.dataframe(cost_df)
    
    st.markdown("### HMM Transition Matrix")
    trans_df = pd.DataFrame(TRANSITION_MATRIX, index=STAGE1_NAMES, columns=STAGE1_NAMES)
    st.dataframe(trans_df)

# ─── TAB 3: ANALYSIS ───
with tab_analysis:
    umap_path = os.path.join(SYSTEM_DIR, 'umap_interpretability_story.png')
    if os.path.exists(umap_path):
        st.image(umap_path, caption='Interpretability — The Full Story via UMAP', use_container_width=True)
        st.divider()
    img_path = os.path.join(SYSTEM_DIR, 'thoughtlink_system_analysis.png')
    if os.path.exists(img_path):
        st.image(img_path, caption="ThoughtLink BCI — System Analysis", use_container_width=True)
    
    st.markdown("### Per-Subject Performance")
    perf_data = []
    for subj in sorted(perf.keys()):
        p = perf[subj]
        row = {'Subject': subj[:8], 'Accuracy': f"{p['accuracy']:.0%}",
               'Confidence': f"{p['mean_confidence']:.3f}", 'Samples': p['n_samples']}
        for cls, recall in p['per_class_recall'].items():
            row[f'{cls} Recall'] = f"{recall:.0%}"
        perf_data.append(row)
    st.dataframe(perf_data, use_container_width=True)
    
    st.markdown("""
    ### What Failed (and Why)
    | Approach | Result | Root Cause |
    |----------|--------|------------|
    | NIRS | 0/75 significant | Hemodynamic response too slow |
    | Cross-subject 5-class | 20% (random) | Inter-subject variability |
    | Left vs Right | 53% (coin flip) | No C3/C4 electrodes |
    | EEGNet CNN | 42% vs RF 48% | Overfits on 135 samples |
    | HMM on shuffled trials | Worse | Transition assumption violated |
    
    ### What Works (and Why)
    | Approach | Result | Key |
    |----------|--------|-----|
    | Within-subject RF | 68.6% (3-class) | Per-subject calibration |
    | + BDT gating | 96.6% @ 26% cov | Cost-sensitive abstention |
    | + HMM on ordered data | 88% @ 87% cov, 50% less flicker | Temporal coherence |
    | Two-mode system | Best of both | Operator selects risk level |
    """)