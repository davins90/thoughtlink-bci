# =============================================================================
# ThoughtLink BCI — Demo Dashboard with Robot Visualization
# =============================================================================
import streamlit as st
import numpy as np
import pickle
import json
import time
import os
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
    return models, config, perf, data

models, config, perf, demo_data = load_system()

COST_MATRIX = np.array(config['cost_matrix'])
STAGE1_NAMES = config['stage1_names']
ACTION_NAMES = config['action_names']
STAGE1_MAP = {0: 0, 1: 0, 2: 0, 3: 1, 4: 2}

EMOJI = {'Hand': '✋', 'Tongue': '👅', 'Relax': '😌', 'NO_ACTION': '⏸️'}
ROBOT_CMD = {'Hand': 'FORWARD', 'Tongue': 'LEFT', 'Relax': 'STOP', 'NO_ACTION': 'HOLD'}
COLORS = {'Hand': '#e74c3c', 'Tongue': '#3498db', 'Relax': '#2ecc71', 'NO_ACTION': '#7f8c8d'}

def bayesian_decide(prob_vector, cost_matrix, scale=1.0):
    cm = cost_matrix.copy()
    cm[:, 3] = cost_matrix[:, 3] * scale
    expected_costs = prob_vector @ cm
    return int(np.argmin(expected_costs)), expected_costs

def render_robot_arena(x, y, angle, trail, action_name, trial_num):
    """Render a top-down robot arena as HTML/SVG."""
    import math
    W, H = 550, 420
    sx = 50 + (x / 20) * 450
    sy = H - (50 + (y / 15) * 320)

    # Explicit grid lines
    grid_lines = ""
    for gx in range(0, W+1, 40):
        grid_lines += f'<line x1="{gx}" y1="0" x2="{gx}" y2="{H}" stroke="#2a2a4e" stroke-width="0.5"/>'
    for gy in range(0, H+1, 40):
        grid_lines += f'<line x1="0" y1="{gy}" x2="{W}" y2="{gy}" stroke="#2a2a4e" stroke-width="0.5"/>'

    # Trail with connecting lines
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
    <rect x="10" y="8" width="220" height="28" rx="6" fill="#0d0d1a" opacity="0.8"/>
    <text x="20" y="27" fill="{color}" font-family="monospace" font-size="13" font-weight="bold">Trial {trial_num} | {status_text}</text>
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
<p style="font-size:1.2em; color:#888;">Brain-to-Robot Interface — Bayesian Decision Theory Demo</p>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════
with st.sidebar:
    st.header("⚙️ Configuration")
    
    subject = st.selectbox(
        "Subject",
        sorted(models.keys()),
        index=sorted(models.keys()).index('37dfbd76'),
        format_func=lambda s: f"{s[:8]} ({perf[s]['accuracy']:.0%} acc)"
    )
    
    scale = st.slider("BDT Cost Scale", 0.5, 2.0, 1.2, 0.1,
        help="Lower = more conservative. Recommended: 1.2")
    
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
    st.markdown(f"🤖 **Robot API**: `bri.Action` (FORWARD, LEFT, RIGHT, STOP)")

# ═══════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════
tab_demo, tab_system, tab_analysis = st.tabs(["🎮 Live Demo", "📋 System Card", "📊 Analysis"])

# ─── TAB 1: LIVE DEMO ───
with tab_demo:
    ctrl_cols = st.columns([1, 1, 2])
    run_demo = ctrl_cols[0].button("▶️ Run Demo", use_container_width=True, type="primary")
    n_trials = ctrl_cols[1].number_input("Trials", 5, 180, 30, 5)
    ctrl_cols[2].markdown(f"*Replaying real EEG from subject {subject[:8]} through the full BCI pipeline*")
    
    if run_demo:
        import math
        
        rf = models[subject]['rf_model']
        scaler = models[subject]['scaler']
        X_demo = demo_data['X_features']
        y_demo = demo_data['y_labels']
        n_trials = min(n_trials, len(X_demo))
        
        # Robot state
        robot_x, robot_y, robot_angle = 2.0, 7.0, 90.0
        trail = []
        STEP_SIZE = 1.2
        TURN_DEGREES = 35.0
        
        # Placeholders
        status_ph = st.empty()
        col_main = st.columns([2, 1])
        robot_ph = col_main[0].empty()
        panel_ph = col_main[1].empty()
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
            
            # 5. Update robot position
            trail.append((robot_x, robot_y))
            if len(trail) > 50:
                trail = trail[-50:]
            
            if action_name == 'Hand':  # FORWARD
                robot_x += STEP_SIZE * math.cos(math.radians(robot_angle))
                robot_y += STEP_SIZE * math.sin(math.radians(robot_angle))
            elif action_name == 'Tongue':  # LEFT
                robot_angle += TURN_DEGREES
            # Relax and NO_ACTION: don't move
            
            # Keep in bounds
            robot_x = max(0, min(20, robot_x))
            robot_y = max(0, min(15, robot_y))
            
            # ─── RENDER ───
            with status_ph.container():
                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Trial", f"{trial_idx+1}/{n_trials}")
                s2.metric("Confidence", f"{confidence:.0%}")
                act_acc = stats['correct']/stats['actions'] if stats['actions'] > 0 else 0
                s3.metric("Accuracy (acting)", f"{act_acc:.0%}")
                s4.metric("Errors", stats['wrong'])
            
            with robot_ph.container():
                svg = render_robot_arena(robot_x, robot_y, robot_angle, trail,
                                        action_name, trial_idx + 1)
                st.markdown(svg, unsafe_allow_html=True)
            
            with panel_ph.container():
                # Probabilities
                st.markdown("##### 🧠 EEG Decode")
                for i, name in enumerate(STAGE1_NAMES):
                    pct = float(probs[i])
                    bar = "█" * int(pct * 20) + "░" * (20 - int(pct * 20))
                    st.markdown(f"`{EMOJI[name]} {name:>6s} {bar} {pct:.0%}`")
                
                st.markdown(f"**True:** {EMOJI[true_name]} {true_name}")
                
                # Decision
                st.markdown("##### 🎯 BDT Decision")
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
                
                # Costs
                st.markdown("##### 📊 Expected Costs")
                for i, a_name in enumerate(ACTION_NAMES):
                    marker = " ◄" if i == action_idx else ""
                    st.text(f"  {a_name:>10s}: {expected_costs[i]:.3f}{marker}")
            
            # Log
            correct_str = '✓' if is_correct else ('—' if action_name == 'NO_ACTION' else '✗')
            log_entries.append(
                f"T{trial_idx+1:3d} │ [{probs[0]:.2f} {probs[1]:.2f} {probs[2]:.2f}] │ "
                f"conf={confidence:.2f} │ {action_name:>10s} │ "
                f"Robot:{ROBOT_CMD[action_name]:<8s} │ True:{true_name:<6s} {correct_str}"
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
            rc1, rc2, rc3, rc4 = st.columns(4)
            rc1.metric("Total Trials", total)
            rc2.metric("Actions Taken", f"{stats['actions']} ({stats['actions']/total:.0%})")
            rc3.metric("Abstentions", f"{stats['abstentions']} ({stats['abstentions']/total:.0%})")
            if stats['actions'] > 0:
                rc4.metric("Final Accuracy", f"{stats['correct']/stats['actions']:.0%}",
                          f"{stats['wrong']} errors")
            
            st.success(
                f"**Bayesian Decision Theory** abstained on "
                f"{stats['abstentions']}/{total} uncertain trials. "
                f"When acting: {stats['correct']}/{stats['actions']} correct. "
                f"Error rate: {stats['wrong']}/{total} = {stats['wrong']/total:.1%}"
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
    | **Robot API** | `bri.Controller` → `Action.FORWARD / LEFT / RIGHT / STOP` |
    
    ### Brain State → Robot Action Mapping
    | Brain State | BDT Decision | Robot Command | `bri.Action` |
    |-------------|-------------|---------------|-------------|
    | ✋ Hand motor imagery | Act: Hand | Walk forward | `Action.FORWARD` |
    | 👅 Tongue tapping | Act: Tongue | Turn left | `Action.LEFT` |
    | 😌 Relax / rest | Act: Relax | Stop | `Action.STOP` |
    | ❓ Low confidence | NO_ACTION | Hold position | *(no command sent)* |
    
    ### Performance (pooled, 6 subjects)
    | Operating Point | Accuracy | Coverage | Errors | Error Reduction |
    |----------------|----------|----------|--------|----------------|
    | Raw classifier | 68.6% | 100% | 71 | — |
    | BDT ×1.0 (conservative) | 97.6% | 18.1% | 1 | 98.6% |
    | **BDT ×1.2 (recommended)** | **96.6%** | **25.7%** | **2** | **97.2%** |
    | BDT ×1.3 (balanced) | 94.1% | 30.1% | 4 | 94.4% |
    
    ### Key Insight
    > Frontal electrodes cannot lateralize motor imagery (Left ≠ Right is impossible with these channels).
    > But **Rest / Hand / Tongue** are separable via cognitive planning signatures.
    > Bayesian Decision Theory reduces errors by **97%** (71 → 2) by abstaining when uncertain.
    > For a BCI controlling a robot, *"I don't know"* is always safer than a wrong command.
    
    ### Why This Matters for Scalability
    > *"Imagine 100 robots. A wrong command to one robot is catastrophic.*
    > *A delayed command costs seconds. Our system chooses delay over danger."*
    """)
    
    st.markdown(f"""
    ### Latency Budget
    | Stage | Time | % of Budget |
    |-------|------|-------------|
    | Feature extraction | {config['latency']['feature_extraction_ms']}ms | {config['latency']['feature_extraction_ms']/500*100:.0f}% |
    | Predict + decide | {config['latency']['predict_decide_ms']}ms | {config['latency']['predict_decide_ms']/500*100:.0f}% |
    | **Total pipeline** | **{config['latency']['total_pipeline_ms']}ms** | **{config['latency']['total_pipeline_ms']/500*100:.0f}%** |
    
    ✅ Real-time capable (uses {config['latency']['total_pipeline_ms']/500*100:.0f}% of 500ms budget)
    """)
    
    st.markdown("### Cost Matrix")
    cost_df = pd.DataFrame(COST_MATRIX, index=STAGE1_NAMES, columns=ACTION_NAMES)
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
    
    st.markdown("### Confidence → Accuracy Relationship")
    conf_data = [
        {'Threshold': t, 'Coverage': c, 'Accuracy': a, 'Samples': n}
        for t, c, a, n in [
            ('0.0', '100%', '68.6%', 226),
            ('0.4', '96.0%', '69.6%', 217),
            ('0.5', '82.7%', '74.9%', 187),
            ('0.6', '61.9%', '79.3%', 140),
            ('0.7', '38.9%', '89.8%', 88),
            ('0.8', '19.5%', '97.7%', 44),
            ('0.9', '7.1%', '100%', 16),
        ]
    ]
    st.dataframe(conf_data, use_container_width=True)
    
    st.markdown("""
    ### What We Tried (and Why It Didn't Work)
    
    | Approach | Result | Why |
    |----------|--------|-----|
    | NIRS (fNIRS) | 0/75 significant features | Hemodynamic response too slow (5-6s peak), 4.76Hz insufficient |
    | Cross-subject 5-class | 20% (random) | Inter-subject variability dominates signal |
    | Cross-subject binary | 80% but Relax recall=0% | Majority class trick, no real signal |
    | Left vs Right hands | 53% (coin flip) | Frontal channels cannot lateralize (need C3/C4) |
    | EEGNet CNN cross-subject | 24.9% | Can't even learn training set cross-subject |
    | EEGNet CNN within-subject | 42% vs RF 48% | Overfits with only 135 samples |
    
    ### What Works
    
    | Approach | Result | Why |
    |----------|--------|-----|
    | Within-subject RF | 68.6% (3-class) | Per-subject calibration captures individual patterns |
    | + BDT gating | 96.6% @ 26% coverage | Bayesian cost matrix selects only confident predictions |
    | Hierarchical Stage 1 | 78-88% per subject | Rest/Hand/Tongue are neurofisiologically distinct |
    """)