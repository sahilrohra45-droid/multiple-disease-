import pickle
import streamlit as st
from streamlit_option_menu import option_menu
import os
import numpy as np
from groq import Groq

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Diabetes/Heart Disease/Parkinson",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .section-title {
        font-size: 12px; font-weight: 600; color: #6b7280;
        text-transform: uppercase; letter-spacing: 0.6px;
        margin: 1.2rem 0 0.4rem 0;
    }
    .range-box {
        background: #f0fdf4; border-left: 3px solid #22c55e;
        border-radius: 0 6px 6px 0; padding: 4px 10px;
        font-size: 11px; color: #166534; margin-top: 3px;
    }
    .range-box-warn {
        background: #fefce8; border-left: 3px solid #eab308;
        border-radius: 0 6px 6px 0; padding: 4px 10px;
        font-size: 11px; color: #713f12; margin-top: 3px;
    }
    .range-box-abnormal {
        background: #fef2f2; border-left: 3px solid #ef4444;
        border-radius: 0 6px 6px 0; padding: 4px 10px;
        font-size: 11px; color: #7f1d1d; margin-top: 3px;
        font-weight: 600;
    }
    .result-positive {
        background: #fef2f2; border-left: 4px solid #ef4444;
        color: #7f1d1d; padding: 0.9rem 1.2rem;
        border-radius: 8px; font-size: 15px; font-weight: 500; margin-top: 1rem;
    }
    .result-negative {
        background: #f0fdf4; border-left: 4px solid #22c55e;
        color: #14532d; padding: 0.9rem 1.2rem;
        border-radius: 8px; font-size: 15px; font-weight: 500; margin-top: 1rem;
    }
    .badge-low {
        display: inline-block; background: #dcfce7; color: #15803d;
        padding: 4px 14px; border-radius: 20px; font-size: 13px;
        font-weight: 600; margin-right: 8px;
    }
    .badge-medium {
        display: inline-block; background: #fef9c3; color: #a16207;
        padding: 4px 14px; border-radius: 20px; font-size: 13px;
        font-weight: 600; margin-right: 8px;
    }
    .badge-high {
        display: inline-block; background: #fee2e2; color: #b91c1c;
        padding: 4px 14px; border-radius: 20px; font-size: 13px;
        font-weight: 600; margin-right: 8px;
    }
    .ai-box {
        background: #f0fdf4; border: 1px solid #86efac;
        border-radius: 10px; padding: 1.2rem 1.4rem; margin-top: 1rem;
        line-height: 1.7;
    }
    .plan-box {
        background: #fefce8; border: 1px solid #fde68a;
        border-radius: 10px; padding: 1.2rem 1.4rem; margin-top: 1rem;
        line-height: 1.8;
    }
    .ai-title { font-size: 15px; font-weight: 600; color: #15803d; margin-bottom: 8px; }
    .plan-title { font-size: 15px; font-weight: 600; color: #b45309; margin-bottom: 8px; }
    .chat-header {
        background: linear-gradient(135deg, #1e293b, #334155);
        color: white; padding: 1rem 1.2rem; border-radius: 10px 10px 0 0;
        font-size: 15px; font-weight: 600;
    }
    .chat-subtext { font-size: 12px; color: #94a3b8; margin-top: 2px; }
    label { font-size: 13px !important; }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Groq API ──────────────────────────────────────────────────────────────────
GROQ_API_KEY = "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"
groq_client  = Groq(api_key=GROQ_API_KEY)

# ── Load ML models ────────────────────────────────────────────────────────────
BASE  = os.path.dirname(os.path.abspath(__file__))
SAVED = os.path.join(BASE, 'saved models')

@st.cache_resource
def load_models():
    # Diabetes: (SVC, StandardScaler)
    d_bundle = pickle.load(open(os.path.join(SAVED, 'diabetes_model.sav'), 'rb'))
    # Heart: LogisticRegression (no scaler)
    h = pickle.load(open(os.path.join(SAVED, 'heart_disease_model.sav'), 'rb'))
    # Parkinsons: (SVC, StandardScaler)
    p_bundle = pickle.load(open(os.path.join(SAVED, 'parkinsons_model.sav'), 'rb'))
    return d_bundle, h, p_bundle

d_bundle, heart_disease_model, p_bundle = load_models()
diabetes_model, diabetes_scaler   = d_bundle
parkinsons_model, parkinsons_scaler = p_bundle

# ── Utility helpers ───────────────────────────────────────────────────────────
def to_float(val, field_name):
    try:
        return float(val)
    except (ValueError, TypeError):
        st.error(f" Please enter a valid number for **{field_name}**")
        return None

def input_with_range(label, key, placeholder, normal_range, warn=False):
    val = st.text_input(label, placeholder=placeholder, key=key)
    css = "range-box-warn" if warn else "range-box"
    st.markdown(f'<div class="{css}">Normal: {normal_range}</div>', unsafe_allow_html=True)
    return val

def show_risk_meter(prob):
    pct = round(prob * 100, 1)
    if pct < 35:
        badge, bar_color = '<span class="badge-low">🟢 Low Risk</span>', "#22c55e"
    elif pct < 65:
        badge, bar_color = '<span class="badge-medium">🟡 Medium Risk</span>', "#eab308"
    else:
        badge, bar_color = '<span class="badge-high">🔴 High Risk</span>', "#ef4444"
    st.markdown(f"""
    <div style='margin-top:1rem;padding:1rem;border:0.5px solid #e5e7eb;border-radius:10px;'>
        {badge}
        <span style='font-size:24px;font-weight:700;color:{bar_color};'>{pct}%</span>
        <span style='font-size:13px;color:#6b7280;'> probability of disease</span>
    </div>""", unsafe_allow_html=True)
    st.progress(int(pct))

def groq_call(messages, max_tokens=1200):
    resp = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content

# ── Gender selector ────────────────────────────────────────────────────────────
def ensure_gender_selected():
    if "patient_gender" not in st.session_state:
        st.session_state["patient_gender"] = None
    if st.session_state["patient_gender"] is None:
        st.markdown("""
        <div style='background:#faf5ff;border:1.5px solid #c084fc;border-radius:10px;padding:1.2rem 1.4rem;margin-bottom:1rem;'>
        <b> Patient Gender</b><br>
        <span style='font-size:13px;color:#6b7280;'>Please select the patient's gender before proceeding.</span>
        </div>
        """, unsafe_allow_html=True)
        col1, col2, col3 = st.columns([1, 1, 4])
        if col1.button(" Male", use_container_width=True, type="primary"):
            st.session_state["patient_gender"] = "Male"
            st.rerun()
        if col2.button(" Female", use_container_width=True):
            st.session_state["patient_gender"] = "Female"
            st.rerun()
        return None
    return st.session_state["patient_gender"]

def show_abnormal_ranges(params_with_ranges):
    abnormal = []
    for label, (val, low, high, unit) in params_with_ranges.items():
        try:
            v = float(val)
            if v < low or v > high:
                abnormal.append((label, v, low, high, unit))
        except:
            pass
    if abnormal:
        st.markdown("---")
        st.markdown("####  Parameters Outside Normal Range")
        for label, v, low, high, unit in abnormal:
            direction = " High" if v > high else " Low"
            normal_str = f"{low}–{high} {unit}".strip()
            st.markdown(
                f'<div class="range-box-abnormal">{direction} &nbsp;<b>{label}:</b> {v} {unit} &nbsp;(Normal: {normal_str})</div>',
                unsafe_allow_html=True
            )

# ══════════════════════════════════════════════════════════════════════════════
# 7-DAY HEALTH PLAN
# ══════════════════════════════════════════════════════════════════════════════
def show_7day_plan(disease, result, params):
    st.markdown("---")
    st.markdown('<p class="plan-title"> Your Personalized 7-Day Health Plan</p>', unsafe_allow_html=True)
    if st.button(" Generate My 7-Day Plan", key=f"plan_{disease}", type="secondary"):
        param_text  = "\n".join([f"- {k}: {v}" for k, v in params.items()])
        result_word = "positive (disease detected)" if result == 1 else "negative (no disease detected)"
        prompt = f"""You are a health coach AI. A patient was tested for {disease}.
Result: {result_word}
Their values:
{param_text}

Create a personalized, practical 7-day health improvement plan. Format it EXACTLY like this:

##  Your 7-Day {disease} Health Plan

---
### Day 1 — [Theme]
 **Breakfast:** [specific meal]
 **Lunch:** [specific meal]
 **Dinner:** [specific meal]
 **Water:** [amount]
 **Exercise:** [specific activity + duration]
 **Health Tip:** [one actionable tip]

[Continue for all 7 days in same format]

---
##  Key Rules for Your Condition
- [3-4 specific rules]

##  Foods to Avoid Completely
- [list 5]

##  Best Foods for You
- [list 5]

##  When to See a Doctor
[specific advice]

Use Indian food names where appropriate (dal, roti, sabzi, idli etc.)."""

        with st.spinner("AI is creating your personalized 7-day plan..."):
            try:
                plan = groq_call([{"role": "user", "content": prompt}], max_tokens=2000)
                st.session_state[f"plan_{disease}_text"] = plan
            except Exception as e:
                st.error(f" Could not generate plan: {e}")

    if st.session_state.get(f"plan_{disease}_text"):
        st.markdown(f'<div class="plan-box">{st.session_state[f"plan_{disease}_text"]}</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# AI CHAT
# ══════════════════════════════════════════════════════════════════════════════
def show_chat(disease, result, params, chat_key):
    st.markdown("---")
    st.markdown(f"""
    <div class="chat-header">
         Chat with AI Health Assistant
        <div class="chat-subtext">Ask anything about your {disease} results</div>
    </div>
    """, unsafe_allow_html=True)

    if chat_key not in st.session_state:
        st.session_state[chat_key] = []

    suggestions = {
        "Diabetes": ["What foods should I avoid?", "Can I reverse diabetes with diet?",
                     "How often should I check my blood sugar?", "What exercises are best for me?",
                     "Which doctor should I visit?", "What does my glucose level mean?"],
        "Heart Disease": ["What lifestyle changes should I make?", "Are my cholesterol levels dangerous?",
                          "What heart tests should I get done?", "Can I exercise with heart disease?",
                          "What foods are good for my heart?", "Should I be worried about my result?"],
        "Parkinson's Disease": ["What are early signs of Parkinson's?", "What specialist should I see?",
                                "Are there exercises that help?", "What do my voice measurements mean?",
                                "Can Parkinson's be slowed down?", "What medicines are used for Parkinson's?"],
    }

    st.markdown("**Quick questions:**")
    cols = st.columns(3)
    for i, q in enumerate(suggestions.get(disease, [])):
        if cols[i % 3].button(q, key=f"chip_{chat_key}_{i}", use_container_width=True):
            st.session_state[f"pending_{chat_key}"] = q

    st.markdown("")
    for msg in st.session_state[chat_key]:
        with st.chat_message("user" if msg["role"] == "user" else "assistant",
                             avatar=None if msg["role"] == "user" else "🩺"):
            st.markdown(msg["content"])

    pending    = st.session_state.pop(f"pending_{chat_key}", None)
    user_input = st.chat_input("Ask anything about your health results...", key=f"input_{chat_key}")
    final      = pending or user_input

    if final:
        st.session_state[chat_key].append({"role": "user", "content": final})
        param_text  = "\n".join([f"- {k}: {v}" for k, v in params.items()])
        result_word = "positive" if result == 1 else "negative"
        system = f"""You are a warm, knowledgeable medical AI assistant.
Patient tested for {disease}. Result: {result_word}.
Their values: {param_text}
Answer based on their specific values. Be simple, warm, and practical.
Always remind them to consult a real doctor for final decisions."""

        messages = [{"role": "system", "content": system}]
        for msg in st.session_state[chat_key][:-1]:
            messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": final})

        with st.spinner("AI is thinking..."):
            try:
                response = groq_call(messages)
                st.session_state[chat_key].append({"role": "assistant", "content": response})
            except Exception as e:
                st.session_state[chat_key].append({"role": "assistant", "content": f" Error: {e}"})
        st.rerun()

    if st.session_state[chat_key]:
        if st.button(" Clear chat", key=f"clear_{chat_key}"):
            st.session_state[chat_key] = []
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# AI INITIAL ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
def show_analysis(disease, result, params):
    param_text  = "\n".join([f"- {k}: {v}" for k, v in params.items()])
    result_word = "POSITIVE (disease detected)" if result == 1 else "NEGATIVE (no disease detected)"
    prompt = f"""You are a friendly medical AI assistant.
Disease: {disease} | Result: {result_word}
Patient values: {param_text}

Give a clear 3-section report:
### 1. What this result means
### 2. Possible causes based on values
### 3. What you should do next
Keep it simple. End with a reminder to consult a real doctor."""
    return groq_call([{"role": "user", "content": prompt}])


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    selected = option_menu(
        'Multiple Disease\nPrediction System',
        ['Diabetes Prediction', 'Heart Disease Prediction', "Parkinson's Prediction"],
        icons=['activity', 'heart', 'person'],
        default_index=0,
        styles={
            "container":         {"padding": "5px", "background-color": "#1e293b"},
            "icon":              {"color": "#94a3b8", "font-size": "16px"},
            "nav-link":          {"font-size": "14px", "color": "#cbd5e1",
                                  "text-align": "left", "margin": "2px 0",
                                  "--hover-color": "#334155"},
            "nav-link-selected": {"background-color": "#3b82f6", "color": "white"},
            "menu-title":        {"color": "#f1f5f9", "font-size": "14px",
                                  "font-weight": "600", "padding": "8px 4px 4px 4px"},
        }
    )
    st.sidebar.markdown("---")
    gender = st.session_state.get("patient_gender")
    if gender:
        icon = "" if gender == "Male" else ""
        st.sidebar.markdown(f"**Patient:** {icon} {gender}")
        if st.sidebar.button("Change Gender"):
            st.session_state["patient_gender"] = None
            st.rerun()
    else:
        st.sidebar.caption(" Gender not selected yet")


# ════════════════════════════════════════════════════════════════════════════════
# DIABETES
# ════════════════════════════════════════════════════════════════════════════════
if selected == 'Diabetes Prediction':
    st.title(' Diabetes Prediction')

    gender = ensure_gender_selected()
    if gender is None:
        st.stop()
    st.info(f" Patient Gender: **{gender}**")

    
    st.divider()

    Pregnancies = "0"
    if gender == "Female":
        st.markdown('<p class="section-title">Pregnancy info</p>', unsafe_allow_html=True)
        col1, _, _ = st.columns(3)
        with col1:
            Pregnancies = input_with_range('Number of Pregnancies', 'd_preg', 'e.g. 2', '0 – 17')
    else:
        st.markdown('<div class="range-box">ℹ Pregnancies set to 0 for Male patients.</div>', unsafe_allow_html=True)
        st.markdown("")

    st.markdown('<p class="section-title">Blood sugar & vitals</p>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1: Glucose       = input_with_range('Glucose Level (mg/dL)',              'd_gluc', 'e.g. 110', '70 – 99 mg/dL')
    with col2: BloodPressure = input_with_range('Blood Pressure — Diastolic (mm Hg)', 'd_bp',   'e.g. 72',  '60 – 80 mm Hg')
    with col3: SkinThickness = input_with_range('Skin Thickness — Triceps (mm)',      'd_skin', 'e.g. 20',  '10 – 35 mm')

    st.markdown('<p class="section-title">Clinical measurements</p>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1: Insulin = input_with_range('2-Hr Serum Insulin (µU/mL)', 'd_ins',  'e.g. 80',   '16 – 166 µU/mL')
    with col2: BMI     = input_with_range('BMI (kg/m²)',                 'd_bmi',  'e.g. 24.5', '18.5 – 24.9')
    with col3: DPF     = input_with_range('Diabetes Pedigree Function',  'd_dpf',  'e.g. 0.35', '0.08 – 0.50', warn=True)

    col1, _, _ = st.columns(3)
    with col1: Age = input_with_range('Age (years)', 'd_age', 'e.g. 35', 'Risk ↑ after 45', warn=True)

    st.markdown("")
    if st.button('Run Diabetes Test', type='primary'):
        vals = [
            to_float(Pregnancies,'Pregnancies'), to_float(Glucose,'Glucose'),
            to_float(BloodPressure,'Blood Pressure'), to_float(SkinThickness,'Skin Thickness'),
            to_float(Insulin,'Insulin'), to_float(BMI,'BMI'),
            to_float(DPF,'Diabetes Pedigree Function'), to_float(Age,'Age'),
        ]
        if None not in vals:
            vals_scaled = diabetes_scaler.transform([vals])
            pred = diabetes_model.predict(vals_scaled)[0]
            prob = float(diabetes_model.predict_proba(vals_scaled)[0][1])

            if pred == 1:
                st.markdown('<div class="result-positive"> The person is <b>Diabetic</b>.</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="result-negative"> The person is <b>Not Diabetic</b>.</div>', unsafe_allow_html=True)
            show_risk_meter(prob)

            show_abnormal_ranges({
                "Glucose":               (Glucose,       70,   99,   "mg/dL"),
                "Blood Pressure":        (BloodPressure, 60,   80,   "mm Hg"),
                "Skin Thickness":        (SkinThickness, 10,   35,   "mm"),
                "Insulin":               (Insulin,       16,   166,  "µU/mL"),
                "BMI":                   (BMI,           18.5, 24.9, "kg/m²"),
                "Diabetes Pedigree Fn":  (DPF,           0.08, 0.50, ""),
            })

            params = {
                "Pregnancies": Pregnancies, "Glucose (mg/dL)": Glucose,
                "Blood Pressure": BloodPressure, "Skin Thickness": SkinThickness,
                "Insulin": Insulin, "BMI": BMI,
                "Diabetes Pedigree Function": DPF, "Age": Age,
            }
            st.markdown("---")
            st.markdown('<p class="ai-title"> AI Initial Analysis</p>', unsafe_allow_html=True)
            with st.spinner("AI is analyzing..."):
                try:
                    st.markdown(f'<div class="ai-box">{show_analysis("Diabetes", pred, params)}</div>', unsafe_allow_html=True)
                except Exception as e:
                    st.warning(f" AI unavailable: {e}")
            st.session_state['d_pred']   = pred
            st.session_state['d_params'] = params

    if 'd_pred' in st.session_state:
        show_7day_plan("Diabetes", st.session_state['d_pred'], st.session_state['d_params'])
        show_chat("Diabetes", st.session_state['d_pred'], st.session_state['d_params'], "chat_diabetes")


# ════════════════════════════════════════════════════════════════════════════════
# HEART DISEASE
# ════════════════════════════════════════════════════════════════════════════════
elif selected == 'Heart Disease Prediction':
    st.title(' Heart Disease Prediction')

    gender = ensure_gender_selected()
    if gender is None:
        st.stop()
    sex_val = "1" if gender == "Male" else "0"
    st.info(f" Patient Gender: **{gender}** — Sex field auto-set to {sex_val}")

    with st.expander(" How to fill in the values (Cleveland Dataset encoding)", expanded=True):
        st.markdown("""
| Parameter | How to fill |
|---|---|
| **Age** | Patient age in years |
| **Chest Pain Type** | 0 = No/Atypical pain · **1 = Non-anginal · 2 = Atypical angina · 3 = Typical angina** (higher = more cardiac) |
| **Resting BP** | Systolic blood pressure in mm Hg (Normal: 90–120) |
| **Cholesterol** | Serum cholesterol in mg/dL (Normal: < 200) |
| **Fasting Blood Sugar** | 0 = ≤ 120 mg/dL · 1 = > 120 mg/dL |
| **Resting ECG** | 0 = Normal · 1 = ST-T wave abnormality · 2 = Left ventricular hypertrophy |
| **Max Heart Rate** | Maximum heart rate achieved during exercise |
| **Exercise Angina** | 0 = No · 1 = Yes |
| **ST Depression (oldpeak)** | ST depression induced by exercise (0 = none, higher = worse) |
| **Slope of ST** | 0 = Upsloping · 1 = Flat · 2 = Downsloping |
| **Major Vessels (ca)** | Number of major vessels coloured by fluoroscopy (0–3) |
| **Thalassemia** | 0 = Normal · 1 = Fixed defect · 2 = Reversible defect · 3 = Not described |
        """)

    st.divider()

    st.markdown('<p class="section-title">Basic info</p>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1: age = input_with_range('Age (years)', 'h_age', 'e.g. 54', 'Risk ↑ after 45 (M) / 55 (F)', warn=True)
    with col2: cp  = input_with_range('Chest Pain Type (0–3)', 'h_cp', '0–3', '0=None · 1=Non-anginal · 2=Atypical · 3=Typical')

    st.markdown('<p class="section-title">Vitals</p>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1: trestbps = input_with_range('Resting Blood Pressure (mm Hg)', 'h_bp',  'e.g. 120', '90 – 120 mm Hg')
    with col2: chol     = input_with_range('Cholesterol (mg/dL)',             'h_ch',  'e.g. 200', '< 200 mg/dL')
    with col3: fbs      = input_with_range('Fasting Blood Sugar > 120 mg/dL', 'h_fb',  '0 or 1',   '0 = ≤120 · 1 = >120')

    st.markdown('<p class="section-title">ECG & exercise</p>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1: restecg = input_with_range('Resting ECG (0–2)',           'h_ecg',  '0=Normal', '0=Normal · 1=ST-T · 2=LVH')
    with col2: thalach = input_with_range('Max Heart Rate (bpm)',         'h_thal', 'e.g. 150', '60 – 202 bpm')
    with col3: exang   = input_with_range('Exercise-Induced Angina (0/1)','h_ex',   '0 or 1',   '0 = No · 1 = Yes')

    st.markdown('<p class="section-title">Angiography</p>', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    with col1: oldpeak = input_with_range('ST Depression (oldpeak)', 'h_old',   'e.g. 0.5', '0.0 = Normal')
    with col2: slope   = input_with_range('Slope of ST Segment (0–2)','h_slope', '0–2',      '0=Up · 1=Flat · 2=Down')
    with col3: ca      = input_with_range('Major Vessels (0–3)',       'h_ca',    'e.g. 0',   '0 = No blockage')
    with col4: thal    = input_with_range('Thalassemia (0–3)',          'h_thal2', '0–3',      '0=Normal · 2=Reversible')

    st.markdown("")
    if st.button('Run Heart Disease Test', type='primary'):
        vals = [
            to_float(age,'Age'), to_float(sex_val,'Sex'), to_float(cp,'Chest Pain'),
            to_float(trestbps,'Resting BP'), to_float(chol,'Cholesterol'),
            to_float(fbs,'Fasting BS'), to_float(restecg,'ECG'),
            to_float(thalach,'Max HR'), to_float(exang,'Exercise Angina'),
            to_float(oldpeak,'ST Depression'), to_float(slope,'Slope'),
            to_float(ca,'Major Vessels'), to_float(thal,'Thal'),
        ]
        if None not in vals:
            pred = heart_disease_model.predict([vals])[0]
            prob = float(heart_disease_model.predict_proba([vals])[0][1])

            if pred == 1:
                st.markdown('<div class="result-positive"> The person <b>has Heart Disease</b>.</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="result-negative"> The person <b>does not have Heart Disease</b>.</div>', unsafe_allow_html=True)
            show_risk_meter(prob)

            show_abnormal_ranges({
                "Resting BP":    (trestbps, 90,  120, "mm Hg"),
                "Cholesterol":   (chol,     0,   200, "mg/dL"),
                "Max Heart Rate":(thalach,  60,  202, "bpm"),
                "ST Depression": (oldpeak,  0.0, 1.0, ""),
                "Major Vessels": (ca,       0,   0,   ""),
            })

            params = {
                "Age": age, "Sex (1=M,0=F)": sex_val, "Chest Pain Type": cp,
                "Resting BP": trestbps, "Cholesterol": chol,
                "Fasting Blood Sugar > 120": fbs, "Resting ECG": restecg,
                "Max Heart Rate": thalach, "Exercise Angina": exang,
                "ST Depression": oldpeak, "Slope": slope,
                "Major Vessels": ca, "Thal": thal,
            }
            st.markdown("---")
            st.markdown('<p class="ai-title"> AI Initial Analysis</p>', unsafe_allow_html=True)
            with st.spinner("AI is analyzing..."):
                try:
                    st.markdown(f'<div class="ai-box">{show_analysis("Heart Disease", pred, params)}</div>', unsafe_allow_html=True)
                except Exception as e:
                    st.warning(f" AI unavailable: {e}")
            st.session_state['h_pred']   = pred
            st.session_state['h_params'] = params

    if 'h_pred' in st.session_state:
        show_7day_plan("Heart Disease", st.session_state['h_pred'], st.session_state['h_params'])
        show_chat("Heart Disease", st.session_state['h_pred'], st.session_state['h_params'], "chat_heart")


# ════════════════════════════════════════════════════════════════════════════════
# PARKINSON'S
# ════════════════════════════════════════════════════════════════════════════════
elif selected == "Parkinson's Prediction":
    st.title(" Parkinson's Disease Prediction")

    gender = ensure_gender_selected()
    if gender is None:
        st.stop()
    st.info(f" Patient Gender: **{gender}**")

    with st.expander("ℹ Normal ranges reference", expanded=False):
        st.markdown("""
| Parameter | Normal Range | Description |
|---|---|---|
| MDVP:Fo (Hz) | 85 – 255 Hz | Average vocal fundamental frequency |
| MDVP:Fhi (Hz) | 100 – 600 Hz | Maximum vocal frequency |
| MDVP:Flo (Hz) | 60 – 239 Hz | Minimum vocal frequency |
| MDVP:Jitter(%) | < 0.680% | Freq variation per cycle |
| MDVP:Jitter(Abs) | < 0.00008 | Absolute jitter |
| MDVP:RAP | < 0.0033 | Relative Avg Perturbation |
| MDVP:PPQ | < 0.0042 | 5-point Period Perturbation |
| Jitter:DDP | < 0.01 | Avg absolute diff of jitter cycles |
| MDVP:Shimmer | < 0.028 | Amplitude variation |
| Shimmer(dB) | < 0.280 dB | dB amplitude variation |
| Shimmer:APQ3 | < 0.016 | 3-point Amplitude Perturbation |
| Shimmer:APQ5 | < 0.022 | 5-point Amplitude Perturbation |
| MDVP:APQ | < 0.030 | 11-point Amplitude Perturbation |
| Shimmer:DDA | < 0.047 | Avg absolute diff of shimmer cycles |
| NHR | < 0.019 | Noise-to-Harmonic Ratio |
| HNR | > 20 dB | Harmonic-to-Noise Ratio |
| RPDE | 0.25 – 0.65 | Recurrence Period Density Entropy |
| DFA | 0.60 – 0.90 | Detrended Fluctuation Analysis |
| spread1 | −8.0 – −4.0 | Nonlinear pitch variation 1 |
| spread2 | 0.0 – 0.45 | Nonlinear pitch variation 2 |
| D2 | 1.5 – 3.5 | Correlation dimension |
| PPE | 0.0 – 0.40 | Pitch Period Entropy |
        """)

    st.divider()

    st.markdown('<p class="section-title">Voice frequency</p>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1: fo  = input_with_range('MDVP:Fo(Hz)',  'p_fo',  '119.99', '85 – 255 Hz')
    with col2: fhi = input_with_range('MDVP:Fhi(Hz)', 'p_fhi', '157.30', '100 – 600 Hz')
    with col3: flo = input_with_range('MDVP:Flo(Hz)', 'p_flo', '74.99',  '60 – 239 Hz')

    st.markdown('<p class="section-title">Jitter measures</p>', unsafe_allow_html=True)
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1: Jitter_percent = input_with_range('MDVP:Jitter(%)',   'p_jp',  '0.00784', '< 0.680%')
    with col2: Jitter_Abs     = input_with_range('MDVP:Jitter(Abs)', 'p_ja',  '0.00007', '< 0.00008')
    with col3: RAP            = input_with_range('MDVP:RAP',         'p_rap', '0.00370', '< 0.0033')
    with col4: PPQ            = input_with_range('MDVP:PPQ',         'p_ppq', '0.00554', '< 0.0042')
    with col5: DDP            = input_with_range('Jitter:DDP',       'p_ddp', '0.01109', '< 0.01')

    st.markdown('<p class="section-title">Shimmer measures</p>', unsafe_allow_html=True)
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1: Shimmer    = input_with_range('MDVP:Shimmer',  'p_sh',   '0.054',  '< 0.028')
    with col2: Shimmer_dB = input_with_range('Shimmer(dB)',   'p_shdb', '0.465',  '< 0.280 dB')
    with col3: APQ3       = input_with_range('Shimmer:APQ3',  'p_apq3', '0.025',  '< 0.016')
    with col4: APQ5       = input_with_range('Shimmer:APQ5',  'p_apq5', '0.035',  '< 0.022')
    with col5: APQ        = input_with_range('MDVP:APQ',      'p_apq',  '0.040',  '< 0.030')

    col1, col2, col3, _, _ = st.columns(5)
    with col1: DDA = input_with_range('Shimmer:DDA', 'p_dda', '0.075', '< 0.047')
    with col2: NHR = input_with_range('NHR',         'p_nhr', '0.015', '< 0.019')
    with col3: HNR = input_with_range('HNR',         'p_hnr', '21.03', '> 20 dB')

    st.markdown('<p class="section-title">Nonlinear measures</p>', unsafe_allow_html=True)
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1: RPDE    = input_with_range('RPDE',    'p_rpde', '0.498', '0.25 – 0.65')
    with col2: DFA     = input_with_range('DFA',     'p_dfa',  '0.718', '0.60 – 0.90')
    with col3: spread1 = input_with_range('spread1', 'p_sp1',  '-5.684','−8.0 – −4.0')
    with col4: spread2 = input_with_range('spread2', 'p_sp2',  '0.227', '0.0 – 0.45')
    with col5: D2      = input_with_range('D2',      'p_d2',   '2.301', '1.5 – 3.5')

    col1, _, _, _, _ = st.columns(5)
    with col1: PPE = input_with_range('PPE', 'p_ppe', '0.284', '0.0 – 0.40')

    st.markdown("")
    if st.button("Run Parkinson's Test", type='primary'):
        vals = [
            to_float(fo,'Fo'), to_float(fhi,'Fhi'), to_float(flo,'Flo'),
            to_float(Jitter_percent,'Jitter%'), to_float(Jitter_Abs,'JitterAbs'),
            to_float(RAP,'RAP'), to_float(PPQ,'PPQ'), to_float(DDP,'DDP'),
            to_float(Shimmer,'Shimmer'), to_float(Shimmer_dB,'ShimmerdB'),
            to_float(APQ3,'APQ3'), to_float(APQ5,'APQ5'), to_float(APQ,'APQ'),
            to_float(DDA,'DDA'), to_float(NHR,'NHR'), to_float(HNR,'HNR'),
            to_float(RPDE,'RPDE'), to_float(DFA,'DFA'), to_float(spread1,'spread1'),
            to_float(spread2,'spread2'), to_float(D2,'D2'), to_float(PPE,'PPE'),
        ]
        if None not in vals:
            vals_scaled = parkinsons_scaler.transform([vals])
            pred = parkinsons_model.predict(vals_scaled)[0]
            prob = float(parkinsons_model.predict_proba(vals_scaled)[0][1])

            if pred == 1:
                st.markdown("<div class='result-positive'> The person <b>has Parkinson's Disease</b>.</div>", unsafe_allow_html=True)
            else:
                st.markdown("<div class='result-negative'> The person <b>does not have Parkinson's Disease</b>.</div>", unsafe_allow_html=True)
            show_risk_meter(prob)

            show_abnormal_ranges({
                "MDVP:Fo(Hz)": (fo,  85,   255,  "Hz"),
                "MDVP:Fhi(Hz)":(fhi, 100,  600,  "Hz"),
                "MDVP:Flo(Hz)":(flo, 60,   239,  "Hz"),
                "Jitter(%)":   (Jitter_percent, 0, 0.680, "%"),
                "NHR":         (NHR, 0,    0.019, ""),
                "HNR":         (HNR, 20,   99,   "dB"),
                "RPDE":        (RPDE,0.25, 0.65, ""),
                "DFA":         (DFA, 0.60, 0.90, ""),
                "PPE":         (PPE, 0.0,  0.40, ""),
            })

            params = {
                "MDVP:Fo(Hz)": fo, "MDVP:Fhi(Hz)": fhi, "MDVP:Flo(Hz)": flo,
                "Jitter(%)": Jitter_percent, "Jitter(Abs)": Jitter_Abs,
                "RAP": RAP, "PPQ": PPQ, "DDP": DDP,
                "Shimmer": Shimmer, "Shimmer(dB)": Shimmer_dB,
                "NHR": NHR, "HNR": HNR, "RPDE": RPDE, "DFA": DFA, "PPE": PPE,
            }
            st.markdown("---")
            st.markdown('<p class="ai-title"> AI Initial Analysis</p>', unsafe_allow_html=True)
            with st.spinner("AI is analyzing..."):
                try:
                    disease_name = "Parkinson's Disease"
                    analysis_result = show_analysis(disease_name, pred, params)
                    st.markdown(
                        f"<div class='ai-box'>{analysis_result}</div>",
                        unsafe_allow_html=True)
                except Exception as e:
                    st.warning(f" AI unavailable: {e}")
            st.session_state['p_pred']   = pred
            st.session_state['p_params'] = params

    if 'p_pred' in st.session_state:
        show_7day_plan("Parkinson's Disease", st.session_state['p_pred'], st.session_state['p_params'])
        show_chat("Parkinson's Disease", st.session_state['p_pred'], st.session_state['p_params'], "chat_parkinsons")
