import streamlit as st
import pandas as pd
import numpy as np
import pickle
import warnings
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                             matthews_corrcoef, confusion_matrix, roc_auc_score)
from imblearn.over_sampling import SMOTE
import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import shap
from io import BytesIO
try:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle
    from reportlab.lib import colors
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

warnings.filterwarnings('ignore')

# Page config
st.set_page_config(page_title="Brain Stroke Prediction System", layout="wide", initial_sidebar_state="expanded")

# -------------------------
# CSS: light theme, animations, sidebar font darker, hover, fade-in
# -------------------------
st.markdown(
    f"""
    <style>
    /* Page background */
    .reportview-container .main {{
        background-color: #F8F9FA;
    }}
    /* Section headers and elements fade-in */
    .section-header, .subsection, .stApp .block-container {{
        animation: fadeIn 0.45s ease-in;
    }}
    @keyframes fadeIn {{
        from {{ opacity: 0; transform: translateY(6px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    /* Sidebar font stronger/darker */
    .css-1d391kg .css-1d391kg, .css-1v0mbdj, .css-1d391kg .css-1v0mbdj {{
        color: #222 !important;
    }}
    /* Buttons hover */
    .stButton>button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 18px rgba(0,0,0,0.08);
    }}
    .stButton>button {{
        transition: all 0.2s ease;
    }}
    /* Metric card style */
    .stMetric {{background-color: white; padding: 15px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.06);}}
    .risk-high {{background-color: #ffe6e6; padding: 15px; border-radius: 8px; border-left: 5px solid #dc3545;}}
    .risk-medium {{background-color: #fff4e6; padding: 15px; border-radius: 8px; border-left: 5px solid #fd7e14;}}
    .risk-low {{background-color: #e6f7ff; padding: 15px; border-radius: 8px; border-left: 5px solid #0d6efd;}}
    .section-header {{font-size: 24px; font-weight: 700; margin: 10px 0 14px 0; color: #FFFF;}}
    .subsection {{font-size: 16px; font-weight: 600; margin: 12px 0 8px 0; color: #FFFF;}}
    /* Align team list */
    .team-list {{line-height: 1.8; color: #222; font-weight:600;}}
    </style>
    """,
    unsafe_allow_html=True
)

# -------------------------
# Data generation & loading (cached)
# -------------------------
@st.cache_resource
def generate_extended_dataset():
    """Generate extended stroke dataset with additional features"""
    try:
        np.random.seed(42)
        n_samples = 5000
        
        data = {
            'gender': np.random.choice(['Male', 'Female'], n_samples),
            'age': np.random.uniform(25, 85, n_samples),
            'hypertension': np.random.choice([0, 1], n_samples, p=[0.9, 0.1]),
            'heart_disease': np.random.choice([0, 1], n_samples, p=[0.95, 0.05]),
            'ever_married': np.random.choice([0, 1], n_samples, p=[0.4, 0.6]),
            'work_type': np.random.choice(['Private', 'Self-employed', 'Govt_job', 'children'], n_samples),
            'Residence_type': np.random.choice(['Urban', 'Rural'], n_samples),
            'avg_glucose_level': np.random.uniform(50, 300, n_samples),
            'bmi': np.random.uniform(15, 40, n_samples),
            'smoking_status': np.random.choice(['never', 'formerly', 'smokes'], n_samples),
            # Extended features
            'systolic_bp': np.random.uniform(90, 180, n_samples),
            'diastolic_bp': np.random.uniform(60, 120, n_samples),
            'total_cholesterol': np.random.uniform(100, 350, n_samples),
            'ldl_cholesterol': np.random.uniform(50, 200, n_samples),
            'hdl_cholesterol': np.random.uniform(20, 100, n_samples),
            'diagnosed_diabetes': np.random.choice([0, 1], n_samples, p=[0.85, 0.15]),
            'prior_tia': np.random.choice([0, 1], n_samples, p=[0.95, 0.05]),
            'family_history_stroke': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
            'physical_activity_level': np.random.choice([1, 2, 3, 4], n_samples),
            'alcohol_consumption': np.random.choice([0, 1, 2, 3], n_samples),
        }
        
        df = pd.DataFrame(data)
        
        stroke_prob = (
            0.02 +
            (df['age'] > 60) * 0.15 +
            (df['avg_glucose_level'] > 200) * 0.1 +
            (df['hypertension'] == 1) * 0.12 +
            (df['heart_disease'] == 1) * 0.15 +
            (df['systolic_bp'] > 160) * 0.08 +
            (df['prior_tia'] == 1) * 0.25 +
            (df['family_history_stroke'] == 1) * 0.1
        )
        
        df['stroke'] = (np.random.random(n_samples) < stroke_prob).astype(int)
        return df
    except Exception as e:
        st.error(f"Error generating dataset: {str(e)}")
        return None

@st.cache_resource
def load_and_preprocess_data():
    """Load and preprocess the dataset"""
    try:
        df = generate_extended_dataset()
        if df is None:
            return None
        
        X = df.drop('stroke', axis=1)
        y = df['stroke']
        
        # Encode categorical variables
        le_dict = {}
        categorical_cols = ['gender', 'work_type', 'Residence_type', 'smoking_status']
        
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            le_dict[col] = le
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Apply SMOTE
        smote = SMOTE(random_state=42, k_neighbors=5)
        X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_sm)
        X_test_scaled = scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train_sm, y_test, scaler, le_dict, X, df
    except Exception as e:
        st.error(f"Error in preprocessing: {str(e)}")
        return None

# -------------------------
# MODEL TRAINING (cached)
# -------------------------
@st.cache_resource
def train_stacking_model(X_train, X_test, y_train, y_test):
    """Train the stacking ensemble model"""
    try:
        base_models = [
            ('knn', KNeighborsClassifier(n_neighbors=5)),
            ('rf', RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)),
            ('nb', GaussianNB()),
            ('lr', LogisticRegression(max_iter=1000, random_state=42)),
            ('svm', SVC(kernel='rbf', probability=True, random_state=42))
        ]
        
        meta_learner = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        
        stack_model = StackingClassifier(
            estimators=base_models,
            final_estimator=meta_learner,
            cv=5,
            n_jobs=-1,
            passthrough=False
        )
        
        stack_model.fit(X_train, y_train)
        
        y_pred = stack_model.predict(X_test)
        y_pred_proba = stack_model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'mcc': matthews_corrcoef(y_test, y_pred),
            'auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        return stack_model, metrics
    except Exception as e:
        st.error(f"Error training model: {str(e)}")
        return None, None

@st.cache_resource
def train_individual_model(model_name, X_train, X_test, y_train, y_test):
    """Train individual models for comparison"""
    try:
        models = {
            'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42),
            'SVM': SVC(kernel='rbf', probability=True, random_state=42),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'KNN': KNeighborsClassifier(n_neighbors=5),
            'Naive Bayes': GaussianNB()
        }
        
        model = models[model_name]
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'mcc': matthews_corrcoef(y_test, y_pred),
            'auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        return model, metrics
    except Exception as e:
        st.error(f"Error training individual model: {str(e)}")
        return None, None

# -------------------------
# Prediction helpers
# -------------------------
def get_risk_level(probability):
    """Classify risk level based on probability"""
    if probability < 0.3:
        return "Low", "#0d6efd"
    elif probability < 0.7:
        return "Medium", "#fd7e14"
    else:
        return "High", "#dc3545"

def prepare_user_input(features, le_dict):
    """Convert user input to model-ready format"""
    try:
        input_df = pd.DataFrame([features])
        
        for col in le_dict:
            if col in input_df.columns:
                # if unseen category, fall back (LabelEncoder will error) - handle gracefully
                val = input_df.at[0, col]
                classes = list(le_dict[col].classes_)
                if str(val) in classes:
                    input_df[col] = le_dict[col].transform(input_df[col].astype(str))
                else:
                    # if unseen, map to nearest / first class (simple fallback)
                    input_df[col] = 0
        return input_df
    except Exception as e:
        st.error(f"Error preparing input: {str(e)}")
        return None

def generate_pdf_report(user_features, probability, risk_level, recommendations, shap_df):
    """Generate a PDF report of the prediction"""
    if not REPORTLAB_AVAILABLE:
        st.warning("ReportLab not installed. PDF generation unavailable. Install with: pip install reportlab")
        return None
    
    try:
        buffer = BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.5*inch, bottomMargin=0.5*inch)
        elements = []
        styles = getSampleStyleSheet()
        
        # Title
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#333333'),
            spaceAfter=30,
            alignment=1
        )
        elements.append(Paragraph("🧠 Stroke Risk Assessment Report", title_style))
        elements.append(Spacer(1, 0.3*inch))
        
        # Report Date
        date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        elements.append(Paragraph(f"<b>Report Generated:</b> {date_str}", styles['Normal']))
        elements.append(Spacer(1, 0.2*inch))
        
        # Risk Summary
        risk_color_map = {'Low': '#0d6efd', 'Medium': '#fd7e14', 'High': '#dc3545'}
        risk_color = risk_color_map.get(risk_level, '#666')
        
        summary_style = ParagraphStyle(
            'SummaryStyle',
            parent=styles['Normal'],
            fontSize=14,
            textColor=colors.HexColor(risk_color),
            spaceAfter=12,
            leading=20
        )
        
        elements.append(Paragraph(f"<b>Predicted Stroke Risk: {probability*100:.1f}%</b>", summary_style))
        elements.append(Paragraph(f"<b>Risk Level: {risk_level}</b>", summary_style))
        elements.append(Spacer(1, 0.3*inch))
        
        # Patient Details
        elements.append(Paragraph("<b>Patient Information</b>", styles['Heading2']))
        patient_data = [
            ['Feature', 'Value'],
            ['Age', f"{user_features.get('age', 'N/A')} years"],
            ['Gender', user_features.get('gender', 'N/A')],
            ['Blood Pressure', f"{user_features.get('systolic_bp', 'N/A')}/{user_features.get('diastolic_bp', 'N/A')} mmHg"],
            ['Glucose Level', f"{user_features.get('avg_glucose_level', 'N/A')} mg/dL"],
            ['BMI', f"{user_features.get('bmi', 'N/A')} kg/m²"],
            ['Hypertension', 'Yes' if user_features.get('hypertension', 0) else 'No'],
            ['Heart Disease', 'Yes' if user_features.get('heart_disease', 0) else 'No'],
            ['Diabetes', 'Yes' if user_features.get('diagnosed_diabetes', 0) else 'No'],
        ]
        
        table = Table(patient_data, colWidths=[2.5*inch, 2.5*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0d6efd')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ]))
        elements.append(table)
        elements.append(Spacer(1, 0.3*inch))
        
        # Key Contributing Factors
        elements.append(Paragraph("<b>Key Contributing Factors (SHAP Analysis)</b>", styles['Heading2']))
        factors_text = "The following features had the most significant impact on this prediction:<br/><br/>"
        for idx, row in shap_df.head(5).iterrows():
            factors_text += f"• <b>{row['Feature']}:</b> Impact Score {row['Impact']:.3f}<br/>"
        elements.append(Paragraph(factors_text, styles['Normal']))
        elements.append(Spacer(1, 0.3*inch))
        
        # Recommendations
        elements.append(Paragraph("<b>Personalized Recommendations</b>", styles['Heading2']))
        if recommendations:
            rec_text = ""
            for rec in recommendations:
                rec_text += f"• {rec}<br/>"
            elements.append(Paragraph(rec_text, styles['Normal']))
        else:
            elements.append(Paragraph("• Maintain current healthy habits!", styles['Normal']))
        
        elements.append(Spacer(1, 0.3*inch))
        
        # Disclaimer
        disclaimer_style = ParagraphStyle(
            'Disclaimer',
            parent=styles['Normal'],
            fontSize=9,
            textColor=colors.grey,
            alignment=0
        )
        elements.append(Paragraph(
            "<b>Disclaimer:</b> This report is for educational purposes only and is not a substitute "
            "for professional medical advice. Please consult with a healthcare provider for medical decisions.",
            disclaimer_style
        ))
        
        doc.build(elements)
        buffer.seek(0)
        return buffer
    except Exception as e:
        st.error(f"Error generating PDF: {str(e)}")
        return None

# -------------------------
# Load data & models
# -------------------------
data_result = load_and_preprocess_data()
if data_result is None:
    st.error("Failed to load data.")
    st.stop()

X_train, X_test, y_train, y_test, scaler, le_dict, X_full, df = data_result
stack_model, stack_metrics = train_stacking_model(X_train, X_test, y_train, y_test)

if stack_model is None:
    st.error("Failed to train model.")
    st.stop()

# Initialize session_state containers for passing user input & prediction to other tabs
if 'last_user' not in st.session_state:
    st.session_state['last_user'] = None  # will hold dict with 'features', 'probability', 'shap_df' etc.

# -------------------------
# Sidebar and Navigation (Intro page first)
# -------------------------
st.sidebar.markdown("<div class='section-header'>🧠 Brain Stroke Prediction System</div>", unsafe_allow_html=True)
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Introduction", "🎯 Predict Risk", "📊 Explore Data", "📈 Model Performance", "ℹ️ Stroke Information"],
    index=0
)

# -------------------------
# PAGE: Introduction (landing)
# -------------------------
if page == "🏠 Introduction":
    st.markdown("<div class='section-header'>Brain Stroke Prediction System</div>", unsafe_allow_html=True)
    st.markdown("""
        <div style="display:flex; gap:20px; align-items:center;">
            <div style="flex:1;">
                <p style="font-size:16px; color:#FFFF;">
                Welcome to the Brain Stroke Prediction System — an educational tool that demonstrates a
                machine-learning-driven stroke risk assessment with explainability and interactive visualizations.
                </p>
                <p style="font-size:14px; color:#FFFF;">
                Use the "Predict Risk" page to enter personal and medical details, then explore how your inputs compare
                to population averages in the "Explore Data" tab. Compare model performance in "Model Performance".
                </p>
            </div>
            <div style="flex:0 0 220px;">
                <div style="padding:12px; border-radius:12px; background:white; box-shadow:0 6px 20px rgba(0,0,0,0.04);">
                    <h3 style="margin:0 0 8px 0; color:#222;">Team Members</h3>
                    <div class="team-list">
                        Arya Gujar (Roll No. 42)<br/>
                        Aarushi Jha (Roll No. 45)<br/>
                        Shruti Joshi (Roll No. 46)<br/>
                        Rexlin Nadar (Roll No. 52)
                    </div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("""
    <div style="color:#FFFF; font-size:13px;">
    <strong>How to use:</strong>
    <ol>
        <li>Go to <em>Predict Risk</em> and fill your data, then click Predict.</li>
        <li>Open <em>Explore Data</em> to see comparisons between your inputs and dataset averages.</li>
        <li>Visit <em>Model Performance</em> to compare models including the stacking ensemble.</li>
    </ol>
    </div>
    """, unsafe_allow_html=True)

# -------------------------
# PAGE: Predict Risk
# -------------------------
elif page == "🎯 Predict Risk":
    st.markdown("<div class='section-header'>Stroke Risk Prediction</div>", unsafe_allow_html=True)
    st.markdown("<div style='color:#0d6efd;'>Enter the patient's details below and click <strong>Predict</strong>.</div>", unsafe_allow_html=True)

    # Arrange inputs in clear columns
    personal_col, work_col = st.columns([1, 1])
    with personal_col:
        st.markdown("<div class='subsection'>Personal Information</div>", unsafe_allow_html=True)
        gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
        age = st.number_input("Age (years)", min_value=18, max_value=120, value=50)
        ever_married = st.radio("Ever Married", ["No", "Yes"], horizontal=True)
    with work_col:
        st.markdown("<div class='subsection'>Work & Residence</div>", unsafe_allow_html=True)
        work_type = st.selectbox("Work Type", ["Private", "Self-employed", "Govt_job", "children"])
        residence = st.selectbox("Residence Type", ["Urban", "Rural"])
        smoking = st.selectbox("Smoking Status", ["never", "formerly", "smokes"])

    med_col, life_col = st.columns([1, 1])
    with med_col:
        st.markdown("<div class='subsection'>Medical History</div>", unsafe_allow_html=True)
        hypertension = st.radio("Hypertension", ["No", "Yes"], horizontal=True)
        heart_disease = st.radio("Heart Disease", ["No", "Yes"], horizontal=True)
        diagnosed_diabetes = st.radio("Diagnosed Diabetes", ["No", "Yes"], horizontal=True)
        prior_tia = st.radio("Prior TIA/Heart Attack", ["No", "Yes"], horizontal=True)
        family_stroke = st.radio("Family History of Stroke", ["No", "Yes"], horizontal=True)
    with life_col:
        st.markdown("<div class='subsection'>Lifestyle Factors</div>", unsafe_allow_html=True)
        activity = st.selectbox("Physical Activity Level", 
                               ["Sedentary (1-3 days/week)", "Lightly Active (3-4 days/week)", 
                                "Moderately Active (5-6 days/week)", "Very Active (6-7 days/week)"])
        activity_map = {
            "Sedentary (1-3 days/week)": 1,
            "Lightly Active (3-4 days/week)": 2,
            "Moderately Active (5-6 days/week)": 3,
            "Very Active (6-7 days/week)": 4
        }
        alcohol = st.selectbox("Alcohol Consumption",
                              ["None", "Light (1-2 drinks/week)", "Moderate (3-7 drinks/week)", "Heavy (>7 drinks/week)"])
        alcohol_map = {
            "None": 0,
            "Light (1-2 drinks/week)": 1,
            "Moderate (3-7 drinks/week)": 2,
            "Heavy (>7 drinks/week)": 3
        }

    bp_col, chol_col, other_col = st.columns([1,1,1])
    with bp_col:
        st.markdown("<div class='subsection'>Blood Pressure (mmHg)</div>", unsafe_allow_html=True)
        st.info("Systolic: Top number (heart beating)")
        systolic = st.number_input("Systolic", min_value=70, max_value=250, value=120)
        st.info("Diastolic: Bottom number (heart resting)")
        diastolic = st.number_input("Diastolic", min_value=40, max_value=150, value=80)
    with chol_col:
        st.markdown("<div class='subsection'>Cholesterol Levels (mg/dL)</div>", unsafe_allow_html=True)
        total_chol = st.number_input("Total Cholesterol", min_value=50, max_value=400, value=200)
        ldl = st.number_input("LDL Cholesterol", min_value=0, max_value=300, value=130)
        hdl = st.number_input("HDL Cholesterol", min_value=10, max_value=150, value=50)
    with other_col:
        st.markdown("<div class='subsection'>Other Metrics</div>", unsafe_allow_html=True)
        glucose = st.number_input("Avg Glucose Level (mg/dL)", min_value=30, max_value=400, value=120)
        bmi = st.number_input("BMI (kg/m²)", min_value=10.0, max_value=50.0, value=25.0, step=0.1)

    # Predict button
    if st.button("🔍 Predict Stroke Risk", use_container_width=True, type="primary"):
        user_features = {
            'gender': gender,
            'age': float(age),
            'hypertension': 1 if hypertension == "Yes" else 0,
            'heart_disease': 1 if heart_disease == "Yes" else 0,
            'ever_married': 1 if ever_married == "Yes" else 0,
            'work_type': work_type,
            'Residence_type': residence,
            'avg_glucose_level': float(glucose),
            'bmi': float(bmi),
            'smoking_status': smoking,
            'systolic_bp': float(systolic),
            'diastolic_bp': float(diastolic),
            'total_cholesterol': float(total_chol),
            'ldl_cholesterol': float(ldl),
            'hdl_cholesterol': float(hdl),
            'diagnosed_diabetes': 1 if diagnosed_diabetes == "Yes" else 0,
            'prior_tia': 1 if prior_tia == "Yes" else 0,
            'family_history_stroke': 1 if family_stroke == "Yes" else 0,
            'physical_activity_level': activity_map[activity],
            'alcohol_consumption': alcohol_map[alcohol]
        }

        input_df = prepare_user_input(user_features, le_dict)
        if input_df is not None:
            # scale and predict
            input_scaled = scaler.transform(input_df)
            probability = stack_model.predict_proba(input_scaled)[0][1]
            risk_level, risk_color = get_risk_level(probability)

            # Save to session_state so Explore Data can use it
            st.session_state['last_user'] = {
                'features': user_features,
                'probability': float(probability),
                'input_df': input_df
            }

            # SHAP attempt (safe)
            try:
                # Use final_estimator_ if Tree; else fallback
                if hasattr(stack_model, 'final_estimator_'):
                    expl = shap.Explainer(stack_model, X_train)
                    shap_values = expl(input_scaled)
                    # shap_values.values shape: (1, n_features) or list
                    # Build a simple shap_df with absolute impact
                    feature_names = input_df.columns.tolist()
                    vals = np.abs(shap_values.values).sum(axis=0) if shap_values.values.ndim > 1 else np.abs(shap_values.values)
                    shap_df = pd.DataFrame({
                        'Feature': feature_names,
                        'Impact': np.array(vals).flatten(),
                    }).sort_values('Impact', ascending=False).reset_index(drop=True)
                else:
                    shap_df = pd.DataFrame()
            except Exception as e:
                shap_df = pd.DataFrame()

            # Display results
            col_pred1, col_pred2 = st.columns([2, 1])
            with col_pred1:
                st.markdown(f"""
                    <div style="background-color: {risk_color}22; padding: 20px; border-radius: 10px; border: 2px solid {risk_color};">
                        <div style="font-size: 16px; color: #666; margin-bottom: 10px;">Predicted Stroke Risk</div>
                        <div style="font-size: 48px; font-weight: bold; color: {risk_color};">{probability*100:.1f}%</div>
                        <div style="font-size: 20px; font-weight: 600; color: {risk_color}; margin-top: 10px;">Risk Level: {risk_level}</div>
                    </div>
                """, unsafe_allow_html=True)

            with col_pred2:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=probability*100,
                    title={'text': "Risk Score"},
                    delta={'reference': 50},
                    gauge={'axis': {'range': [0, 100]},
                           'bar': {'color': risk_color},
                           'steps': [{'range': [0, 30], 'color': "#e6f7ff"},
                                     {'range': [30, 70], 'color': "#fff4e6"},
                                     {'range': [70, 100], 'color': "#ffe6e6"}],
                           'threshold': {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': 90}}
                ))
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)

            st.markdown("<div class='subsection'>Feature Importance (SHAP Analysis)</div>", unsafe_allow_html=True)
            if not shap_df.empty:
                fig_shap = px.bar(shap_df.head(8), x='Impact', y='Feature', orientation='h',
                                 title="Top Features Influencing Your Prediction")
                fig_shap.update_layout(height=380)
                st.plotly_chart(fig_shap, use_container_width=True)
            else:
                st.info("SHAP explanations unavailable for this model configuration.")

            # Personalized recommendations (same logic as before)
            st.markdown("<div class='subsection'>Personalized Recommendations</div>", unsafe_allow_html=True)
            recommendations = []
            if age > 60:
                recommendations.append("👴 **Age Factor**: At 60+, regular check-ups are crucial. Schedule annual health assessments.")
            if systolic > 140 or diastolic > 90:
                recommendations.append("🩸 **High Blood Pressure**: Monitor daily. Consider medication and reducing sodium intake.")
            if glucose > 150:
                recommendations.append("🍬 **High Glucose**: Test for diabetes. Reduce sugar intake and increase exercise.")
            if bmi > 30:
                recommendations.append("⚖️ **Weight Management**: Maintain a healthy weight through balanced diet and exercise.")
            if smoking == "smokes":
                recommendations.append("🚭 **Smoking Cessation**: Quitting smoking significantly reduces stroke risk.")
            if activity_map[activity] < 3:
                recommendations.append("🏃 **Physical Activity**: Aim for 150 minutes of moderate exercise weekly.")
            if total_chol > 240:
                recommendations.append("🥕 **Cholesterol**: Adopt a heart-healthy diet low in saturated fats.")
            if family_stroke == "Yes":
                recommendations.append("👨‍👩‍👧 **Family History**: Increased vigilance needed. Regular monitoring recommended.")

            if recommendations:
                for rec in recommendations:
                    st.info(rec)
            else:
                st.success("✅ Maintain current healthy habits!")

            # PDF Download (if ReportLab installed)
            st.markdown("<div class='subsection'>📄 Download Report</div>", unsafe_allow_html=True)
            pdf_buffer = generate_pdf_report(user_features, probability, risk_level, recommendations, shap_df if not shap_df.empty else pd.DataFrame())
            if pdf_buffer:
                st.download_button(
                    label="📥 Download PDF Report",
                    data=pdf_buffer,
                    file_name=f"Stroke_Risk_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf"
                )

# -------------------------
# PAGE: Explore Data (user-driven visualizations)
# -------------------------
elif page == "📊 Explore Data":
    st.markdown("<div class='section-header'>Exploratory Data Analysis (User-driven)</div>", unsafe_allow_html=True)
    st.markdown("<div style='color:#555;'>Visual comparisons are generated based on the most recent user prediction (Predict Risk).</div>", unsafe_allow_html=True)

    if not st.session_state.get('last_user'):
        st.warning("No user prediction found. Go to 'Predict Risk', fill the form and click Predict to generate personalized visualizations.")
    else:
        last = st.session_state['last_user']
        user_feats = last['features']
        prob = last['probability']

        # Bar chart: user's numeric values vs dataset averages
        numeric_keys = ['age', 'bmi', 'avg_glucose_level', 'systolic_bp', 'diastolic_bp', 'total_cholesterol', 'ldl_cholesterol', 'hdl_cholesterol']
        user_vals = []
        avg_vals = []
        labels = []
        for k in numeric_keys:
            if k in user_feats:
                user_vals.append(float(user_feats[k]))
                avg_vals.append(float(df[k].mean()))
                labels.append(k.replace('_', ' ').title())

        df_compare = pd.DataFrame({
            'Metric': labels,
            'User': user_vals,
            'Dataset Average': avg_vals
        })

        fig_compare = go.Figure()
        fig_compare.add_trace(go.Bar(x=df_compare['Metric'], y=df_compare['Dataset Average'], name='Dataset Average'))
        fig_compare.add_trace(go.Bar(x=df_compare['Metric'], y=df_compare['User'], name='Your Value'))
        fig_compare.update_layout(title="Your Values vs Dataset Averages", barmode='group', height=420, yaxis_title='Value')
        st.plotly_chart(fig_compare, use_container_width=True)

        st.markdown("---")

        # Correlation heatmap highlighting relationships between user's high-risk binary features and stroke
        # We'll compute correlations for selected high-risk features with the target 'stroke'
        high_risk_features = ['hypertension', 'heart_disease', 'diagnosed_diabetes', 'prior_tia', 'family_history_stroke']
        # If user provided a value for them, include their provided value to annotate
        corr_df = df[high_risk_features + ['stroke']].corr()
        # We will visualize only the correlations against 'stroke'
        corr_with_stroke = corr_df[['stroke']].loc[high_risk_features].reset_index().rename(columns={'index': 'Feature', 'stroke': 'Correlation'})

        # Create a heatmap-style bar (since it's 1-d) or matrix for better visuals
        fig_corr = px.imshow(df[high_risk_features + ['stroke']].corr(), 
                             labels=dict(x="Feature", y="Feature", color="Correlation"),
                             x=high_risk_features + ['stroke'], y=high_risk_features + ['stroke'],
                             color_continuous_scale='RdBu', zmin=-1, zmax=1, aspect='auto')
        fig_corr.update_layout(title="Correlation Matrix (selected high-risk features vs stroke)", height=520)
        # Annotate user's values along the left as a table
        user_annotation = {k: user_feats.get(k, None) for k in high_risk_features}
        st.plotly_chart(fig_corr, use_container_width=True)
        st.markdown("**Your high-risk features:**")
        ann_cols = st.columns(len(high_risk_features))
        for i, k in enumerate(high_risk_features):
            val = user_feats.get(k, 0)
            txt = "Yes" if int(val) == 1 else "No"
            color = "#dc3545" if int(val) == 1 else "#0d6efd"
            with ann_cols[i]:
                st.markdown(f"<div style='padding:8px; border-radius:8px; background:white; text-align:center;'><strong style='color:black;'>{k.replace('_',' ').title()}</strong><div style='color:{color}; margin-top:6px;'>{txt}</div></div>", unsafe_allow_html=True)

        st.markdown("---")
        # A small table showing correlation with stroke and the user's value next to it
        corr_with_stroke['User Value'] = corr_with_stroke['Feature'].apply(lambda x: 'Yes' if user_feats.get(x, 0) == 1 else 'No')
        corr_with_stroke = corr_with_stroke.rename(columns={'Feature': 'Feature', 'Correlation': 'Corr with Stroke'})
        st.markdown("<div class='subsection'>Relationship of your high-risk factors with stroke (correlation)</div>", unsafe_allow_html=True)
        st.dataframe(corr_with_stroke.set_index('Feature').round(3), use_container_width=True)

# -------------------------
# PAGE: Model Performance
# -------------------------
elif page == "📈 Model Performance":
    # Using custom HTML metric cards (replaces st.metric) so we can force label & value color to black
    st.markdown("<div class='section-header'>Model Comparison & Performance</div>", unsafe_allow_html=True)
    st.markdown("<div style='color:#555;'>Select models to compare. The Stacking Ensemble is always included as the benchmark.</div>", unsafe_allow_html=True)

    left_col, right_col = st.columns([1, 3])
    with left_col:
        st.markdown("<div class='subsection'>Choose models</div>", unsafe_allow_html=True)
        selectable_models = ['Random Forest', 'SVM', 'Logistic Regression', 'KNN', 'Naive Bayes']
        selected_models = st.multiselect("Choose models to compare", selectable_models, default=['Random Forest', 'SVM'])

    # Prepare metric values (ensure stack_metrics exists and has keys)
    # Example: stack_metrics = {'accuracy': 0.724, 'precision': 0.205, 'recall': 0.136, 'f1': 0.164}
    # If stack_metrics might be missing keys, fall back to 0.0
    def safe_val(d, k):
        return d.get(k, 0.0) if isinstance(d, dict) else 0.0

    m_accuracy = safe_val(stack_metrics, 'accuracy')
    m_precision = safe_val(stack_metrics, 'precision')
    m_recall = safe_val(stack_metrics, 'recall')
    m_f1 = safe_val(stack_metrics, 'f1')

    with right_col:
        st.markdown("<div class='subsection'>Stacking Ensemble (Benchmark)</div>", unsafe_allow_html=True)
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)

        # Render a HTML card per metric so we control label + number color exactly
        cards = [
            ("Accuracy", m_accuracy),
            ("Precision", m_precision),
            ("Recall", m_recall),
            ("F1-Score", m_f1)
        ]

        for (label, value), col in zip(cards, [col_m1, col_m2, col_m3, col_m4]):
            # You can tweak padding / font-size / border-radius to match your desired style
            html = f"""
            <div style="
                background: white;
                border-radius: 10px;
                padding: 18px 16px;
                text-align: center;
                box-shadow: 0 2px 6px rgba(0,0,0,0.12);
                min-height: 86px;
                display:flex;
                flex-direction:column;
                justify-content:center;
            ">
                <div style="font-size:14px; font-weight:600; color: #000000; opacity:0.9;">{label}</div>
                <div style="font-size:28px; font-weight:600; color: #000000; margin-top:6px;">{value:.3f}</div>
            </div>
            """
            with col:
                st.markdown(html, unsafe_allow_html=True)

    # Collect metrics for selected models (and include stacking)
    metrics_data = []
    # Add stacking as a row (safe defaults)
    stack_row = {
        'Model': 'Stacking Ensemble',
        'accuracy': m_accuracy,
        'precision': m_precision,
        'recall': m_recall,
        'f1': m_f1
    }
    metrics_data.append(stack_row)

    for model_name in selected_models:
        model_obj, metrics = train_individual_model(model_name, X_train, X_test, y_train, y_test)
        if metrics:
            metrics['Model'] = model_name
            metrics_data.append({
                'Model': model_name,
                'accuracy': metrics.get('accuracy', 0.0),
                'precision': metrics.get('precision', 0.0),
                'recall': metrics.get('recall', 0.0),
                'f1': metrics.get('f1', 0.0)
            })

    if metrics_data:
        metrics_df = pd.DataFrame(metrics_data)
        # Melt for grouped bar chart
        melt_df = metrics_df.melt(
            id_vars='Model',
            value_vars=['accuracy', 'precision', 'recall', 'f1'],
            var_name='Metric',
            value_name='Score'
        )
        # Plot: model names on x-axis, metric scores on y-axis, grouped by metric
        fig_compare = px.bar(
            melt_df,
            x='Model',
            y='Score',
            color='Metric',
            barmode='group',
            title="Model Performance (Stacking Ensemble benchmark included)"
        )
        fig_compare.update_layout(height=480, xaxis_title="Model", yaxis_title="Score (0-1)")
        st.plotly_chart(fig_compare, use_container_width=True)

        st.markdown("<div class='subsection'>Detailed Metrics Table</div>", unsafe_allow_html=True)
        st.dataframe(metrics_df.set_index('Model').round(4), use_container_width=True)
    else:
        st.info("No models selected. Choose models from the left to compare.")

# -------------------------
# PAGE: Stroke Information
# -------------------------
elif page == "ℹ️ Stroke Information":
    st.markdown("<div class='section-header'>Understanding Stroke</div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='subsection'>🩸 Types of Stroke</div>", unsafe_allow_html=True)
        st.info("""
        **Ischemic Stroke (85%)**: Caused by a blood clot blocking blood flow to the brain. Most common type.

        **Hemorrhagic Stroke (15%)**: Caused by a ruptured blood vessel bleeding into the brain.

        **TIA (Mini-Stroke)**: Temporary blockage. Warning sign of future stroke.
        """)
    with col2:
        st.markdown("<div class='subsection'>⚠️ FAST Test (Recognize Signs)</div>", unsafe_allow_html=True)
        st.warning("""
        **F**ace Drooping: One side of face droops or feels numb

        **A**rm Weakness: One arm is weak or numb

        **S**peech Difficulty: Slurred or confused speech

        **T**ime to Call 911: If any signs appear, call immediately!
        """)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown("<div class='subsection'>🏥 Risk Factors</div>", unsafe_allow_html=True)
        st.info("""
        • High blood pressure
        • High cholesterol
        • Smoking
        • Obesity (BMI > 30)
        • Physical inactivity
        • Diabetes
        • Heart disease
        • Family history
        • Age (60+)
        • Excessive alcohol
        • Atrial fibrillation
        • Previous stroke or TIA
        """)
    with col4:
        st.markdown("<div class='subsection'>✅ Prevention Tips</div>", unsafe_allow_html=True)
        st.success("""
        • Monitor blood pressure regularly
        • Maintain healthy cholesterol levels
        • Exercise 150 min/week (moderate intensity)
        • Eat heart-healthy diet (reduce sodium)
        • Quit smoking and limit alcohol
        • Maintain healthy weight
        • Manage diabetes and stress
        • Take prescribed medications
        • Know your family history
        • Regular health check-ups
        """)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("""
    <div style='text-align: center; padding: 10px; color: #666; font-size: 13px;'>
    <strong>Disclaimer:</strong> This tool is for educational purposes only. It is not a substitute for professional medical advice.
    Always consult with a healthcare provider for medical decisions.
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("""
<div style='text-align: center; padding: 10px; color: #999; font-size: 12px;'>
<p>Advanced Brain Stroke Prediction System v1.0 | Powered by Streamlit & Machine Learning</p>
<p>Built with: Python | Scikit-learn | SHAP | Plotly</p>
</div>
""", unsafe_allow_html=True)
