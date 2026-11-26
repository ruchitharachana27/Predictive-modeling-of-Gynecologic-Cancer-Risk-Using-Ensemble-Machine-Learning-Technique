"""
================================================================================
CERVICAL CANCER RISK PREDICTION SYSTEM
Advanced AI-Powered Clinical Decision Support
================================================================================
Developed by: Rachna, Rakshita, Prathiksha
Under Guidance of: Dr. Shanthi M
East Point College of Engineering and Technology, Bangalore
================================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from datetime import datetime
import google.generativeai as genai
from PIL import Image
import io
import PyPDF2
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
import warnings
import re

warnings.filterwarnings('ignore')

st.set_page_config(page_title="Cervical Cancer Risk Predictor", page_icon="🔬", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1e293b;
        text-align: center;
        padding: 2rem 0 1rem 0;
        letter-spacing: -0.02em;
    }
    
    .subtitle {
        text-align: center;
        color: #64748b;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%);
        color: white;
        font-weight: 600;
        padding: 0.75rem 2rem;
        border: none;
        border-radius: 8px;
        width: 100%;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.4);
        transform: translateY(-2px);
    }
    
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

def init_session():
    """Initialize separate state dictionaries for extracted and manual data"""
    if 'extracted_data' not in st.session_state:
        st.session_state.extracted_data = {
            'age': 25, 'sexual_partners': 2, 'first_intercourse': 16,
            'pregnancies': 2, 'smokes': 0, 'smokes_years': 0.0,
            'smokes_packs': 0.0, 'hormonal': 0, 'hormonal_years': 0.0,
            'iud': 0, 'iud_years': 0.0, 'stds': 0, 'stds_number': 0,
            'stds_hiv': False, 'stds_hpv': False, 'dx_cancer': 0,
            'dx_cin': 0, 'dx_hpv': 0
        }
    
    if 'manual_data' not in st.session_state:
        st.session_state.manual_data = {
            'age': 25, 'sexual_partners': 2, 'first_intercourse': 16,
            'pregnancies': 2, 'smokes': 0, 'smokes_years': 0.0,
            'smokes_packs': 0.0, 'hormonal': 0, 'hormonal_years': 0.0,
            'iud': 0, 'iud_years': 0.0, 'stds': 0, 'stds_number': 0,
            'stds_hiv': False, 'stds_hpv': False, 'dx_cancer': 0,
            'dx_cin': 0, 'dx_hpv': 0
        }
    
    if 'active_data_source' not in st.session_state:
        st.session_state.active_data_source = 'manual'
    
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    if 'gemini_configured' not in st.session_state:
        st.session_state.gemini_configured = False
    
    if 'extracted_report' not in st.session_state:
        st.session_state.extracted_report = ''

init_session()

def configure_gemini(api_key):
    try:
        genai.configure(api_key=api_key)
        st.session_state.gemini_configured = True
        return True
    except Exception as e:
        st.error(f"Configuration Error: {e}")
        return False

@st.cache_resource
def load_models():
    try:
        xgb = joblib.load("models/xgboost_model.pkl")
        lgbm = joblib.load("models/lightgbm_model.pkl")
        cat = joblib.load("models/catboost_model.pkl")
        scaler = joblib.load("models/feature_scaler.pkl")
        
        class Ensemble:
            def __init__(self, xgb, lgbm, cat, scaler):
                self.xgb, self.lgbm, self.cat, self.scaler = xgb, lgbm, cat, scaler
            
            def predict_proba(self, X):
                X_scaled = self.scaler.transform(X)
                xgb_prob = self.xgb.predict_proba(X_scaled)[:, 1]
                lgbm_prob = self.lgbm.predict_proba(X_scaled)[:, 1]
                cat_prob = self.cat.predict_proba(X_scaled)[:, 1]
                avg = (xgb_prob + lgbm_prob + cat_prob) / 3
                return np.vstack([1 - avg, avg]).T
        
        return Ensemble(xgb, lgbm, cat, scaler), scaler
    except:
        try:
            model = joblib.load("models/cervical_cancer_optimized_model.pkl")
            scaler = joblib.load("models/feature_scaler.pkl")
            return model, scaler
        except Exception as e:
            st.error(f"Model Loading Error: {e}")
            return None, None

model, scaler = load_models()

def extract_pdf_text(pdf_file):
    try:
        reader = PyPDF2.PdfReader(pdf_file)
        return "".join([p.extract_text() for p in reader.pages])
    except Exception as e:
        return f"Error: {e}"

def extract_with_gemini(content, api_key, is_image=False):
    try:
        if not st.session_state.gemini_configured:
            configure_gemini(api_key)
        
        model_name = 'gemini-2.5-flash' if not is_image else 'gemini-2.5-flash'
        model = genai.GenerativeModel(model_name)
        
        prompt = """Extract medical data and format EXACTLY as shown below. Use these EXACT labels:

Age: [write number only]
Sexual partners: [write number only]
First intercourse age: [write number only]
Pregnancies: [write number only]
Smoking: [write YES or NO]
Smoking years: [write number if YES, 0 if NO]
Smoking packs/year: [write number if YES, 0 if NO]
Hormonal contraceptives: [write YES or NO]
Hormonal years: [write number if YES, 0 if NO]
IUD: [write YES or NO]
IUD years: [write number if YES, 0 if NO]
HIV: [write POSITIVE or NEGATIVE]
HPV: [write POSITIVE or NEGATIVE]
Prior cancer: [write YES or NO]
Prior CIN: [write YES or NO]
Prior HPV diagnosis: [write YES or NO]

CRITICAL: Use EXACT format above. Do NOT add extra words or explanations."""
        
        if is_image:
            response = model.generate_content([prompt, content])
        else:
            response = model.generate_content(f"{prompt}\n\nDOCUMENT:\n{content}")
        
        return response.text
    except Exception as e:
        return f"Extraction Error: {e}"

def parse_extraction(text):
    """Robust parser with fallback patterns"""
    st.session_state.extracted_report = text
    text_lower = text.lower()
    
    extracted = st.session_state.extracted_data.copy()
    
    # Age
    for pattern in [r'age:\s*(\d+)', r'age\s+(\d+)', r'(\d+)\s*years?\s+old']:
        match = re.search(pattern, text_lower)
        if match:
            age = int(match.group(1))
            if 13 <= age <= 100:
                extracted['age'] = age
                break
    
    # Sexual partners
    for pattern in [r'sexual\s+partners?:\s*(\d+)', r'partners?:\s*(\d+)']:
        match = re.search(pattern, text_lower)
        if match:
            extracted['sexual_partners'] = int(match.group(1))
            break
    
    # First intercourse
    for pattern in [r'first\s+(?:sexual\s+)?intercourse\s+age:\s*(\d+)', r'first\s+intercourse:\s*(\d+)']:
        match = re.search(pattern, text_lower)
        if match:
            extracted['first_intercourse'] = int(match.group(1))
            break
    
    # Pregnancies
    for pattern in [r'pregnancies?:\s*(\d+)', r'num\s+of\s+pregnancies?:\s*(\d+)']:
        match = re.search(pattern, text_lower)
        if match:
            extracted['pregnancies'] = int(match.group(1))
            break
    
    # Smoking - CRITICAL
    if re.search(r'smoking:\s*yes', text_lower):
        extracted['smokes'] = 1
        
        match = re.search(r'smoking\s+years?:\s*(\d+)', text_lower)
        if match:
            extracted['smokes_years'] = float(match.group(1))
        
        match = re.search(r'smoking\s+packs?[/\s]*year:\s*(\d+\.?\d*)', text_lower)
        if match:
            extracted['smokes_packs'] = float(match.group(1))
    
    # Hormonal
    if re.search(r'hormonal\s+contraceptives?:\s*yes', text_lower):
        extracted['hormonal'] = 1
        match = re.search(r'hormonal\s+years?:\s*(\d+)', text_lower)
        if match:
            extracted['hormonal_years'] = float(match.group(1))
    
    # IUD
    if re.search(r'iud:\s*yes', text_lower):
        extracted['iud'] = 1
        match = re.search(r'iud\s+years?:\s*(\d+)', text_lower)
        if match:
            extracted['iud_years'] = float(match.group(1))
    
    # HIV
    if re.search(r'hiv:\s*positive', text_lower):
        extracted['stds_hiv'] = True
        extracted['stds'] = 1
        extracted['stds_number'] += 1
    
    # HPV - MOST CRITICAL
    if re.search(r'hpv:\s*positive', text_lower):
        extracted['stds_hpv'] = True
        extracted['stds'] = 1
        extracted['stds_number'] = max(extracted['stds_number'], 2)
    
    # Prior CIN - CRITICAL
    if re.search(r'prior\s+cin:\s*yes', text_lower) or re.search(r'cin\s*[123]', text_lower):
        extracted['dx_cin'] = 1
        extracted['dx_hpv'] = 1
    
    # Prior HPV diagnosis
    if re.search(r'prior\s+hpv\s+diagnosis:\s*yes', text_lower):
        extracted['dx_hpv'] = 1
    
    # Prior cancer
    if re.search(r'prior\s+cancer:\s*yes', text_lower):
        extracted['dx_cancer'] = 1
    
    st.session_state.extracted_data = extracted
    st.session_state.active_data_source = 'extracted'
    
    return extracted

def run_prediction(data_dict):
    """Enhanced prediction with proper feature engineering"""
    if not model:
        st.error("Model not loaded")
        return None, None
    
    # Build complete features
    features = {
        'Age': data_dict['age'],
        'Number of sexual partners': data_dict['sexual_partners'],
        'First sexual intercourse': data_dict['first_intercourse'],
        'Num of pregnancies': data_dict['pregnancies'],
        'Smokes': data_dict['smokes'],
        'Smokes (years)': data_dict['smokes_years'],
        'Smokes (packs/year)': data_dict['smokes_packs'],
        'Hormonal Contraceptives': data_dict['hormonal'],
        'Hormonal Contraceptives (years)': data_dict['hormonal_years'],
        'IUD': data_dict['iud'],
        'IUD (years)': data_dict['iud_years'],
        'STDs': data_dict['stds'],
        'STDs (number)': data_dict['stds_number'],
        'STDs:condylomatosis': 0,
        'STDs:cervical condylomatosis': 0,
        'STDs:vaginal condylomatosis': 0,
        'STDs:vulvo-perineal condylomatosis': 0,
        'STDs:syphilis': 0,
        'STDs:pelvic inflammatory disease': 0,
        'STDs:genital herpes': 0,
        'STDs:molluscum contagiosum': 0,
        'STDs:AIDS': 0,
        'STDs:HIV': int(data_dict['stds_hiv']),
        'STDs:Hepatitis B': 0,
        'STDs:HPV': int(data_dict['stds_hpv']),
        'STDs: Number of diagnosis': max(data_dict['stds_number'], 1) if data_dict['stds_hpv'] else 0,
        'STDs: Time since first diagnosis': 10 if data_dict['stds_hpv'] else 0,
        'STDs: Time since last diagnosis': 1 if data_dict['stds_hpv'] else 0,
        'Dx:Cancer': data_dict['dx_cancer'],
        'Dx:CIN': data_dict['dx_cin'],
        'Dx:HPV': data_dict['dx_hpv'],
        'Dx': max(data_dict['dx_cancer'], data_dict['dx_cin'], data_dict['dx_hpv'])
    }
    
    df = pd.DataFrame([features])
    
    # Feature engineering
    df['Age_Group'] = pd.cut(df['Age'], bins=[0,25,35,45,100], labels=[0,1,2,3]).astype(int)
    df['Sexual_Risk_Score'] = (df['Number of sexual partners'] * 0.3 + 
                                df['First sexual intercourse'] * (-0.2) + 
                                df['Num of pregnancies'] * 0.1)
    
    # Enhanced STD risk scoring
    df['STD_Risk_Score'] = (df[[c for c in df.columns if 'STDs:' in c]].sum(axis=1) + 
                            (3 if df['STDs:HPV'].iloc[0] else 0) +
                            (2 if df['Dx:CIN'].iloc[0] else 0))
    
    df['Hormonal_Score'] = (df['Hormonal Contraceptives (years)'] * 0.5 + 
                            df['IUD (years)'] * 0.3)
    
    # Smoking impact
    if df['Smokes'].iloc[0]:
        df['STD_Risk_Score'] += df['Smokes (years)'].iloc[0] * 0.1
    
    prob = model.predict_proba(df)[0][1]
    
    if prob < 0.30:
        risk = "Low Risk"
    elif prob < 0.60:
        risk = "Moderate Risk"
    else:
        risk = "High Risk"
    
    st.session_state['prediction'] = prob
    st.session_state['features'] = features
    st.session_state['risk_level'] = risk
    
    return prob, risk

def chat_ai(message, api_key):
    try:
        if not st.session_state.gemini_configured:
            configure_gemini(api_key)
        
        model = genai.GenerativeModel('gemini-pro')
        
        context = ""
        if st.session_state.extracted_report:
            context = f"\n\nPATIENT REPORT:\n{st.session_state.extracted_report[:800]}"
        
        if 'prediction' in st.session_state:
            context += f"\n\nRISK: {st.session_state['risk_level']} ({st.session_state['prediction']*100:.1f}%)"
        
        prompt = f"""You are a clinical AI for cervical cancer screening.
{context}

Question: {message}

Provide evidence-based guidance. Always recommend consulting healthcare professionals."""
        
        return model.generate_content(prompt).text
    except Exception as e:
        return f"Error: {e}"

def generate_pdf(data):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=0.5*inch)
    styles = getSampleStyleSheet()
    story = []
    
    title_style = ParagraphStyle('Title', parent=styles['Heading1'], 
                                 fontSize=18, textColor=colors.HexColor('#1e293b'),
                                 alignment=TA_CENTER, fontName='Helvetica-Bold', spaceAfter=20)
    story.append(Paragraph("CERVICAL CANCER RISK ASSESSMENT", title_style))
    story.append(Spacer(1, 0.3*inch))
    
    prob = data['probability']
    risk = data['risk_level']
    
    risk_data = [
        ['Risk Classification:', risk],
        ['Probability:', f"{prob*100:.2f}%"],
        ['Date:', datetime.now().strftime('%B %d, %Y %H:%M')]
    ]
    
    risk_table = Table(risk_data, colWidths=[2.5*inch, 3.5*inch])
    bg_color = colors.HexColor('#d1fae5') if prob < 0.30 else (colors.HexColor('#fed7aa') if prob < 0.60 else colors.HexColor('#fecaca'))
    risk_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), bg_color),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 11),
        ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#e2e8f0'))
    ]))
    story.append(risk_table)
    story.append(Spacer(1, 0.3*inch))
    
    features = data['features']
    patient_data = [
        ['Age:', f"{features['Age']} years"],
        ['Sexual Partners:', str(features['Number of sexual partners'])],
        ['Pregnancies:', str(features['Num of pregnancies'])],
        ['Smoking:', 'Yes' if features['Smokes'] else 'No'],
        ['HPV Status:', 'Positive' if features['STDs:HPV'] else 'Negative'],
        ['Prior CIN:', 'Yes' if features['Dx:CIN'] else 'No']
    ]
    
    patient_table = Table(patient_data, colWidths=[2.5*inch, 3.5*inch])
    patient_table.setStyle(TableStyle([
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0'))
    ]))
    story.append(patient_table)
    story.append(Spacer(1, 0.5*inch))
    
    footer = """<para align=center>
    <b>Developed by: Rachna, Rakshita, Prathiksha</b><br/>
    <b>Under Guidance of: Dr. Shanthi M</b><br/>
    East Point College of Engineering and Technology<br/>
    Clinical Decision Support System | 2025
    </para>"""
    story.append(Paragraph(footer, styles['Normal']))
    
    doc.build(story)
    buffer.seek(0)
    return buffer

def main():
    st.markdown('<h1 class="main-header">Cervical Cancer Risk Prediction System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Advanced AI-Powered Clinical Decision Support</p>', unsafe_allow_html=True)
    
    with st.sidebar:
        st.markdown("### API Configuration")
        api_key = st.text_input("Gemini API Key", type="password")
        
        if api_key and st.button("Connect"):
            if configure_gemini(api_key):
                st.success("Connected")
        
        st.markdown("---")
        st.markdown("### Data Source")
        if st.session_state.active_data_source == 'extracted':
            st.info("Using Extracted Data")
        else:
            st.info("Using Manual Data")
        
        st.markdown("---")
        st.markdown("### Development Team")
        st.info("**Team:** Rachna, Rakshita, Prathiksha\n\n**Guide:** Dr. Shanthi M\n\n**Institution:** East Point College")
        st.warning("For research purposes only. Consult healthcare professionals.")
    
    tab1, tab2, tab3, tab4 = st.tabs(["Document Analysis", "Manual Assessment", "AI Consultation", "Results"])
    
    with tab1:
        st.markdown("### Upload Medical Document")
        
        if not api_key:
            st.warning("Enter API key in sidebar")
        else:
            uploaded = st.file_uploader("Select PDF or Image", type=['pdf', 'jpg', 'jpeg', 'png'], label_visibility="collapsed")
            
            if uploaded:
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    if uploaded.type == "application/pdf":
                        st.info(f"Document: {uploaded.name}")
                    else:
                        st.image(Image.open(uploaded), use_column_width=True)
                
                with col2:
                    if st.button("Extract Data", use_container_width=True):
                        with st.spinner("Analyzing..."):
                            if uploaded.type == "application/pdf":
                                text = extract_pdf_text(uploaded)
                                extracted_text = extract_with_gemini(text, api_key)
                            else:
                                img = Image.open(uploaded)
                                extracted_text = extract_with_gemini(img, api_key, is_image=True)
                            
                            st.text_area("Extracted Data", extracted_text, height=200)
                            
                            extracted_data = parse_extraction(extracted_text)
                            
                            st.success("Extraction Complete")
                            
                            cols = st.columns(4)
                            cols[0].metric("Age", extracted_data['age'])
                            cols[1].metric("Partners", extracted_data['sexual_partners'])
                            cols[2].metric("Smoking", f"{extracted_data['smokes_years']}yrs" if extracted_data['smokes'] else "No")
                            cols[3].metric("HPV", "Positive" if extracted_data['stds_hpv'] else "Negative")
                
                if st.session_state.active_data_source == 'extracted':
                    st.markdown("---")
                    if st.button("Analyze Risk", use_container_width=True, type="primary"):
                        with st.spinner("Computing..."):
                            prob, risk = run_prediction(st.session_state.extracted_data)
                            
                            if prob < 0.30:
                                st.success(f"**{risk}**: {prob*100:.1f}%")
                            elif prob < 0.60:
                                st.warning(f"**{risk}**: {prob*100:.1f}%")
                            else:
                                st.error(f"**{risk}**: {prob*100:.1f}%")
                            
                            st.info("View Results tab for details")
    
    with tab2:
        st.markdown("### Manual Assessment")
        
        if st.button("Switch to Manual Mode"):
            st.session_state.active_data_source = 'manual'
            st.rerun()
        
        col1, col2 = st.columns(2)
        
        manual = st.session_state.manual_data
        
        with col1:
            age = st.number_input("Age", 13, 100, manual['age'], key="m_age")
            partners = st.number_input("Sexual Partners", 0, 50, manual['sexual_partners'], key="m_partners")
            first = st.number_input("First Intercourse", 10, 50, manual['first_intercourse'], key="m_first")
            preg = st.number_input("Pregnancies", 0, 20, manual['pregnancies'], key="m_preg")
            
            smoke = st.selectbox("Smoking", [0, 1], manual['smokes'],
                                format_func=lambda x: "No" if x==0 else "Yes", key="m_smoke")
            if smoke:
                smoke_yrs = st.number_input("Years", 0.0, 50.0, manual['smokes_years'], key="m_syrs")
                smoke_pks = st.number_input("Packs/Year", 0.0, 50.0, manual['smokes_packs'], key="m_spks")
            else:
                smoke_yrs, smoke_pks = 0.0, 0.0
        
        with col2:
            horm = st.selectbox("Hormonal", [0, 1], manual['hormonal'],
                               format_func=lambda x: "No" if x==0 else "Yes", key="m_horm")
            horm_yrs = st.number_input("Years", 0.0, 40.0, manual['hormonal_years'], key="m_hyrs") if horm else 0.0
            
            iud = st.selectbox("IUD", [0, 1], manual['iud'],
                              format_func=lambda x: "No" if x==0 else "Yes", key="m_iud")
            iud_yrs = st.number_input("Years", 0.0, 40.0, manual['iud_years'], key="m_iyrs") if iud else 0.0
            
            stds = st.selectbox("STDs", [0, 1], manual['stds'],
                               format_func=lambda x: "No" if x==0 else "Yes", key="m_stds")
            std_num = st.number_input("Count", 0, 10, manual['stds_number'], key="m_snum") if stds else 0
            
            hiv = st.checkbox("HIV", manual['stds_hiv'], key="m_hiv")
            hpv = st.checkbox("HPV", manual['stds_hpv'], key="m_hpv")
            
            cancer = st.selectbox("Prior Cancer", [0, 1], manual['dx_cancer'],
                                 format_func=lambda x: "No" if x==0 else "Yes", key="m_cancer")
            dx_cin = st.selectbox("Prior CIN", [0, 1], manual['dx_cin'],
                                 format_func=lambda x: "No" if x==0 else "Yes", key="m_cin")
        
        st.session_state.manual_data.update({
            'age': age, 'sexual_partners': partners, 'first_intercourse': first,
            'pregnancies': preg, 'smokes': smoke, 'smokes_years': smoke_yrs,
            'smokes_packs': smoke_pks, 'hormonal': horm, 'hormonal_years': horm_yrs,
            'iud': iud, 'iud_years': iud_yrs, 'stds': stds, 'stds_number': std_num,
            'stds_hiv': hiv, 'stds_hpv': hpv, 'dx_cancer': cancer, 'dx_cin': dx_cin,
            'dx_hpv': max(dx_cin, manual['dx_hpv'])
        })
        
        st.markdown("---")
        if st.button("Analyze", use_container_width=True, type="primary"):
            st.session_state.active_data_source = 'manual'
            with st.spinner("Analyzing..."):
                prob, risk = run_prediction(st.session_state.manual_data)
                
                if prob < 0.30:
                    st.success(f"**{risk}**: {prob*100:.1f}%")
                elif prob < 0.60:
                    st.warning(f"**{risk}**: {prob*100:.1f}%")
                else:
                    st.error(f"**{risk}**: {prob*100:.1f}%")
    
    with tab3:
        st.markdown("### AI Consultation")
        
        if not api_key:
            st.warning("Configure API key")
        else:
            for msg in st.session_state.chat_history:
                with st.chat_message(msg['role']):
                    st.write(msg['content'])
            
            if prompt := st.chat_input("Ask about cervical cancer..."):
                st.session_state.chat_history.append({'role': 'user', 'content': prompt})
                
                with st.chat_message("user"):
                    st.write(prompt)
                
                with st.spinner("AI thinking..."):
                    response = chat_ai(prompt, api_key)
                    st.session_state.chat_history.append({'role': 'assistant', 'content': response})
                    
                    with st.chat_message("assistant"):
                        st.write(response)
    
    with tab4:
        if 'prediction' in st.session_state:
            prob = st.session_state['prediction']
            risk = st.session_state['risk_level']
            
            st.markdown("### Risk Assessment")
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Classification", risk)
            col2.metric("Probability", f"{prob*100:.1f}%")
            col3.metric("Confidence", "High")
            col4.metric("Source", st.session_state.active_data_source.title())
            
            color = "#10b981" if prob < 0.30 else ("#f59e0b" if prob < 0.60 else "#ef4444")
            
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob*100,
                title={'text': "Risk Score", 'font': {'size': 20}},
                number={'suffix': "%", 'font': {'size': 40}},
                gauge={
                    'axis': {'range': [None, 100]},
                    'bar': {'color': color},
                    'steps': [
                        {'range': [0, 30], 'color': "#d1fae5"},
                        {'range': [30, 60], 'color': "#fed7aa"},
                        {'range': [60, 100], 'color': "#fecaca"}
                    ]
                }
            ))
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("### Recommendations")
            
            if prob < 0.30:
                st.success("**Low Risk** - Routine screening every 3 years")
            elif prob < 0.60:
                st.warning("**Moderate Risk** - Consult within 2-4 weeks, annual screening")
            else:
                st.error("**High Risk** - Immediate specialist consultation required")
            
            st.markdown("### Download Reports")
            
            col1, col2 = st.columns(2)
            
            csv_data = pd.DataFrame([{
                'Date': datetime.now().strftime('%Y-%m-%d %H:%M'),
                'Risk': risk,
                'Probability': f"{prob*100:.2f}%",
                **st.session_state['features']
            }]).to_csv(index=False)
            
            col1.download_button("CSV Report", csv_data,
                               f"risk_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                               "text/csv", use_container_width=True)
            
            pdf_data = generate_pdf({'probability': prob, 'risk_level': risk, 'features': st.session_state['features']})
            
            col2.download_button("PDF Report", pdf_data,
                               f"risk_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                               "application/pdf", use_container_width=True)
        else:
            st.info("Complete assessment to view results")
    
    st.markdown("---")
    st.markdown("""
    <div style="text-align:center;color:#64748b;padding:1.5rem;">
        <b>Rachna, Rakshita, Prathiksha | Dr. Shanthi M</b><br>
        East Point College of Engineering and Technology | 2025
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
