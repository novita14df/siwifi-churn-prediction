import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="SIWIFI - Prediksi Customer Churn",
    page_icon="📶",
    layout="wide"
)

st.markdown("""
    <style>
    .main { background-color: #FFFFFF; }
    .stButton>button {
        background-color: #1D4ED8;
        color: white;
        border-radius: 8px;
        font-weight: bold;
        width: 100%;
        padding: 0.6rem;
    }
    .stButton>button:hover {
        background-color: #1E40AF;
        color: white;
    }
    .header-box {
        background-color: #EFF6FF;
        padding: 20px;
        border-radius: 10px;
        border-left: 6px solid #1D4ED8;
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifact():
    return joblib.load("model_churn_siwifi.pth")

artifact = load_artifact()
model = artifact["model"]
scaler = artifact["scaler"]
feature_columns = artifact["feature_columns"]

st.markdown("""
    <div class="header-box">
        <h2 style="color:#1E3A8A; margin:0;">📶 SIWIFI Analytics — Prediksi Risiko Customer Churn</h2>
        <p style="color:#3B82F6; margin:5px 0 0 0;">Sistem Pendukung Keputusan Retensi Pelanggan Layanan Internet Wi-Fi</p>
    </div>
""", unsafe_allow_html=True)

st.write("Masukkan profil langganan dan riwayat tagihan pelanggan di bawah ini untuk memprediksi risiko berhenti berlangganan (*churn*) pada bulan berikutnya.")

with st.form("form_prediksi_churn"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("📋 Profil Pelanggan")
        gender = st.selectbox("Jenis Kelamin", ["Male", "Female"])
        senior_citizen = st.selectbox("Pelanggan Lansia (Senior Citizen)", ["Tidak", "Ya"])
        partner = st.selectbox("Memiliki Pasangan / Keluarga", ["Yes", "No"])
        dependents = st.selectbox("Memiliki Tanggungan", ["Yes", "No"])
        tenure = st.number_input("Lama Berlangganan (Bulan / Tenure)", min_value=0, max_value=100, value=12)

    with col2:
        st.subheader("🌐 Paket & Layanan Wi-Fi")
        internet_service = st.selectbox("Jenis Layanan Internet", ["Fiber optic", "DSL", "No"])
        online_security = st.selectbox("Layanan Keamanan Jaringan", ["Yes", "No", "No internet service"])
        online_backup = st.selectbox("Layanan Cloud Backup", ["Yes", "No", "No internet service"])
        device_protection = st.selectbox("Proteksi Perangkat / Router", ["Yes", "No", "No internet service"])
        tech_support = st.selectbox("Layanan Dukungan Teknis (Tech Support)", ["Yes", "No", "No internet service"])

    with col3:
        st.subheader("💳 Kontrak & Tagihan")
        contract = st.selectbox("Jenis Kontrak Langganan", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Tagihan Digital (Paperless)", ["Yes", "No"])
        payment_method = st.selectbox(
            "Metode Pembayaran",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
        )
        monthly_charges = st.number_input("Tagihan Bulanan (Monthly Charges)", min_value=0.0, max_value=500.0, value=70.0)
        total_charges = st.number_input("Total Tagihan Keseluruhan (Total Charges)", min_value=0.0, max_value=20000.0, value=float(tenure * monthly_charges))

    submit_btn = st.form_submit_button("🔍 Prediksi Risiko Churn Pelanggan")

if submit_btn:
    raw_input = {
        "gender": gender,
        "SeniorCitizen": 1 if senior_citizen == "Ya" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    input_df = pd.DataFrame([raw_input])
    input_encoded = pd.get_dummies(input_df)

    input_aligned = input_encoded.reindex(columns=feature_columns, fill_value=0)
    input_scaled = scaler.transform(input_aligned)

    prediction = model.predict(input_scaled)[0]
    proba_churn = model.predict_proba(input_scaled)[0][1] * 100

    st.divider()
    st.subheader("📊 Hasil Analisis Prediksi")

    res_col1, res_col2 = st.columns([1, 2])
    with res_col1:
        st.metric(label="Probabilitas Risiko Churn", value=f"{proba_churn:.2f}%")

    with res_col2:
        if prediction == 1:
            st.error("⚠️ **STATUS: RISIKO TINGGI CHURN** — Pelanggan berpotensi besar berhenti berlangganan bulan depan.")
            st.info("💡 **Rekomendasi Tindakan Admin SIWIFI:** Segera hubungi pelanggan untuk pengecekan kualitas jaringan atau tawarkan promo diskon perpanjangan kontrak.")
        else:
            st.success("✅ **STATUS: AMAN (BERTAHAN)** — Pelanggan diprediksi tetap melanjutkan langganan Wi-Fi.")
            st.info("💡 **Rekomendasi Tindakan Admin SIWIFI:** Pertahankan kualitas layanan dan kirimkan informasi program loyalitas secara berkala.")