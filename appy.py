
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from datetime import datetime
from sklearn.ensemble import IsolationForest


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="SecurePay AI | UPI Protection",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0B1220;
    color: #F1F5F9;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #101B2D;
    border-right: 1px solid #24334A;
}

[data-testid="stMetric"] {
    background: #142238;
    padding: 20px;
    border: 1px solid #263B58;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #9EB1CB !important;
}

[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
}

[data-testid="stMetricDelta"] {
    color: #55D6A4 !important;
}

div.stButton > button {
    background: linear-gradient(90deg, #2563EB, #06B6D4);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 11px;
    font-weight: 700;
    width: 100%;
}

div.stButton > button:hover {
    background: #1D4ED8;
    color: white;
    border: none;
}

div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(90deg, #2563EB, #06B6D4);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
}

h1 {
    color: #FFFFFF !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #E2E8F0 !important;
}

p {
    color: #B8C7DB;
}

[data-testid="stTabs"] button {
    color: #A9BAD1;
}

[data-testid="stTabs"] button[aria-selected="true"] {
    color: #38BDF8;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #263B58;
    border-radius: 12px;
}

hr {
    border-color: #263B58;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# MACHINE LEARNING MODEL
# ==========================================

@st.cache_resource
def train_model():

    rng = np.random.default_rng(42)

    n = 4000

    amounts = rng.lognormal(
        5.2, 0.9, n
    ).clip(10, 50000)

    hours = rng.integers(0, 24, n)

    beneficiaries = rng.binomial(
        1, 0.12, n
    )

    frequency = rng.poisson(
        1.5, n
    ) + 1

    locations = rng.binomial(
        1, 0.04, n
    )

    data = pd.DataFrame({
        "amount": np.log1p(amounts),
        "hour": hours,
        "beneficiary": beneficiaries,
        "frequency": frequency,
        "location": locations
    })

    model = IsolationForest(
        n_estimators=200,
        contamination=0.04,
        random_state=42
    )

    model.fit(data)

    return model


model = train_model()


# ==========================================
# SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 🔐 SecurePay AI")

    st.caption("INTELLIGENT PAYMENT SECURITY")

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Dashboard",
            "🔍 Transaction Analysis",
            "📊 Analytics",
            "📁 Transaction History",
            "ℹ️ About Project"
        ]
    )

    st.markdown("---")

    st.markdown("### 🛡️ System Status")

    st.success("ML Model Loaded")

    st.caption("Algorithm: Isolation Forest")

    st.caption("Version: 2.0")

    st.markdown("---")

    st.caption("Educational prototype | 2026")


# ==========================================
# COMMON DATA
# ==========================================

df = pd.DataFrame(st.session_state.history)

total = len(df)

low = (
    int((df["Risk Level"] == "Low").sum())
    if total else 0
)

medium = (
    int((df["Risk Level"] == "Medium").sum())
    if total else 0
)

high = (
    int((df["Risk Level"] == "High").sum())
    if total else 0
)

fraud_rate = (
    (high / total) * 100
    if total else 0
)


# ==========================================
# HEADER
# ==========================================

st.markdown(
    "<h1>🔐 SecurePay AI</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "### Intelligent UPI Fraud Detection & Monitoring System"
)

st.caption(
    "AI-powered transaction monitoring | Machine Learning | Risk Analytics"
)

st.markdown("---")


# ==========================================
# TRANSACTION ANALYSIS FUNCTION
# ==========================================

def analyze_transaction(
    amount, hour, beneficiary,
    frequency, location
):

    new_beneficiary = int(
        beneficiary == "New"
    )

    unusual_location = int(
        location == "Unusual"
    )

    sample = pd.DataFrame([{
        "amount": np.log1p(amount),
        "hour": hour,
        "beneficiary": new_beneficiary,
        "frequency": frequency,
        "location": unusual_location
    }])

    prediction = model.predict(sample)[0]

    risk = 0
    signals = []

    if amount >= 20000:
        risk += 25
        signals.append("Very high transaction amount")

    elif amount >= 10000:
        risk += 15
        signals.append("High transaction amount")

    if hour <= 4 or hour >= 23:
        risk += 20
        signals.append("Unusual transaction timing")

    if new_beneficiary:
        risk += 15
        signals.append("New beneficiary")

    if frequency >= 6:
        risk += 20
        signals.append("High transaction frequency")

    elif frequency >= 4:
        risk += 10
        signals.append("Increased transaction frequency")

    if unusual_location:
        risk += 25
        signals.append("Unusual location pattern")

    if prediction == -1:
        risk += 10
        signals.append("ML anomaly detected")

    risk = min(risk, 100)

    if risk >= 60:
        level = "High"

    elif risk >= 30:
        level = "Medium"

    else:
        level = "Low"

    if not signals:
        signals.append("No major risk indicators detected")

    return risk, level, signals, prediction


# ==========================================
# DASHBOARD PAGE
# ==========================================

if page == "🏠 Dashboard":

    st.subheader("📊 Overview Dashboard")

    st.write(
        "Monitor transaction activity and suspicious payment patterns."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Transactions",
        total
    )

    c2.metric(
        "Low Risk",
        low
    )

    c3.metric(
        "Medium Risk",
        medium
    )

    c4.metric(
        "High Risk",
        high
    )

    st.markdown("---")

    left, right = st.columns(2)

    with left:

        st.subheader("Risk Distribution")

        if total:

            counts = pd.DataFrame({
                "Risk Level": [
                    "Low", "Medium", "High"
                ],
                "Transactions": [
                    low, medium, high
                ]
            })

            fig = px.pie(
                counts,
                names="Risk Level",
                values="Transactions",
                hole=0.65,
                color="Risk Level",
                color_discrete_map={
                    "Low": "#22C55E",
                    "Medium": "#F59E0B",
                    "High": "#EF4444"
                }
            )

            fig.update_layout(
                paper_bgcolor="#0B1220",
                plot_bgcolor="#0B1220",
                font_color="white",
                legend_title_text=""
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info(
                "Analyze transactions to generate the chart."
            )

    with right:

        st.subheader("Risk Overview")

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=fraud_rate,
                number={
                    "suffix": "%",
                    "font": {"color": "white"}
                },
                title={
                    "text": "High-Risk Share",
                    "font": {"color": "#CBD5E1"}
                },
                gauge={
                    "axis": {
                        "range": [0, 100],
                        "tickcolor": "white"
                    },
                    "bar": {"color": "#38BDF8"},
                    "bgcolor": "#142238",
                    "bordercolor": "#263B58",
                    "steps": [
                        {
                            "range": [0, 30],
                            "color": "#164E3A"
                        },
                        {
                            "range": [30, 70],
                            "color": "#684A17"
                        },
                        {
                            "range": [70, 100],
                            "color": "#702D3C"
                        }
                    ]
                }
            )
        )

        fig.update_layout(
            paper_bgcolor="#0B1220",
            font_color="white",
            height=300
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.markdown("---")

    st.subheader("🕒 Recent Transactions")

    if total:

        st.dataframe(
            df.head(5),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No transaction records yet. Visit Transaction Analysis to begin."
        )


# ==========================================
# TRANSACTION ANALYSIS PAGE
# ==========================================

elif page == "🔍 Transaction Analysis":

    st.subheader("🔍 Analyze New Transaction")

    st.write(
        "Enter transaction details to evaluate possible risk."
    )

    with st.form("analysis_form"):

        col1, col2 = st.columns(2)

        with col1:

            amount = st.number_input(
                "Transaction Amount (₹)",
                min_value=1,
                max_value=1000000,
                value=500,
                step=100
            )

            hour = st.slider(
                "Transaction Hour",
                0, 23, 14
            )

            beneficiary = st.selectbox(
                "Beneficiary",
                ["Existing", "New"]
            )

        with col2:

            frequency = st.number_input(
                "Transactions in Last Hour",
                min_value=1,
                max_value=100,
                value=1
            )

            location = st.selectbox(
                "Location Pattern",
                ["Usual", "Unusual"]
            )

        submit = st.form_submit_button(
            "🚀 ANALYZE TRANSACTION",
            use_container_width=True
        )

    if submit:

        risk, level, signals, prediction = analyze_transaction(
            amount,
            hour,
            beneficiary,
            frequency,
            location
        )

        record = {
            "Date": datetime.now().strftime(
                "%d-%m-%Y %H:%M:%S"
            ),
            "Amount": amount,
            "Time": f"{hour}:00",
            "Beneficiary": beneficiary,
            "Frequency": frequency,
            "Location": location,
            "Risk Score": risk,
            "Risk Level": level,
            "Risk Indicators": ", ".join(signals)
        }

        st.session_state.history.insert(0, record)

        st.markdown("---")

        st.subheader("📋 Analysis Report")

        a, b = st.columns(2)

        a.metric(
            "Risk Score",
            f"{risk}/100"
        )

        b.metric(
            "Risk Classification",
            level
        )

        st.progress(risk / 100)

        if level == "High":

            st.error(
                "🚨 HIGH RISK - Additional verification recommended."
            )

        elif level == "Medium":

            st.warning(
                "⚠️ MEDIUM RISK - Please verify this transaction."
            )

        else:

            st.success(
                "✅ LOW RISK - No major risk indicators detected."
            )

        st.markdown("### Risk Indicators")

        for signal in signals:

            st.write("🔹", signal)

        st.caption(
            "A suspicious result is not proof of fraud. "
            "A low-risk result does not guarantee safety."
        )


# ==========================================
# ANALYTICS PAGE
# ==========================================

elif page == "📊 Analytics":

    st.subheader("📈 Advanced Transaction Analytics")

    if total:

        chart1, chart2 = st.columns(2)

        with chart1:

            st.markdown("#### Transaction Amounts")

            fig = px.bar(
                df.head(20).iloc[::-1],
                x="Date",
                y="Amount",
                color="Risk Level",
                color_discrete_map={
                    "Low": "#22C55E",
                    "Medium": "#F59E0B",
                    "High": "#EF4444"
                }
            )

            fig.update_layout(
                paper_bgcolor="#0B1220",
                plot_bgcolor="#142238",
                font_color="white",
                xaxis_title="Date",
                yaxis_title="Amount (₹)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with chart2:

            st.markdown("#### Risk Score Distribution")

            fig = px.histogram(
                df,
                x="Risk Score",
                nbins=10,
                color_discrete_sequence=["#38BDF8"]
            )

            fig.update_layout(
                paper_bgcolor="#0B1220",
                plot_bgcolor="#142238",
                font_color="white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.markdown("#### Key Statistics")

        x, y, z = st.columns(3)

        x.metric(
            "Average Amount",
            f"₹{df['Amount'].mean():,.0f}"
        )

        y.metric(
            "Average Risk Score",
            f"{df['Risk Score'].mean():.1f}/100"
        )

        z.metric(
            "High Risk Share",
            f"{fraud_rate:.1f}%"
        )

    else:

        st.info(
            "No data available. Analyze transactions first."
        )


# ==========================================
# HISTORY PAGE
# ==========================================

elif page == "📁 Transaction History":

    st.subheader("📁 Transaction Records")

    if total:

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        csv = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "📥 Download CSV Report",
            csv,
            "UPI_Fraud_Report.csv",
            "text/csv",
            use_container_width=True
        )

        if st.button("🗑️ Clear All History"):

            st.session_state.history = []

            st.rerun()

    else:

        st.info(
            "No transactions have been recorded."
        )


# ==========================================
# ABOUT PAGE
# ==========================================

elif page == "ℹ️ About Project":

    st.subheader("About SecurePay AI")

    st.markdown("""
    ### 🔐 Project Overview

    SecurePay AI is an educational UPI fraud anomaly
    detection prototype developed using Python and
    Machine Learning.

    ### Technologies Used

    - Python
    - Streamlit
    - Pandas
    - NumPy
    - Scikit-learn
    - Plotly

    ### Machine Learning Algorithm

    Isolation Forest is used to identify unusual
    transaction patterns in the demonstration dataset.

    ### How It Works

    1. Transaction data is entered.
    2. The model checks for unusual patterns.
    3. Additional rules calculate a risk score.
    4. The system displays a risk classification.
    5. Transaction information is stored in session history.

    ### Risk Categories

    - Low: 0–29
    - Medium: 30–59
    - High: 60–100
    """)

    st.warning("""
    IMPORTANT: This is an educational prototype
    trained on synthetic data. It is not connected
    to real banks or UPI networks. Risk scores are
    demonstration estimates, not validated fraud
    probabilities. Never enter real UPI PINs or OTPs.
    """)


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    "<center style='color:#8295AE;'>"
    "🔐 SecurePay AI | UPI Fraud Detection System"
    "<br>Built with Python, Streamlit & Machine Learning"
    "</center>",
    unsafe_allow_html=True
)
