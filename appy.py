import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from datetime import datetime
from sklearn.ensemble import IsolationForest


# -----------------------------------
# 1. PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="UPI Fraud Detection AI",
    page_icon="🔐",
    layout="wide"
)


# -----------------------------------
# 2. PROFESSIONAL DESIGN
# -----------------------------------

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}
.stButton button {
    border-radius: 8px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# -----------------------------------
# 3. TRAIN MACHINE LEARNING MODEL
# -----------------------------------

@st.cache_resource
def train_model():

    rng = np.random.default_rng(42)

    n = 4000

    amounts = rng.lognormal(
        mean=5.3,
        sigma=0.9,
        size=n
    ).clip(10, 50000)

    hours = rng.integers(6, 23, n)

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


# -----------------------------------
# 4. SESSION HISTORY
# -----------------------------------

if "history" not in st.session_state:
    st.session_state.history = []


# -----------------------------------
# 5. HEADER
# -----------------------------------

st.title("🔐 AI-Powered UPI Fraud Detector")

st.subheader(
    "Smart Digital Payment Security & Risk Analysis System"
)

st.info(
    "Educational Machine Learning project "
    "| Uses synthetic transaction data "
    "| Not connected to real banks or UPI networks"
)


# -----------------------------------
# 6. SIDEBAR
# -----------------------------------

st.sidebar.title("⚙️ Control Panel")

st.sidebar.write(
    "Analyze transactions and monitor possible fraud."
)

st.sidebar.markdown("---")

st.sidebar.write("### Risk Level Guide")

st.sidebar.success("LOW: 0–29")

st.sidebar.warning("MEDIUM: 30–59")

st.sidebar.error("HIGH: 60–100")

st.sidebar.markdown("---")

st.sidebar.write(
    "Model: Isolation Forest"
)

st.sidebar.write(
    "Technology: Python + Streamlit + ML"
)


# -----------------------------------
# 7. DASHBOARD METRICS
# -----------------------------------

history = st.session_state.history

total = len(history)

normal = sum(
    x["Risk Level"] == "Low" for x in history
)

medium = sum(
    x["Risk Level"] == "Medium" for x in history
)

high = sum(
    x["Risk Level"] == "High" for x in history
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Transactions", total)

c2.metric("Low Risk", normal)

c3.metric("Medium Risk", medium)

c4.metric("High Risk", high)

st.divider()


# -----------------------------------
# 8. TRANSACTION INPUT FORM
# -----------------------------------

st.header("📋 Transaction Analysis")

with st.form("transaction_form"):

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
            min_value=0,
            max_value=23,
            value=14
        )

        beneficiary = st.selectbox(
            "Beneficiary Type",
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

    submitted = st.form_submit_button(
        "🔍 Analyze Transaction",
        use_container_width=True
    )


# -----------------------------------
# 9. FRAUD DETECTION ENGINE
# -----------------------------------

if submitted:

    new_beneficiary = (
        1 if beneficiary == "New" else 0
    )

    unusual_location = (
        1 if location == "Unusual" else 0
    )

    sample = pd.DataFrame([{
        "amount": np.log1p(amount),
        "hour": hour,
        "beneficiary": new_beneficiary,
        "frequency": frequency,
        "location": unusual_location
    }])

    # Machine Learning prediction

    prediction = model.predict(sample)[0]

    # Transparent risk scoring

    risk_score = 0

    signals = []

    if amount >= 20000:
        risk_score += 25
        signals.append("Very high transaction amount")

    elif amount >= 10000:
        risk_score += 15
        signals.append("High transaction amount")

    if hour <= 4 or hour >= 23:
        risk_score += 20
        signals.append("Unusual transaction timing")

    if new_beneficiary:
        risk_score += 15
        signals.append("New beneficiary detected")

    if frequency >= 6:
        risk_score += 20
        signals.append("Very high transaction frequency")

    elif frequency >= 4:
        risk_score += 10
        signals.append("Increased transaction frequency")

    if unusual_location:
        risk_score += 25
        signals.append("Unusual location detected")

    if prediction == -1:
        risk_score += 10
        signals.append("Machine learning anomaly detected")

    risk_score = min(risk_score, 100)

    # Risk classification

    if risk_score >= 60:
        risk_level = "High"

    elif risk_score >= 30:
        risk_level = "Medium"

    else:
        risk_level = "Low"

    if not signals:
        signals.append("No major risk indicators detected")

    # Save transaction

    record = {
        "Date": datetime.now().strftime(
            "%d-%m-%Y %H:%M:%S"
        ),
        "Amount": amount,
        "Time": f"{hour}:00",
        "Beneficiary": beneficiary,
        "Frequency": frequency,
        "Location": location,
        "Risk Score": risk_score,
        "Risk Level": risk_level,
        "Risk Indicators": ", ".join(signals)
    }

    st.session_state.history.insert(0, record)

    # Display result

    st.divider()

    st.header("📊 Analysis Result")

    r1, r2 = st.columns(2)

    r1.metric(
        "Risk Score",
        f"{risk_score}/100"
    )

    r2.metric(
        "Risk Classification",
        risk_level
    )

    st.progress(risk_score / 100)

    if risk_level == "High":

        st.error(
            "🚨 HIGH RISK: Additional verification recommended."
        )

    elif risk_level == "Medium":

        st.warning(
            "⚠️ MEDIUM RISK: Please verify this transaction."
        )

    else:

        st.success(
            "✅ LOW RISK: No major risk indicators detected."
        )

    st.subheader("Risk Indicators")

    for signal in signals:
        st.write("🔸", signal)

    st.caption(
        "This is an educational risk estimate, not proof of fraud."
    )


# -----------------------------------
# 10. ANALYTICS DASHBOARD
# -----------------------------------

st.divider()

st.header("📈 Transaction Analytics")

if st.session_state.history:

    df = pd.DataFrame(
        st.session_state.history
    )

    chart1, chart2 = st.columns(2)

    with chart1:

        st.subheader("Risk Distribution")

        risk_counts = (
            df["Risk Level"]
            .value_counts()
            .reindex(
                ["Low", "Medium", "High"],
                fill_value=0
            )
            .reset_index()
        )

        risk_counts.columns = [
            "Risk Level",
            "Transactions"
        ]

        fig1 = px.pie(
            risk_counts,
            names="Risk Level",
            values="Transactions",
            hole=0.45,
            title="Transaction Risk Overview"
        )

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

    with chart2:

        st.subheader("Transaction Amounts")

        fig2 = px.bar(
            df.head(15),
            x="Date",
            y="Amount",
            color="Risk Level",
            title="Recent Transaction Amounts"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    # Transaction table

    st.subheader("Transaction History")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    # Download report

    csv = df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "📥 Download Transaction Report",
        data=csv,
        file_name="UPI_Fraud_Report.csv",
        mime="text/csv",
        use_container_width=True
    )

    if st.button("🗑️ Clear Transaction History"):

        st.session_state.history = []

        st.rerun()

else:

    st.info(
        "No transactions available. "
        "Analyze your first transaction to view analytics."
    )


# -----------------------------------
# 11. HOW THE SYSTEM WORKS
# -----------------------------------

st.divider()

st.header("🧠 How This AI System Works")

st.markdown("""
1. **Input:** User enters transaction details.

2. **Data Processing:** Python processes the transaction information.

3. **Machine Learning:** Isolation Forest checks for unusual patterns.

4. **Risk Scoring:** The system calculates a risk score using selected indicators.

5. **Classification:** Transaction is classified as Low, Medium or High Risk.

6. **Reporting:** Results are displayed on the dashboard and can be downloaded.
""")


# -----------------------------------
# 12. SECURITY NOTICE
# -----------------------------------

st.warning("""
Educational Prototype Only

This application uses synthetic training data and
demonstration risk rules. It is not connected to
any real bank, Google Pay, PhonePe or UPI network.

It is not a production fraud detection system.
Never enter real UPI PINs, OTPs or banking credentials.
""")