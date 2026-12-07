
import streamlit as st
import requests

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="FinResolve AI",
    page_icon="🏦",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #f4f7fb;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #142b4a;
}

.subtitle {
    font-size: 16px;
    color: #64748b;
}

.result-card {
    background-color: white;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #dce4ef;
    margin-top: 10px;
    min-height: 120px;
}

.result-heading {
    color: #142b4a;
    font-size: 17px;
    font-weight: bold;
}

.result-value {
    color: #2563eb;
    font-size: 23px;
    font-weight: bold;
    margin-top: 12px;
}

.stButton>button {
    width: 100%;
    border-radius: 8px;
    height: 45px;
    font-weight: bold;
}

.footer {
    text-align: center;
    color: #64748b;
    padding: 25px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# SESSION STATE
# ==========================================

if "result" not in st.session_state:
    st.session_state.result = None

# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🏦 FinResolve AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Intelligent Banking Complaint Classification & Prioritization System</div>',
    unsafe_allow_html=True
)

st.markdown("---")

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🏦 FinResolve AI")

    st.write("AI-powered banking complaint management.")

    st.markdown("---")

    st.subheader("How it works")

    st.write("1. Submit your complaint")
    st.write("2. NLP preprocessing")
    st.write("3. ML classification")
    st.write("4. Priority identification")
    st.write("5. Recommended action")

    st.markdown("---")

    st.subheader("Priority Levels")

    st.error("🔴 Critical")
    st.warning("🟡 High")
    st.success("🟢 Medium")
    st.info("🔵 Low")

    st.markdown("---")

    st.caption(
        "Powered by Python, NLTK, Scikit-learn, FastAPI and Streamlit"
    )

# ==========================================
# USER INPUT
# ==========================================

st.subheader("📝 Submit Your Banking Complaint")

complaint_text = st.text_area(
    "Describe your banking issue",
    placeholder="Example: Someone used my bank account without my permission and transferred my money...",
    height=150,
    key="complaint_input"
)

# ==========================================
# BUTTONS
# ==========================================

col1, col2 = st.columns(2)

with col1:
    analyze = st.button("🔍 Analyze Complaint")

with col2:
    reset = st.button("🔄 Reset")

if reset:

    st.session_state.result = None
    st.session_state.complaint_input = ""

    st.rerun() if hasattr(st, "rerun") else st.experimental_rerun()

# ==========================================
# FASTAPI CONNECTION
# ==========================================

API_URL = "https://finresolve-ai-intelligent-banking.onrender.com/docs#/default/predict_predict_post"

if analyze:

    if not complaint_text.strip():

        st.warning("⚠️ Please enter your complaint first.")

    else:

        try:

            with st.spinner("🤖 AI is analyzing your complaint..."):

                response = requests.post(
                    API_URL,
                    json={
                        "complaint_text": complaint_text
                    },
                    timeout=60
                )

            if response.status_code == 200:

                st.session_state.result = response.json()

            else:

                st.error(
                    "API Error: {} - {}".format(
                        response.status_code,
                        response.text
                    )
                )

        except requests.exceptions.ConnectionError:

            st.error(
                "Unable to connect to FastAPI. Start your backend first."
            )

        except requests.exceptions.RequestException as e:

            st.error("Request failed: {}".format(e))

# ==========================================
# DISPLAY RESULTS
# ==========================================

if st.session_state.result is not None:

    result = st.session_state.result

    output_label = result.get("output_label", "Unknown")
    priority_level = result.get("priority_level", "Unknown")

    st.markdown("---")

    st.success("✅ Complaint analyzed successfully!")

    st.subheader("📊 Complaint Analysis Results")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            <div class="result-card">
                <div class="result-heading">
                    Predicted Complaint Category
                </div>
                <div class="result-value">
                    {}
                </div>
            </div>
            """.format(output_label),
            unsafe_allow_html=True
        )

    with col2:

        priority_colors = {
            "Critical": "#dc2626",
            "High": "#d97706",
            "Medium": "#16a34a",
            "Low": "#2563eb"
        }

        priority_color = priority_colors.get(
            priority_level,
            "#2563eb"
        )

        st.markdown(
            """
            <div class="result-card">
                <div class="result-heading">
                    Priority Level
                </div>
                <div style="
                    color:{};
                    font-size:26px;
                    font-weight:bold;
                    margin-top:12px;">
                    {}
                </div>
            </div>
            """.format(priority_color, priority_level),
            unsafe_allow_html=True
        )

    # ======================================
    # SUBMITTED COMPLAINT
    # ======================================

    st.markdown("---")

    st.subheader("📄 Submitted Complaint")

    st.info(result.get("complaint_text", complaint_text))

    # ======================================
    # PRIORITY ALERT
    # ======================================

    st.markdown("---")

    st.subheader("🚨 Priority Alert")

    if priority_level == "Critical":

        st.error(
            "🚨 CRITICAL ALERT: Immediate attention required! "
            "Escalate this complaint to the fraud/security team immediately."
        )

    elif priority_level == "High":

        st.warning(
            "⚠️ HIGH PRIORITY: Urgent attention required! "
            "Forward this complaint to the concerned banking team."
        )

    elif priority_level == "Medium":

        st.success(
            "🟢 MEDIUM PRIORITY: Complaint received successfully. "
            "Process it through the regular support workflow."
        )

    elif priority_level == "Low":

        st.info(
            "🔵 LOW PRIORITY: Complaint received. "
            "Handle it through routine customer support."
        )

    else:

        st.info("Priority level could not be identified.")

    # ======================================
    # RECOMMENDED NEXT ACTION
    # ======================================

    actions = {
        "Critical": (
            "Immediately escalate to the fraud/security team. "
            "Secure the account and investigate unauthorized transactions."
        ),

        "High": (
            "Escalate to the concerned banking team for urgent investigation."
        ),

        "Medium": (
            "Assign to the relevant support team for investigation and resolution."
        ),

        "Low": (
            "Route to general customer support for normal processing."
        )
    }

    st.markdown("---")

    st.subheader("💡 Recommended Next Action")

    st.write(
        actions.get(
            priority_level,
            "Forward the complaint to the appropriate banking support team."
        )
    )

    st.caption(
        "AI-generated classification and priority are recommendations. "
        "A banking professional should review critical cases."
    )

# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    '<div class="footer">FinResolve AI | Intelligent Banking Complaint Management</div>',
    unsafe_allow_html=True
)
