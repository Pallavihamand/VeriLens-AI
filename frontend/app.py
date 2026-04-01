import streamlit as st
import pandas as pd
from utils import register_user, login_user, predict_image, get_history

# ================= SESSION INIT =================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "email" not in st.session_state:
    st.session_state.email = ""
if "token" not in st.session_state:
    st.session_state.token = None
if "page" not in st.session_state:
    st.session_state.page = "landing"

# ================= PAGE CONFIG =================
st.set_page_config(page_title="VeriLens AI", page_icon="🧠", layout="wide")

# ================= CSS =================
st.markdown("""
<style>

header, #MainMenu, footer {visibility: hidden;}

/* REMOVE WHITE TOP BOX */
div[data-testid="stVerticalBlock"] > div:empty {
    display: none !important;
}

section.main > div:first-child {
    padding-top: 0px !important;
    margin-top: 0px !important;
}

.block-container {
    padding-top: 0rem !important;
}

/* BACKGROUND */
.stApp {
    background: linear-gradient(135deg,#FFF7ED,#FFFDF7,#F8FAFC);
    font-family: Arial;
}

/* TITLE */
.center-title {
    text-align: center;
    font-size: 40px;
    font-weight: 800;
    margin-top: 10px;
    margin-bottom: 10px;
    color: #2563EB;
}

/* NAVBAR STYLE */
.navbar-container {
    background: rgba(255,255,255,0.7);
    backdrop-filter: blur(10px);
    padding: 10px;
    border-radius: 15px;
    width: fit-content;
    margin: auto;
    box-shadow: 0 8px 25px rgba(0,0,0,0.05);
}

/* BUTTON */
.stButton>button {
    background: linear-gradient(135deg,#6366F1,#2563EB);
    color: white;
    border-radius: 10px;
    height: 45px;
    font-weight: 600;
}

/* HERO */
.hero-title {
    text-align: center;
    font-size: 60px;
    margin-top: 40px;
}

.hero-subtitle {
    text-align: center;
    color: gray;
    margin-bottom: 40px;
}

</style>
""", unsafe_allow_html=True)

# ================= TITLE =================
st.markdown('<div class="center-title">🧠 VeriLens AI</div>', unsafe_allow_html=True)

# ================= NAVBAR =================
def navbar():
    st.markdown('<div class="navbar-container">', unsafe_allow_html=True)

    cols = st.columns(4)

    with cols[0]:
        if st.button("⬅ Back"):
            if st.session_state.page in ["login", "register"]:
                st.session_state.page = "landing"
            elif st.session_state.page == "analytics":
                st.session_state.page = "analyze"
            elif st.session_state.page == "analyze":
                st.session_state.page = "landing"
            st.rerun()

    if st.session_state.logged_in:
        with cols[1]:
            if st.button("🔍 Analyze"):
                st.session_state.page = "analyze"
                st.rerun()

        with cols[2]:
            if st.button("📊 Analytics"):
                st.session_state.page = "analytics"
                st.rerun()

        with cols[3]:
            if st.button("🚪 Logout"):
                st.session_state.logged_in = False
                st.session_state.page = "landing"
                st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)

# ================= LANDING =================
def landing_page():
    st.markdown('<div class="hero-title">AI Deepfake Detection</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-subtitle">Detect Fake Images Using AI</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        if st.button("🔐 Login", use_container_width=True):
            st.session_state.page = "login"
            st.rerun()

    with col2:
        if st.button("🚀 Register", use_container_width=True):
            st.session_state.page = "register"
            st.rerun()

# ================= LOGIN =================
def login_page():
    st.subheader("Login")

    email = st.text_input("Email")
    password = st.text_input("Password", type="password")

    if st.button("Login", use_container_width=True):
        res = login_user(email, password)

        if res.status_code == 200:
            data = res.json()
            st.session_state.logged_in = True
            st.session_state.email = email
            st.session_state.token = data.get("access_token")
            st.session_state.page = "analyze"
            st.rerun()
        else:
            st.error("Invalid credentials")

# ================= REGISTER =================
def register_page():
    st.subheader("Create Account")

    name = st.text_input("Name")
    email = st.text_input("Email")
    password = st.text_input("Password", type="password")

    if st.button("Register", use_container_width=True):
        res = register_user(name, email, password)

        if res.status_code == 200:
            st.success("Account created!")
        else:
            st.error("Registration failed")

# ================= ANALYZE =================
def analyze_page():
    st.header("🔍 Image Analysis")

    file = st.file_uploader("Upload Image", type=["jpg","png","jpeg"])

    if file:
        col1, col2 = st.columns(2)

        with col1:
            st.image(file)

        with col2:
            if st.button("Analyze"):
                res = predict_image(file)

                if res.status_code == 200:
                    data = res.json()
                    pred = data["result"]
                    conf = float(data["confidence"]) * 100

                    st.metric("Prediction", pred)
                    st.metric("Confidence", f"{conf:.2f}%")

                    if pred.lower() == "real":
                        st.success("Real Image")
                    else:
                        st.error("Fake Image")

# ================= ANALYTICS =================
def analytics_page():
    st.header("📊 Analytics")

    res = get_history()

    if res.status_code != 200:
        st.error("Error fetching data")
        return

    df = pd.DataFrame(res.json())

    if df.empty:
        st.info("No data")
        return

    df["confidence"] *= 100

    st.bar_chart(df["result"].value_counts())
    st.line_chart(df["confidence"])
    st.dataframe(df)

# ================= MAIN =================
navbar()

if not st.session_state.logged_in:
    if st.session_state.page == "landing":
        landing_page()
    elif st.session_state.page == "login":
        login_page()
    elif st.session_state.page == "register":
        register_page()
else:
    if st.session_state.page == "analyze":
        analyze_page()
    elif st.session_state.page == "analytics":
        analytics_page()