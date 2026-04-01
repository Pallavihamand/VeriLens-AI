import requests
import streamlit as st
from config import BASE_URL


# ---------------- REGISTER ----------------
def register_user(name, email, password):
    return requests.post(
        f"{BASE_URL}/register",
        params={
            "name": name,
            "email": email,
            "password": password
        }
    )


# ---------------- LOGIN ----------------
def login_user(email, password):
    return requests.post(
        f"{BASE_URL}/login",
        params={
            "email": email,
            "password": password
        }
    )


# ---------------- PREDICT (SECURED) ----------------
def predict_image(uploaded_file):

    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type
        )
    }

    headers = {
        "Authorization": f"Bearer {st.session_state.token}"
    }

    return requests.post(
        f"{BASE_URL}/predict/",
        files=files,
        headers=headers
    )


# ---------------- HISTORY (SECURED) ----------------
def get_history():

    headers = {
        "Authorization": f"Bearer {st.session_state.token}"
    }

    return requests.get(
        f"{BASE_URL}/history",
        headers=headers
    )