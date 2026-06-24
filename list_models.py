import os

import google.generativeai as genai
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    try:
        api_key = st.secrets["GOOGLE_API_KEY"]
    except (KeyError, FileNotFoundError):
        api_key = None
    except Exception:
        api_key = None

if not api_key:
    raise SystemExit(
        "Google Gemini API key is missing. Configure GOOGLE_API_KEY first."
    )

genai.configure(api_key=api_key)

for model in genai.list_models():
    print(model.name)
