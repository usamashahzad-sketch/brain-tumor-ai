import importlib, streamlit as st
st.set_page_config("Brain Tumor AI", "🧠", layout="wide")
import config as C
from components.styling import CSS
from components.sidebar import render_sidebar
from components.common import load_settings, split_df, models_list
PAGES = {"Overview": "overview", "Dataset Explorer": "dataset_explorer", "Model Training": "training", "Hyperparameter Optimization": "hyperparameter_optimization", "MRI Prediction": "prediction",
         "Model Evaluation": "evaluation", "Explainable AI": "explainable_ai", "Model Management": "model_management", "Checkpoints": "checkpoints", "Prediction History": "prediction_history", "Settings": "settings"}
st.markdown(CSS, unsafe_allow_html=True)
s = load_settings(); C.CONF_HIGH, C.CONF_MED = s["conf_high"], s["conf_med"]
page = render_sidebar(list(PAGES)); idx = list(PAGES).index(page)
# changing the animation name per page restarts it on the persistent container => fade/slide transition on every navigation
st.markdown(f"<style>@keyframes pg{idx}{{from{{opacity:0;transform:translateY(14px)}}to{{opacity:1;transform:none}}}}[data-testid=stMainBlockContainer],.block-container{{animation:pg{idx} .45s cubic-bezier(.2,.7,.2,1)}}</style>", unsafe_allow_html=True)
n = len(models_list()); ds = "dataset ready" if split_df() is not None else "no dataset"
st.markdown(f'<div class="glass topbar"><span class="k">Brain Tumor AI · Medical Intelligence</span><span><span class="mint">●</span> <span class="k">{ds} · {n} model(s) · research use only</span></span></div>', unsafe_allow_html=True)
try: importlib.import_module(f"pages.{PAGES[page]}").render()
except Exception as e: st.error(f"This page failed: {e}"); st.exception(e)
