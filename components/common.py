import json, time, threading
import numpy as np, pandas as pd, streamlit as st, plotly.express as px, plotly.graph_objects as go
import config as C
from core import data, reports
from database import db
from components.styling import CSS, style
from components.metric_cards import card
from components.animations import scan_html, skeleton
from streamlit.delta_generator import DeltaGenerator
def _compat(fn):
    """Newer Streamlit versions replaced use_container_width=True with width='stretch'; accept both."""
    def w(*a, **k):
        try: return fn(*a, **k)
        except TypeError:
            if k.pop("use_container_width", None): k["width"] = "stretch"
            return fn(*a, **k)
    return w
if not getattr(st, "_compat_done", False):
    for _n in ("plotly_chart", "dataframe", "image"):
        setattr(DeltaGenerator, _n, _compat(getattr(DeltaGenerator, _n))); setattr(st, _n, _compat(getattr(st, _n)))
    st._compat_done = True
@st.cache_data
def split_df(): f = C.DATA/"split.csv"; return pd.read_csv(f) if f.exists() else None
def models_list():
    try: from core import predictor; return predictor.list_models()
    except ImportError: return []
def metrics(v): f = C.MODELS/v/"metrics.json"; return json.loads(f.read_text()) if f.exists() else None
SETTINGS = C.DATA / "settings.json"
DEFAULTS = {"store_img": False, "conf_high": C.CONF_HIGH, "conf_med": C.CONF_MED}
def load_settings():
    try: return {**DEFAULTS, **json.loads(SETTINGS.read_text())}
    except (OSError, ValueError): return dict(DEFAULTS)
def save_settings(s): SETTINGS.write_text(json.dumps(s, indent=2))
