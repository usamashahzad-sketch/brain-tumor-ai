from components.common import *

def render():
    st.title("Settings"); s = load_settings()
    s["store_img"] = st.toggle("Store uploaded images in the database (off by default)", s["store_img"])
    s["conf_high"] = st.slider("High-confidence threshold", .5, 1., float(s["conf_high"]))
    s["conf_med"] = st.slider("Moderate-confidence threshold", .3, s["conf_high"], min(float(s["conf_med"]), s["conf_high"]))
    if st.button("Save settings"): save_settings(s); st.success("Settings saved")
    st.caption("Kaggle credentials: ~/.kaggle/kaggle.json or KAGGLE_USERNAME / KAGGLE_KEY. Nothing is stored in code.")
