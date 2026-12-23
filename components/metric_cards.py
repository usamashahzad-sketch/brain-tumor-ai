import streamlit as st
def card(k, v):
    val = f'<span class="cnt" style="--n:{v}"></span>' if isinstance(v, int) and not isinstance(v, bool) else v
    st.markdown(f'<div class="glass"><div class="k">{k}</div><div class="v">{val}</div></div>', unsafe_allow_html=True)
