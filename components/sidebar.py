import streamlit as st
from components.icons import nav_css
ICON = '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#9B8CFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-2.48a2 2 0 0 0-1.93 1.46l-2.35 8.36a.25.25 0 0 1-.48 0L9.24 2.18a.25.25 0 0 0-.48 0l-2.35 8.36A2 2 0 0 1 4.49 12H2"/></svg>'
def render_sidebar(pages):
    with st.sidebar:
        st.markdown(f"{ICON} **Brain Tumor AI**<br><span class='k'>Obsidian Glass · Medical Intelligence</span>", unsafe_allow_html=True)
        st.markdown(nav_css(pages), unsafe_allow_html=True)
        page = st.radio("Navigate", pages, label_visibility="collapsed")
        st.caption("Academic research tool — not a diagnostic device.")
    return page
