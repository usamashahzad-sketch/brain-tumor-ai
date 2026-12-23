from components.common import *

def render():
    st.title("Dataset Explorer")
    if st.button("Download via KaggleHub"):
        with st.spinner("Downloading…"):
            try: root = data.download(); sp_, rep = data.build_and_save(root); st.cache_data.clear(); st.success("Dataset ready")
            except Exception as e: st.error(f"Download failed ({e}). Configure Kaggle credentials or import manually.")
    p = st.text_input("…or local dataset folder", str(C.RAW))
    if st.button("Scan, validate & split"):
        with st.spinner("Hashing images…"):
            try: data.build_and_save(p); st.cache_data.clear(); st.rerun()
            except Exception as e: st.error(str(e))
    f = C.DATA/"quality_report.json"
    if f.exists():
        r = json.loads(f.read_text()); c = st.columns(4)
        for col, (k, v) in zip(c, [("Total", r["total"]), ("Corrupted", r["corrupted"]), ("Exact dups", r["exact_duplicates"]), ("Near dups", r["near_duplicates"])]):
            with col: card(k, v)
        st.download_button("Dataset PDF report", reports.dataset_pdf(r), "dataset_report.pdf")
        st.json({k: r[k] for k in ("class_counts", "imbalance_ratio", "split_counts", "dims", "note")})
        st.plotly_chart(style(px.pie(names=list(r["split_counts"]), values=list(r["split_counts"].values()), hole=.6, title="Split")), use_container_width=True)
        st.plotly_chart(style(px.bar(x=list(r["class_counts"]), y=list(r["class_counts"].values()), title="Class distribution")), use_container_width=True)
        st.plotly_chart(style(px.bar(x=list(r["dims"]), y=list(r["dims"].values()), title="Image dimension distribution (top 10)")), use_container_width=True)
        cl = st.selectbox("Gallery class", C.CLASSES); g = split_df()[split_df().label == cl].head(8); cols = st.columns(4)
        for i, pth in enumerate(g.path): cols[i % 4].image(pth)
    else: st.info("No dataset yet. Download it or point to a local folder with class sub-folders.")
