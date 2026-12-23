from components.common import *

def render():
    st.title("Prediction History"); a, b = st.columns([3, 1]); q = a.text_input("Search filename"); cat = b.selectbox("Category", ["All"] + [C.LABELS[c] for c in C.CLASSES])
    rows = db.search(q, cat)
    if not rows: return st.info("No predictions yet.")
    st.dataframe(pd.DataFrame(rows).drop(columns=["probabilities"]), use_container_width=True)
    st.download_button("CSV", db.to_csv(rows), "predictions.csv"); st.download_button("PDF", reports.pdf_summary("Prediction history", [{k: r[k] for k in ("id", "filename", "predicted", "confidence", "model_version", "timestamp")} for r in rows]), "predictions.pdf")
    i = st.number_input("Record ID", 1, max(r["id"] for r in rows), rows[0]["id"]); rec = db.get(int(i))
    if rec: st.json({k: v for k, v in rec.items() if k != "image"}); 
    if rec and st.button("Delete record"): db.delete(int(i)); st.rerun()
