from components.common import *

def render():
    st.title("Model Management")
    if not models_list(): return st.info("No models yet.")
    rows = []
    for m in models_list():
        mt = metrics(m["version"]); sz = sum(f.stat().st_size for f in (C.MODELS/m["version"]).glob("*.keras")) / 1e6
        rows.append({"version": m["version"], "arch": m["arch"], "epochs": m["epochs_run"], "val_acc": round(m["best_val_acc"], 4), "test_acc": round(mt["accuracy"], 4) if mt else None, "train_s": m["train_seconds"], "MB": round(sz, 1), "created": m["created"]})
    df = pd.DataFrame(rows); df["test_acc"] = pd.to_numeric(df["test_acc"], errors="coerce"); st.dataframe(df, use_container_width=True); st.plotly_chart(style(px.bar(df, x="version", y=["val_acc", "test_acc"], barmode="group", title="Model comparison")), use_container_width=True)
    st.plotly_chart(style(px.bar(df, x="version", y="train_s", title="Training time (s)")), use_container_width=True)
    hs = go.Figure([go.Scatter(y=json.loads((C.MODELS/m["version"]/"history.json").read_text())["val_accuracy"], name=m["version"]) for m in models_list()])
    st.plotly_chart(style(hs.update_layout(title="Validation accuracy by epoch", xaxis_title="epoch")), use_container_width=True)
    v = st.selectbox("Model", df.version); f = C.MODELS/v/"model.keras"
    if f.exists(): st.download_button("Export model", f.read_bytes(), f"{v}.keras")
    st.download_button("Training report (PDF)", reports.training_pdf(v), f"{v}_training.pdf")
    bf = C.MODELS/v/"best.keras"
    if bf.exists(): st.download_button("Export best checkpoint", bf.read_bytes(), f"{v}_best.keras")
    with st.expander("Architecture"):
        try:
            from core import predictor; s = []; predictor.load(v).summary(print_fn=s.append); st.code("\n".join(s))
        except Exception as e: st.error(f"Could not load model: {e}")
    if st.checkbox("I understand deletion is permanent") and st.button("Delete model"):
        import shutil; shutil.rmtree(C.MODELS/v); st.rerun()
