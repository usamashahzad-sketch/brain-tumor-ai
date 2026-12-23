from components.common import *

def render():
    st.title("Model Evaluation")
    if not models_list(): return st.warning("No models.")
    ver = st.selectbox("Model", [m["version"] for m in models_list()]); m = metrics(ver)
    if st.button("Evaluate on held-out test set"):
        from core import evaluator
        with st.spinner("Evaluating…"): m = evaluator.evaluate(ver)
    if not m: return st.info("Not evaluated yet.")
    rep = m["report"]; c = st.columns(4)
    for col, (k, v) in zip(c, [("Accuracy", m["accuracy"]), ("Macro F1", rep["macro avg"]["f1-score"]), ("Weighted F1", rep["weighted avg"]["f1-score"]), ("ROC-AUC (OvR)", m["roc_auc_ovr"])]):
        with col: card(k, f"{v:.3f}")
    a, b = st.columns(2)
    a.plotly_chart(style(px.imshow(m["confusion"], x=C.CLASSES, y=C.CLASSES, text_auto=True, color_continuous_scale="Purples", title="Confusion matrix")), use_container_width=True)
    fig = go.Figure([go.Scatter(x=r["fpr"], y=r["tpr"], name=f'{k} (AUC {r["auc"]:.3f})') for k, r in m["roc"].items()]); b.plotly_chart(style(fig.update_layout(title="ROC (One-vs-Rest)")), use_container_width=True)
    if "pr" in m:
        figp = go.Figure([go.Scatter(x=r["recall"], y=r["precision"], name=f'{k} (AP {r["ap"]:.3f})') for k, r in m["pr"].items()])
        st.plotly_chart(style(figp.update_layout(title="Precision–Recall curves", xaxis_title="Recall", yaxis_title="Precision")), use_container_width=True)
    df = pd.DataFrame({k: rep[k] for k in C.CLASSES}).T; st.plotly_chart(style(px.bar(df[["precision", "recall", "f1-score"]], barmode="group", title="Per-class performance")), use_container_width=True)
    st.plotly_chart(style(px.histogram(x=m["max_conf"], nbins=20, title="Prediction confidence distribution")), use_container_width=True)
    st.download_button("Confusion matrix CSV", pd.DataFrame(m["confusion"], index=C.CLASSES, columns=C.CLASSES).to_csv(), f"{ver}_confusion.csv"); st.download_button("Metrics CSV", df.to_csv(), f"{ver}_metrics.csv"); st.download_button("Classification report JSON", json.dumps(rep, indent=2), f"{ver}_report.json")
    st.download_button("PDF report (with charts)", reports.evaluation_pdf(ver), f"{ver}_evaluation.pdf")
