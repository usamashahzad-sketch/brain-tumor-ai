from components.common import *

def render():
    st.title("Overview"); best = max([(metrics(m["version"]) or {}).get("accuracy", 0) for m in models_list()] or [0])
    c = st.columns(5)
    with c[0]: card("Dataset images", len(split_df()) if split_df() is not None else "—")
    with c[1]: card("Trained models", len(models_list()))
    with c[2]: card("Best test accuracy", f"{best:.2%}" if best else "—")
    with c[3]: card("Predictions", len(db.search()))
    with c[4]: card("Latest model", models_list()[0]["arch"] if models_list() else "None")
    a, b = st.columns(2)
    if split_df() is not None: a.plotly_chart(style(px.histogram(split_df(), x="label", color="split", barmode="group", title="Class / split distribution")), use_container_width=True)
    if models_list():
        h = json.loads((C.MODELS/models_list()[0]["version"]/"history.json").read_text())
        b.plotly_chart(style(px.line(pd.DataFrame({k: h[k] for k in ("accuracy", "val_accuracy")}), title="Latest training accuracy")), use_container_width=True)
    allp = db.search()
    if allp: st.plotly_chart(style(px.histogram(pd.DataFrame(allp), x="predicted", title="Prediction class distribution")), use_container_width=True)
    rows = db.search()[:8]
    if rows: st.dataframe(pd.DataFrame(rows).drop(columns=["probabilities"]), use_container_width=True)
