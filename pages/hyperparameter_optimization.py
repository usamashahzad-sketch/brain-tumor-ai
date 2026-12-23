from components.common import *

def render():
    st.title("Hyperparameter Optimization"); st.caption("Random search scored on the validation split only. The test set is never used for tuning; evaluate the final model on it afterwards.")
    if split_df() is None: return st.warning("Prepare the dataset first.")
    try: from core import hpo, trainer
    except ImportError: return st.error("TensorFlow is not installed.")
    a, b, c = st.columns(3); arch = a.selectbox("Model", ["custom_cnn", "efficientnetb0"]); n = int(b.number_input("Trials", 1, 100, 8)); ep = int(c.number_input("Epochs per trial", 1, 50, 5))
    a, b = st.columns(2); lr = a.slider("Learning-rate range (log10)", -5.0, -1.0, (-4.0, -2.0)); dr = b.slider("Dropout range", 0.0, .6, (.1, .5))
    bs = a.multiselect("Batch sizes", [8, 16, 32, 64], [16, 32]); opt = b.multiselect("Optimizers", ["adam", "adamw", "sgd"], ["adam", "adamw"])
    fl = a.multiselect("CNN base filters", [16, 32, 48, 64], [32, 64]); ftl = b.multiselect("EfficientNet layers to unfreeze", [20, 40, 80], [20, 40]); ft = st.checkbox("Include EfficientNet fine-tuning stage in trials", False)
    if st.button("Run search"):
        if not (bs and opt and fl and ftl): return st.error("Select at least one value in every list.")
        bar, tab = st.progress(0.0), st.empty()
        def cb(i, trials): bar.progress(i / n); tab.dataframe(hpo.table(trials), use_container_width=True)
        st.session_state["sid"] = hpo.search(dict(arch=arch, lr_min=10 ** lr[0], lr_max=10 ** lr[1], bs=bs, optimizers=opt, dropout=dr, filters=fl, epochs=ep, finetune=ft, ft_layers=ftl), n, cb)
    ss = hpo.list_searches()
    if not ss: return st.info("No searches yet.")
    sid = st.selectbox("Search", ss, index=ss.index(st.session_state.get("sid", ss[0])) if st.session_state.get("sid", ss[0]) in ss else 0); r = hpo.load(sid); df = hpo.table(r["trials"])
    st.dataframe(df, use_container_width=True); a, b = st.columns(2)
    a.plotly_chart(style(px.scatter(df, x="lr", y="val_accuracy", color="optimizer", size="dropout", log_x=True, hover_data=["trial", "bs", "filters"], title="Validation accuracy vs learning rate")), use_container_width=True)
    b.plotly_chart(style(px.bar(df, x="trial", y=["val_accuracy", "val_loss"], barmode="group", title="Trial results")), use_container_width=True)
    if not r["best"]: return st.error("All trials failed — see the error column.")
    st.subheader("Best configuration"); st.json(r["best"]); fe = st.number_input("Epochs for final model", 1, 300, 30)
    if st.button("Train final model with this configuration"):
        from pages.training import _run
        _run({**r["best"], "epochs": int(fe)}); st.info("Now evaluate it once on the test set in Model Evaluation.")
