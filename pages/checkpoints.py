from pathlib import Path
from components.common import *

def render():
    st.title("Checkpoint Manager")
    from core import checkpoints as K
    rows = K.list_all()
    if not rows: return st.info("No checkpoints yet — they are written during training.")
    df = pd.DataFrame(rows); st.dataframe(df.drop(columns=["path"]), use_container_width=True)
    st.plotly_chart(style(px.bar(df, x="session", y="val_accuracy", color="kind", barmode="group", hover_data=["epoch", "file", "stage"], title="Checkpoint comparison (validation accuracy)")), use_container_width=True)
    lbl = [f'{r["session"]} · {r["file"]}' for r in rows]; r = rows[lbl.index(st.selectbox("Checkpoint", lbl))]
    st.caption(("★ best  " if r["is_best"] else "") + ("● latest" if r["is_latest"] else ""))
    a, b, c, d = st.columns(4)
    if a.button("Validate / load"):
        try: m = K.validate(r["path"]); st.success(f"Valid · {m.count_params():,} parameters · {m.input_shape} → {m.output_shape}")
        except ValueError as e: st.error(str(e))
    b.download_button("Export", Path(r["path"]).read_bytes(), r["file"])
    if c.button("Resume session"):
        from core import trainer
        if r["session"] not in [s["version"] for s in trainer.incomplete()]: st.info("This session is already completed; start a new session from Model Training.")
        else:
            from pages.training import _run; _run(resume=r["session"])
    ok = d.checkbox("Confirm delete")
    if d.button("Delete"):
        if not ok: st.warning("Tick the confirmation box first.")
        else:
            try: K.delete(r); st.rerun()
            except PermissionError as e: st.error(str(e))
