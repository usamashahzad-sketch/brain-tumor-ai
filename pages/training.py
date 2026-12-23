from components.common import *

def _run(cfg=None, resume=None):
    from core import trainer
    cfg = {**trainer.DEFAULT, **cfg} if cfg else None
    total = (cfg or json.loads((C.MODELS / resume / "state.json").read_text())["config"]); total = total["epochs"] + (total["ft_epochs"] if total["finetune"] and total["arch"] == "efficientnetb0" else 0)
    bar, info, log, ch = st.progress(0.0), st.empty(), st.empty(), st.empty(); rows = []

    def cb(g, l):
        rows.append({"epoch": g, "stage": l["stage"], **{k: round(v, 4) for k, v in l.items() if k not in ("stage",)}}); bar.progress(min(g / total, 1.0)); info.caption(f"Epoch {g}/{total} · stage {l['stage']} · {l['elapsed']:.0f}s")
        log.dataframe(pd.DataFrame(rows), use_container_width=True); d = pd.DataFrame(rows).set_index("epoch")
        ch.plotly_chart(style(px.line(d[["accuracy", "val_accuracy", "loss", "val_loss"]], title="Live training curves")), use_container_width=True, key=f"c{g}")
    try:
        ver, h = trainer.run(cfg, cb, resume)
        s = json.loads((C.MODELS / ver / "state.json").read_text()); (st.success if s["status"] == "completed" else st.warning)(f"{ver} — status: {s['status']}" + (f" ({s.get('error')})" if s.get("error") else ""))
    except ValueError as e: st.error(str(e))
    except Exception as e: st.error(f"Training failed: {e}")

def render():
    st.title("Model Training")
    if split_df() is None: return st.warning("Prepare the dataset first (Dataset Explorer).")
    try: from core import trainer, models
    except ImportError: return st.error("TensorFlow is not installed.")
    st.caption(f"Devices: {models.gpu_info()}")
    inc = trainer.incomplete()
    if inc:
        st.markdown('<div class="glass"><span class="k">Interrupted sessions detected</span> — resume from the last valid checkpoint, or dismiss and start fresh.</div>', unsafe_allow_html=True)
        for s in inc:
            a, b, c = st.columns([4, 1, 1]); a.write(f"**{s['version']}** · epoch {s['epoch']} · last update {s.get('updated', '')}")
            if b.button("Resume", key=f"r{s['version']}"): _run(resume=s["version"])
            if c.button("Dismiss", key=f"d{s['version']}"): trainer.abandon(s["version"]); st.rerun()
    D = trainer.DEFAULT; a, b, c, d = st.columns(4)
    arch = a.selectbox("Model", list(models.BUILDERS)); ep = b.number_input("Epochs (stage 1)", 1, 300, D["epochs"]); bs = c.selectbox("Batch size", [8, 16, 32, 64], 2); lr = d.number_input("Learning rate", 1e-6, 1e-1, D["lr"], step=1e-4, format="%.6f")
    a, b, c, d = st.columns(4); opt = a.selectbox("Optimizer", list(models.OPT)); dr = b.slider("Dropout", 0.0, .6, D["dropout"]); fl = c.selectbox("CNN base filters", [16, 32, 48, 64], 1); ce = d.number_input("Checkpoint every N epochs", 1, 20, 1)
    cfg = dict(arch=arch, epochs=int(ep), bs=bs, lr=lr, optimizer=opt, dropout=dr, filters=fl, ckpt_every=int(ce))
    if arch == "efficientnetb0":
        ft = st.toggle("Enable stage-2 fine-tuning (unfreeze upper layers, BatchNorm stays frozen)", True); a, b, c = st.columns(3)
        cfg.update(finetune=ft, ft_layers=int(a.number_input("Layers to unfreeze", 5, 200, D["ft_layers"], disabled=not ft)), ft_lr=b.number_input("Fine-tune LR", 1e-7, 1e-3, D["ft_lr"], step=1e-6, format="%.7f", disabled=not ft), ft_epochs=int(c.number_input("Fine-tune epochs", 1, 200, D["ft_epochs"], disabled=not ft)))
    if st.button("Start new training session"): _run(cfg)
    ss = trainer.sessions()
    if ss: st.subheader("Training session history"); st.dataframe(pd.DataFrame([{"session": s["version"], "model": s["config"].get("arch"), "status": s["status"], "epoch": s["epoch"], "created": s.get("created"), "updated": s.get("updated")} for s in ss]), use_container_width=True)
