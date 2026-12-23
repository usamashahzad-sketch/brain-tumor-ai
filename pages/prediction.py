from components.common import *

def _show(res, explain):
    L, R = st.columns(2, gap="large"); name = C.LABELS[C.CLASSES[res["idx"]]]; verdict = "No tumor detected" if C.CLASSES[res["idx"]] == "notumor" else f"Tumor detected — {name}"
    R.markdown(f'<div class="glass"><div class="k">Predicted category</div><div class="v">{name}</div><div class="mint" style="margin:4px 0">{verdict}</div>Confidence <b class="mint">{res["conf"]:.2%}</b> ({res["band"]})<br><span class="k">{res["ts"]} · {res["ver"]} · Complete</span></div>', unsafe_allow_html=True)
    R.plotly_chart(style(px.bar(x=list(res["probs"].values()), y=[C.LABELS[c] for c in res["probs"]], orientation="h")), use_container_width=True)
    R.caption("Softmax confidence is not a calibrated medical probability. Research use only.")
    L.image(res["arr"], caption="Original", use_container_width=True)
    c = st.columns(3); c[0].image(res["arr"], "Original", use_container_width=True); c[1].image(res["heat"], "Grad-CAM heatmap", use_container_width=True); c[2].image(res["ov"], "Overlay", use_container_width=True)
    st.caption("Grad-CAM shows approximate model attention, not tumor segmentation.")
    st.download_button("Download prediction report (PDF)", reports.prediction_pdf(res["name"], res["raw"], res["probs"], res["conf"], res["ver"], res["ts"], res["band"], res["ov"]), f"prediction_{res['name']}.pdf")

def render(explain=False):
    st.title("Explainable AI" if explain else "MRI Prediction"); ML = models_list()
    if not ML: return st.warning("Train a model first.")
    from core import predictor
    ver = st.selectbox("Model", [m["version"] for m in ML]); layer = None
    if explain:
        try: layer = st.selectbox("Grad-CAM layer", predictor.conv_layers(ver), index=None, placeholder="Last convolutional layer (default)")
        except Exception as e: return st.error(f"Could not load model: {e}")
    up = st.file_uploader("Drag & drop or browse an MRI image (JPG/PNG)", ["jpg", "jpeg", "png"])
    if not up: return st.info("Upload an unseen MRI image to analyse. It is not added to any training data.")
    raw = up.getvalue()
    try: w, h = data.validate_upload(up.name, raw)
    except ValueError as e: return st.error(str(e))
    arr = data.load_image(raw); st.image(raw, caption=f"{up.name} · {w}×{h}", width=320); key = (up.name, len(raw), ver, layer)
    if st.button("Run analysis"):
        ph = st.empty(); ph.markdown(scan_html() + skeleton(60), unsafe_allow_html=True)
        try: r = predictor.predict(ver, arr); cam, heat, ov = predictor.gradcam(ver, arr, r["idx"], layer)
        except Exception as e: ph.empty(); return st.error(f"Prediction failed: {e}")
        ph.empty(); name = C.LABELS[C.CLASSES[r["idx"]]]
        db.add(up.name, name, r["probs"], r["conf"], ver, raw if load_settings()["store_img"] else None)
        st.session_state["pred"] = dict(key=key, idx=r["idx"], probs=r["probs"], conf=r["conf"], band=predictor.conf_band(r["conf"]), ts=time.strftime("%Y-%m-%d %H:%M:%S"), ver=ver, arr=arr.astype(np.uint8), heat=heat, ov=ov, raw=raw, name=up.name)
    if st.session_state.get("pred", {}).get("key") == key: _show(st.session_state["pred"], explain)   # survives reruns (e.g. clicking download)
