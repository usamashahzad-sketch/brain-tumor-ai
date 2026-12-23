"""PDF reports with embedded Matplotlib charts (ReportLab platypus: tables/pages flow and paginate automatically)."""
import io, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from PIL import Image as PI
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, Image, KeepTogether
import config as C
DISCLAIMER = "Academic research tool. Not a clinically validated diagnostic device and not medical advice. Softmax confidence is not a calibrated probability; Grad-CAM shows approximate model attention, not tumor segmentation."
V, M, G = "#7a6bea", "#2bb3a0", "#d6a86c"; S = getSampleStyleSheet()
def _fig(fig, w=15.5):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=140, bbox_inches="tight"); plt.close(fig); b.seek(0); im = PI.open(io.BytesIO(b.getvalue()))
    b.seek(0); return Image(b, width=w * cm, height=w * cm * im.height / im.width)
def _tbl(rows, widths=None):
    t = Table([[str(c) for c in r] for r in rows], colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E9E6FF")), ("FONTSIZE", (0, 0), (-1, -1), 7.5), ("GRID", (0, 0), (-1, -1), .25, colors.grey), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F6FC")])])); return t
def _kv(d): return _tbl([["Item", "Value"]] + [[k, v] for k, v in d.items()], [5 * cm, 11 * cm])
def _h(t): return Paragraph(t, S["Heading2"])
def _build(title, parts):
    buf = io.BytesIO(); doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm, title=title)
    doc.build([Paragraph(title, S["Title"]), Paragraph(DISCLAIMER, S["Italic"]), Spacer(1, 10)] + parts); return buf.getvalue()
def _lines(h, pairs, title, yl):
    fig, ax = plt.subplots(figsize=(7, 3)); [ax.plot(range(1, len(h[k]) + 1), h[k], label=k, color=c) for k, c in pairs if k in h]
    ax.set(title=title, xlabel="epoch", ylabel=yl); ax.legend(); ax.grid(alpha=.2); return _fig(fig)
def _bars(labels, vals, title, color=V):
    fig, ax = plt.subplots(figsize=(7, 3)); ax.bar([str(l) for l in labels], vals, color=color); ax.set_title(title); plt.setp(ax.get_xticklabels(), rotation=20); ax.grid(alpha=.2, axis="y"); return _fig(fig)
def _curves(d, xk, yk, title, xl, yl, diag=False):
    fig, ax = plt.subplots(figsize=(6, 4))
    for (k, r), c in zip(d.items(), (V, M, G, "#c35b7a")): ax.plot(r[xk], r[yk], label=f"{k} ({'AUC' if 'auc' in r else 'AP'} {r.get('auc', r.get('ap', 0)):.3f})", color=c)
    if diag: ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set(title=title, xlabel=xl, ylabel=yl); ax.legend(fontsize=7); ax.grid(alpha=.2); return _fig(fig, 12.5)
def _cm(cm):
    fig, ax = plt.subplots(figsize=(4.6, 4)); ax.imshow(cm, cmap="Purples"); ax.set_xticks(range(4), C.CLASSES, rotation=30); ax.set_yticks(range(4), C.CLASSES); ax.set(xlabel="Predicted", ylabel="True", title="Confusion matrix")
    [ax.text(j, i, cm[i][j], ha="center", va="center") for i in range(4) for j in range(4)]; return _fig(fig, 10)
def _ld(ver):
    d = C.MODELS / ver; j = lambda n: json.loads((d / n).read_text()) if (d / n).exists() else {}
    return j("meta.json"), j("history.json"), j("metrics.json"), j("state.json")
def _cfg(meta, st): return {k: v for k, v in (meta.get("config") or st.get("config") or {}).items()}

def evaluation_pdf(ver):
    meta, h, m, st = _ld(ver); rep = m.get("report", {}); q = C.DATA / "quality_report.json"; qr = json.loads(q.read_text()) if q.exists() else {}
    p = [_h("Project and model"), _kv({"Model version": ver, "Architecture": meta.get("arch"), "Created": meta.get("created"), "Training seconds": meta.get("train_seconds"), "Epochs run": meta.get("epochs_run"), "Devices": meta.get("devices"), "Seed": meta.get("seed")}),
         _h("Dataset"), _kv({"Dataset": meta.get("dataset"), "Splits": meta.get("split_counts"), "Class counts": qr.get("class_counts"), "Corrupted / exact dup / near dup": f'{qr.get("corrupted")} / {qr.get("exact_duplicates")} / {qr.get("near_duplicates")}', "Note": qr.get("note")}),
         _h("Training configuration"), _kv(_cfg(meta, st)), _h("Training curves"), _lines(h, [("accuracy", V), ("val_accuracy", M)], "Accuracy", "accuracy"), _lines(h, [("loss", V), ("val_loss", M)], "Loss", "loss")]
    if m:
        cls = [[c, *[f"{rep[c][k]:.3f}" for k in ("precision", "recall", "f1-score")], int(rep[c]["support"])] for c in C.CLASSES] + [[k, *[f"{rep[k][x]:.3f}" for x in ("precision", "recall", "f1-score")], int(rep[k]["support"])] for k in ("macro avg", "weighted avg")]
        p += [_h("Evaluation on held-out test set"), _kv({"Test images": m["n_test"], "Accuracy": f'{m["accuracy"]:.4f}', "ROC-AUC (OvR macro)": f'{m["roc_auc_ovr"]:.4f}', "Macro F1": f'{rep["macro avg"]["f1-score"]:.4f}'}), Spacer(1, 8),
              KeepTogether([_cm(m["confusion"])]), _curves(m["roc"], "fpr", "tpr", "ROC (one-vs-rest)", "FPR", "TPR", True)]
        if "pr" in m: p.append(_curves(m["pr"], "recall", "precision", "Precision–Recall", "Recall", "Precision"))
        p += [_h("Per-class precision, recall, F1"), _bars(C.CLASSES, [rep[c]["f1-score"] for c in C.CLASSES], "Per-class F1"), _h("Classification report"), _tbl([["class", "precision", "recall", "f1", "support"]] + cls)]
    else: p.append(Paragraph("This model has not been evaluated on the test set yet.", S["Normal"]))
    return _build(f"Evaluation report — {ver}", p)
def training_pdf(ver):
    meta, h, _, st = _ld(ver); n = len(h.get("loss", [])); keys = [k for k in ("accuracy", "val_accuracy", "loss", "val_loss", "lr", "stage") if k in h]
    cps = [[c["file"], c["kind"], c["epoch"], f'{c["val_accuracy"]:.4f}', c["time"]] for c in st.get("checkpoints", [])]
    p = [_h("Training configuration"), _kv(_cfg(meta, st)), _kv({"Status": st.get("status", meta.get("status")), "Duration (s)": meta.get("train_seconds", st.get("elapsed")), "Epochs": n, "Best val accuracy": meta.get("best_val_acc")}),
         _lines(h, [("accuracy", V), ("val_accuracy", M)], "Accuracy", "accuracy"), _lines(h, [("loss", V), ("val_loss", M)], "Loss", "loss"), _lines(h, [("lr", G)], "Learning rate", "lr"),
         _h("Best / latest checkpoints"), _tbl([["file", "kind", "epoch", "val_acc", "time"]] + cps), _h("Epoch-by-epoch metrics"),
         _tbl([["epoch"] + keys] + [[i + 1] + [f"{h[k][i]:.5g}" for k in keys] for i in range(n)])]
    return _build(f"Training report — {ver}", p)
def prediction_pdf(filename, img_bytes, probs, conf, version, ts, band, overlay=None):
    def png(im): b = io.BytesIO(); im.convert("RGB").resize((320, 320)).save(b, "PNG"); b.seek(0); return Image(b, 6.5 * cm, 6.5 * cm)
    ims = [png(PI.open(io.BytesIO(img_bytes)))] + ([png(PI.fromarray(overlay))] if overlay is not None else []); cap = ["Uploaded MRI"] + (["Grad-CAM overlay (approximate attention)"] if overlay is not None else [])
    top = max(probs, key=probs.get)
    p = [Table([ims, cap]), Spacer(1, 8), _kv({"File": filename, "Predicted class": C.LABELS[top], "Confidence (softmax)": f"{conf:.2%} ({band})", "Timestamp": ts, "Model version": version}),
         _bars([C.LABELS[c] for c in C.CLASSES], [probs[c] for c in C.CLASSES], "Class probabilities (uncalibrated)", M), _tbl([["Class", "Probability"]] + [[C.LABELS[c], f"{probs[c]:.4f}"] for c in C.CLASSES])]
    return _build("MRI prediction report", p)
def dataset_pdf(r):
    sc = r.get("split_counts", {}); dims = r.get("dims", {})
    p = [_kv({"Total images": r["total"], "Corrupted": r["corrupted"], "Exact duplicates": r["exact_duplicates"], "Near duplicates": r["near_duplicates"], "Imbalance ratio": r["imbalance_ratio"], "Note": r["note"]}),
         _bars(list(r["class_counts"]), list(r["class_counts"].values()), "Class distribution")]
    if sc: p.append(_bars(list(sc), list(sc.values()), "Split distribution (after duplicate removal)", M))
    if dims: p += [_bars(list(dims), list(dims.values()), "Image dimensions (top 10)", G), _tbl([["dimension", "count"]] + [[k, v] for k, v in dims.items()])]
    return _build("Dataset quality report", p)
def pdf_summary(title, rows, kv=None):
    return _build(title, ([_kv(kv)] if kv else []) + ([_tbl([list(rows[0])] + [[str(v)[:40] for v in r.values()] for r in rows])] if rows else []))
