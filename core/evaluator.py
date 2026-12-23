import json, numpy as np, pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, auc, precision_recall_curve, average_precision_score
import config as C
from core import trainer, predictor

def evaluate(ver, bs=32):
    """Evaluates on the held-out test split only. Writes metrics.json into the model folder."""
    sp = pd.read_csv(C.DATA/"split.csv"); te = sp[sp.split == "test"]
    m = predictor.load(ver); P = m.predict(trainer.make_ds(te, bs, False), verbose=0)
    y = te.label.map(C.CLASSES.index).values; yp = P.argmax(1)
    rep = classification_report(y, yp, target_names=C.CLASSES, output_dict=True, zero_division=0)
    Y = np.eye(4)[y]; rocs = {}
    for i, c in enumerate(C.CLASSES):
        f, t, _ = roc_curve(Y[:, i], P[:, i]); rocs[c] = dict(fpr=f.tolist(), tpr=t.tolist(), auc=float(auc(f, t)))
    pr = {}
    for i, c in enumerate(C.CLASSES):
        p_, r_, _ = precision_recall_curve(Y[:, i], P[:, i]); pr[c] = dict(precision=p_.tolist(), recall=r_.tolist(), ap=float(average_precision_score(Y[:, i], P[:, i])))
    out = dict(pr=pr, accuracy=float((y == yp).mean()), report=rep, confusion=confusion_matrix(y, yp).tolist(),
               roc_auc_ovr=float(roc_auc_score(Y, P, average="macro")), roc=rocs, n_test=len(te), max_conf=P.max(1).tolist())
    (C.MODELS/ver/"metrics.json").write_text(json.dumps(out)); return out
