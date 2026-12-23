"""Training with per-epoch recovery state (weights + optimizer + LR + history + config), two-stage fine-tuning, resume. Test split is never used here."""
import json, os, time, shutil
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, tensorflow as tf
from tensorflow import keras
from sklearn.utils.class_weight import compute_class_weight
import config as C
from core import data, models
DEFAULT = dict(arch="custom_cnn", epochs=20, bs=32, lr=1e-3, optimizer="adam", dropout=.25, filters=32, finetune=False, ft_layers=40, ft_lr=1e-5, ft_epochs=10, ckpt_every=1, patience=6, weights="imagenet")
now = lambda: datetime.now().isoformat(timespec="seconds")
def _atomic(p, text): t = str(p) + ".tmp"; Path(t).write_text(text); os.replace(t, p)
def _load(path, y):
    img = tf.numpy_function(lambda p: data.load_image(p.decode()), [path], tf.float32); img.set_shape((C.IMG, C.IMG, 3)); return img, y
_AUG = keras.Sequential([keras.layers.RandomRotation(0.05), keras.layers.RandomZoom(0.1), keras.layers.RandomTranslation(0.05, 0.05),
                         keras.layers.RandomBrightness(0.1, value_range=(0, 255)), keras.layers.RandomFlip("horizontal")])
def make_ds(df, bs, train):
    ds = tf.data.Dataset.from_tensor_slices((df.path.values, df.label.map(C.CLASSES.index).values))
    if train: ds = ds.shuffle(len(df), seed=C.SEED)
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE).batch(bs)
    if train: ds = ds.map(lambda x, y: (_AUG(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)  # augmentation: train only
    return ds.prefetch(tf.data.AUTOTUNE)

class Session(keras.callbacks.Callback):
    def __init__(self, d, s, stage, cb, t0):
        super().__init__(); self.d, self.s, self.stage, self.cb, self.t0 = d, s, stage, cb, t0; self.best = _best(s, stage) or 0
    def _rec(self, kind, file, g, logs):
        e = dict(file=file, kind=kind, stage=self.stage, epoch=g, val_accuracy=float(logs.get("val_accuracy", 0)), val_loss=float(logs.get("val_loss", 0)), time=now())
        self.s["checkpoints"] = [c for c in self.s["checkpoints"] if c["file"] != file] + [e]
    def on_epoch_end(self, epoch, logs=None):
        logs, s, g = logs or {}, self.s, epoch + 1; h = s["history"]
        for k, v in logs.items():
            if k != "learning_rate": h.setdefault(k, []).append(float(v))
        h.setdefault("lr", []).append(float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))); h.setdefault("stage", []).append(self.stage)
        s.update(epoch=g, stage=self.stage, updated=now(), elapsed=time.time() - self.t0)
        if self.d:
            v = float(logs.get("val_accuracy", 0))
            if v > self.best: self.best = v; self._rec("best", f"best_stage{self.stage}.keras", g, logs)   # file written by ModelCheckpoint just before
            if g % s["config"]["ckpt_every"] == 0:   # rolling "last" checkpoint: full model incl. optimizer state, replaced atomically
                tmp = self.d / "last.tmp.keras"; self.model.save(tmp); os.replace(tmp, self.d / "last.keras"); self._rec("last", "last.keras", g, logs)
            _atomic(self.d / "state.json", json.dumps(s))
        if self.cb: self.cb(g, {**logs, "elapsed": s["elapsed"], "stage": self.stage})
def _best(s, stage):
    v = [c["val_accuracy"] for c in s["checkpoints"] if c["file"] == f"best_stage{stage}.keras"]; return max(v) if v else None
def _resume_model(d):
    for f in [d / "last.keras"] + sorted(d.glob("best_stage*.keras"), reverse=True):
        try: return keras.models.load_model(f)
        except Exception: continue
    raise ValueError("No valid checkpoint in this session (missing or corrupted). Start a fresh training run.")

def run(cfg=None, progress_cb=None, resume=None, persist=True):
    """Returns (version, history). resume=<version> continues the last valid checkpoint of an interrupted session; persist=False is used by HPO (no files)."""
    keras.utils.set_random_seed(C.SEED); t0 = time.time()
    if resume:
        d = C.MODELS / resume; s = json.loads((d / "state.json").read_text()); cfg = s["config"]; m = _resume_model(d); sp = pd.read_csv(d / "split.csv"); ver = resume; t0 -= s.get("elapsed", 0)
    else:
        cfg = {**DEFAULT, **(cfg or {})}; sp = pd.read_csv(C.DATA / "split.csv"); d = None; ver = None
        if persist:
            base = f"{cfg['arch']}_{datetime.now():%Y%m%d_%H%M%S}"; ver, n = base, 1
            while (C.MODELS / ver).exists(): n += 1; ver = f"{base}_{n}"   # never reuse/overwrite a session folder
            d = C.MODELS / ver; d.mkdir(parents=True); shutil.copy(C.DATA / "split.csv", d / "split.csv")
        m = models.BUILDERS[cfg["arch"]](**cfg)
        s = dict(version=ver, config=cfg, status="running", epoch=0, stage=1, stages_done=[], history={}, checkpoints=[], created=now(), elapsed=0, split_counts=sp.split.value_counts().to_dict(), seed=C.SEED, devices=models.gpu_info())
        if d: (d / "arch.json").write_text(m.to_json()); _atomic(d / "state.json", json.dumps(s))
    s["status"] = "running"
    tr, va = sp[sp.split == "train"], sp[sp.split == "val"]
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(4), y=tr.label.map(C.CLASSES.index))))
    e1 = cfg["epochs"]; e2 = cfg["ft_epochs"] if cfg["finetune"] and cfg["arch"] == "efficientnetb0" else 0
    try:
        for stage, lo, hi in ((1, 0, e1), (2, e1, e1 + e2)):
            if hi <= lo or stage in s["stages_done"]: continue
            if stage == 2 and not s.get("ft_started"): m = models.set_finetune(m, cfg["ft_layers"], cfg["ft_lr"], cfg["optimizer"]); s["ft_started"] = True
            s["stage"] = stage
            cbs = [keras.callbacks.EarlyStopping(patience=cfg["patience"], restore_best_weights=True, monitor="val_loss"), keras.callbacks.ReduceLROnPlateau(factor=.5, patience=max(1, cfg["patience"] // 2))]
            if d: cbs += [keras.callbacks.ModelCheckpoint(str(d / f"best_stage{stage}.keras"), save_best_only=True, monitor="val_accuracy", initial_value_threshold=_best(s, stage)),
                          keras.callbacks.CSVLogger(str(d / "log.csv"), append=True), keras.callbacks.TensorBoard(str(C.LOGS / "tb" / ver))]
            cbs.append(Session(d, s, stage, progress_cb, t0))
            m.fit(make_ds(tr, cfg["bs"], True), validation_data=make_ds(va, cfg["bs"], False), epochs=hi, initial_epoch=max(s["epoch"], lo), class_weight=cw, callbacks=cbs, verbose=0)
            s["stages_done"].append(stage)
    except BaseException as ex:   # crash/stop: state.json keeps the last epoch; session shows up as resumable
        s.update(status="interrupted", error=repr(ex), updated=now())
        if d: _atomic(d / "state.json", json.dumps(s))
        if not persist or not isinstance(ex, Exception): raise
        return ver, s["history"]
    h = s["history"]; s.update(status="completed", updated=now(), elapsed=time.time() - t0)
    if d:
        m.save(d / "model.keras"); (d / "history.json").write_text(json.dumps(h)); _atomic(d / "state.json", json.dumps(s))
        (d / "meta.json").write_text(json.dumps(dict(version=ver, arch=cfg["arch"], status="completed", config=cfg, epochs_run=len(h["loss"]), epochs_max=e1 + e2, batch_size=cfg["bs"], lr=cfg["lr"],
            train_seconds=round(s["elapsed"], 1), best_val_acc=max(h["val_accuracy"]), created=s["created"], dataset="masoudnickparvar/brain-tumor-mri-dataset", split_counts=s["split_counts"], seed=C.SEED, devices=s["devices"])))
    return ver, h
def sessions():
    out = []
    for p in sorted(C.MODELS.glob("*/state.json")):
        try: out.append(json.loads(p.read_text()))
        except ValueError: out.append(dict(version=p.parent.name, status="corrupted state", epoch=0, updated="", config={}, checkpoints=[]))
    return out
def incomplete(): return [s for s in sessions() if s["status"] in ("running", "interrupted")]
def abandon(ver):
    p = C.MODELS / ver / "state.json"; s = json.loads(p.read_text()); s["status"] = "abandoned"; _atomic(p, json.dumps(s))
