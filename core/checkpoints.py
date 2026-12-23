import json
from pathlib import Path
import config as C
def list_all():
    rows = []
    for sp in sorted(C.MODELS.glob("*/state.json")):
        try: s = json.loads(sp.read_text())
        except ValueError: continue
        cps = [c for c in s.get("checkpoints", []) if (sp.parent / c["file"]).exists()]
        if not cps: continue
        best = max((c for c in cps if c["kind"] == "best"), key=lambda c: c["val_accuracy"], default=None); latest = max(cps, key=lambda c: c["time"])
        for c in cps:
            f = sp.parent / c["file"]; rows.append(dict(session=s["version"], model=s["config"].get("arch", "?"), file=c["file"], kind=c["kind"], stage=c["stage"], epoch=c["epoch"], val_accuracy=round(c["val_accuracy"], 4),
                val_loss=round(c["val_loss"], 4), time=c["time"], size_mb=round(f.stat().st_size / 1e6, 2), is_best=c is best, is_latest=c is latest, path=str(f)))
    return rows
def validate(path):
    from tensorflow import keras
    try: m = keras.models.load_model(path, compile=False)
    except Exception as e: raise ValueError(f"Corrupted or unreadable checkpoint: {e}")
    if tuple(m.input_shape[1:]) != (C.IMG, C.IMG, 3) or m.output_shape[-1] != len(C.CLASSES): raise ValueError("Incompatible checkpoint (needs 224×224×3 input and 4 classes)")
    return m
def delete(row):
    if row["is_best"]: raise PermissionError("The best checkpoint is protected and cannot be deleted.")
    Path(row["path"]).unlink()
