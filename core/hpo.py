"""Random-search hyperparameter optimisation (validation split only; the test split is never touched). Optuna was not used so the search has no extra dependency."""
import json, math, random, time
from datetime import datetime
import pandas as pd
import config as C
from core import trainer
H = C.MODELS / "_hpo"
def sample(sp, rng):
    return dict(arch=sp["arch"], lr=10 ** rng.uniform(math.log10(sp["lr_min"]), math.log10(sp["lr_max"])), bs=rng.choice(sp["bs"]), optimizer=rng.choice(sp["optimizers"]), dropout=round(rng.uniform(*sp["dropout"]), 2),
                filters=rng.choice(sp["filters"]), epochs=sp["epochs"], finetune=sp["finetune"], ft_layers=rng.choice(sp["ft_layers"]), ft_lr=10 ** rng.uniform(-6, -4), ft_epochs=max(1, sp["epochs"] // 2), patience=3, weights="imagenet")
def search(space, n, cb=None, seed=C.SEED):
    H.mkdir(parents=True, exist_ok=True); rng = random.Random(seed); sid = f"hpo_{datetime.now():%Y%m%d_%H%M%S}"; res = dict(id=sid, space=space, trials=[], best=None)
    for i in range(n):
        cfg = sample(space, rng); t0 = time.time()
        try: _, h = trainer.run(cfg, persist=False); row = dict(trial=i + 1, config=cfg, val_accuracy=max(h["val_accuracy"]), val_loss=min(h["val_loss"]), seconds=round(time.time() - t0, 1))
        except Exception as e: row = dict(trial=i + 1, config=cfg, val_accuracy=0.0, val_loss=None, seconds=round(time.time() - t0, 1), error=str(e)[:200])
        res["trials"].append(row); ok = [t for t in res["trials"] if not t.get("error")]
        res["best"] = max(ok, key=lambda t: t["val_accuracy"])["config"] if ok else None
        (H / f"{sid}.json").write_text(json.dumps(res))
        if cb: cb(i + 1, res["trials"])
    return sid
def list_searches(): return sorted([p.stem for p in H.glob("hpo_*.json")], reverse=True)
def load(sid): return json.loads((H / f"{sid}.json").read_text())
def table(trials):
    return pd.DataFrame([dict(trial=t["trial"], lr=t["config"]["lr"], bs=t["config"]["bs"], optimizer=t["config"]["optimizer"], dropout=t["config"]["dropout"], filters=t["config"]["filters"],
                              ft_layers=t["config"]["ft_layers"], val_accuracy=t["val_accuracy"], val_loss=t["val_loss"], seconds=t["seconds"], error=t.get("error", "")) for t in trials])
