"""Dataset scan, validation (corrupt/duplicate/near-duplicate), stratified split, preprocessing. TF-free."""
import hashlib, io, json
from pathlib import Path
import numpy as np, pandas as pd, cv2
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
import config as C

def _norm(name):
    n = name.lower().replace("_", "").replace(" ", "").replace("-", "")
    return {"notumor": "notumor", "no": "notumor"}.get(n, n)

def download():
    import kagglehub  # uses ~/.kaggle credentials or KAGGLE_USERNAME/KAGGLE_KEY env vars
    return Path(kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset"))

def find_root():
    if any(C.RAW.rglob("*.jpg")) or any(C.RAW.rglob("*.png")): return C.RAW
    return None

def scan(root):
    root = Path(root)   # sorted by relative path => identical duplicate removal + split on Colab, Windows and Linux
    rows = [(str(p), _norm(p.parent.name)) for p in sorted(root.rglob("*"), key=lambda q: q.relative_to(root).as_posix()) if p.suffix.lower() in C.EXTS]
    df = pd.DataFrame(rows, columns=["path", "label"])
    return df[df.label.isin(C.CLASSES)].reset_index(drop=True)

def dhash(img_gray, size=8):
    r = cv2.resize(img_gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    return "".join("1" if v else "0" for v in (r[:, 1:] > r[:, :-1]).flatten())

def inspect_file(path):
    try:
        with Image.open(path) as im: im.verify()
        with Image.open(path) as im:
            w, h = im.size; g = np.array(im.convert("L"))
        return dict(ok=True, md5=hashlib.md5(Path(path).read_bytes()).hexdigest(), phash=dhash(g), w=w, h=h)
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return dict(ok=False, md5=None, phash=None, w=0, h=0)

def validate(df):
    info = pd.DataFrame([inspect_file(p) for p in df.path])
    out = pd.concat([df, info], axis=1)
    good = out[out.ok]
    out["dup_exact"] = out.ok & out.md5.duplicated(keep="first")
    out["dup_near"] = out.ok & ~out.dup_exact & out.phash.duplicated(keep="first")  # identical 64-bit dHash
    counts = out.label.value_counts().to_dict()
    report = dict(total=len(out), corrupted=int((~out.ok).sum()), exact_duplicates=int(out.dup_exact.sum()),
        near_duplicates=int(out.dup_near.sum()), class_counts=counts,
        imbalance_ratio=round(max(counts.values()) / max(min(counts.values()), 1), 2) if counts else None,
        dims=good.assign(d=good.w.astype(str) + "x" + good.h.astype(str)).d.value_counts().head(10).to_dict(),
        note="No patient IDs available: patient-level separation cannot be guaranteed.")
    return out, report

def split(valid_df, seed=C.SEED):
    """Drops corrupted + exact/near duplicates (kept first copy), then stratified 70/15/15."""
    d = valid_df[valid_df.ok & ~valid_df.dup_exact & ~valid_df.dup_near].reset_index(drop=True)
    tr, tmp = train_test_split(d, test_size=0.30, stratify=d.label, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=tmp.label, random_state=seed)
    return tr.assign(split="train"), va.assign(split="val"), te.assign(split="test")

def build_and_save(root):
    df, rep = validate(scan(root))
    tr, va, te = split(df)
    sp = pd.concat([tr, va, te]); sp.to_csv(C.DATA/"split.csv", index=False)
    rep["split_counts"] = sp.split.value_counts().to_dict()
    (C.DATA/"quality_report.json").write_text(json.dumps(rep, indent=2)); return sp, rep

# ---- preprocessing (identical for training and inference). Output: float32 0..255 RGB 224x224 ----
def load_image(src):
    if isinstance(src, (bytes, bytearray)): src = io.BytesIO(src)
    with Image.open(src) as im:
        im = im.convert("RGB").resize((C.IMG, C.IMG), Image.BILINEAR)
        return np.asarray(im, dtype=np.float32)

def validate_upload(name, data: bytes):
    if Path(name).suffix.lower() not in C.EXTS: raise ValueError("Only JPG, JPEG, PNG allowed")
    if len(data) > C.MAX_UPLOAD_MB * 1024 * 1024: raise ValueError(f"File exceeds {C.MAX_UPLOAD_MB} MB")
    try:
        with Image.open(io.BytesIO(data)) as im: im.verify()
        with Image.open(io.BytesIO(data)) as im: return im.size
    except Exception as e: raise ValueError(f"Invalid or corrupted image: {e}")
