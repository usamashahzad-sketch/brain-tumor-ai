from pathlib import Path
ROOT = Path(__file__).parent
DATA, RAW, MODELS, REPORTS, LOGS = ROOT/"data", ROOT/"data"/"raw", ROOT/"models", ROOT/"reports", ROOT/"logs"
DB = ROOT/"database"/"predictions.db"
CLASSES = ["glioma", "meningioma", "pituitary", "notumor"]
LABELS = {"glioma": "Glioma", "meningioma": "Meningioma", "pituitary": "Pituitary", "notumor": "No Tumor"}
IMG, SEED, MAX_UPLOAD_MB, EXTS = 224, 42, 10, {".jpg", ".jpeg", ".png"}
CONF_HIGH, CONF_MED = 0.90, 0.70   # configurable confidence bands (softmax, NOT calibrated)
for p in (RAW, MODELS, REPORTS, LOGS, DB.parent): p.mkdir(parents=True, exist_ok=True)
