import json, sqlite3, csv, io
from datetime import datetime
import config as C
SCHEMA = """CREATE TABLE IF NOT EXISTS predictions(id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT, predicted TEXT,
probabilities TEXT, confidence REAL, model_version TEXT, timestamp TEXT, image BLOB)"""
def conn(path=None):
    c = sqlite3.connect(str(path or C.DB)); c.row_factory = sqlite3.Row; c.execute(SCHEMA); return c
def add(filename, predicted, probs: dict, conf, version, image=None, path=None):
    with conn(path) as c:
        return c.execute("INSERT INTO predictions(filename,predicted,probabilities,confidence,model_version,timestamp,image) VALUES(?,?,?,?,?,?,?)",
            (filename, predicted, json.dumps(probs), float(conf), version, datetime.now().isoformat(timespec="seconds"), image)).lastrowid
def search(q="", cat=None, path=None):
    sql, a = "SELECT id,filename,predicted,probabilities,confidence,model_version,timestamp FROM predictions WHERE filename LIKE ?", [f"%{q}%"]
    if cat and cat != "All": sql += " AND predicted=?"; a.append(cat)
    with conn(path) as c: return [dict(r) for r in c.execute(sql + " ORDER BY id DESC", a)]
def get(i, path=None):
    with conn(path) as c: r = c.execute("SELECT * FROM predictions WHERE id=?", (i,)).fetchone(); return dict(r) if r else None
def delete(i, path=None):
    with conn(path) as c: return c.execute("DELETE FROM predictions WHERE id=?", (i,)).rowcount
def to_csv(rows):
    if not rows: return ""
    b = io.StringIO(); w = csv.DictWriter(b, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows); return b.getvalue()
