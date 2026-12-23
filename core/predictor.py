import time, json
import numpy as np, tensorflow as tf, cv2
from tensorflow import keras
import config as C
from core import data
_cache = {}
def list_models():
    out = []
    for p in C.MODELS.glob("*/meta.json"):   # one meta.json per completed training session
        try: out.append(json.loads(p.read_text()))
        except (OSError, ValueError): continue
    return sorted(out, key=lambda m: m["created"], reverse=True)
def load(ver):
    if ver not in _cache:
        f = C.MODELS/ver/"model.keras"
        if not f.exists(): raise FileNotFoundError(f)
        _cache[ver] = keras.models.load_model(f, compile=False)
    return _cache[ver]
def predict(ver, arr):
    m = load(ver); t = time.time(); p = m.predict(arr[None], verbose=0)[0]
    assert abs(p.sum() - 1) < 1e-3
    return dict(probs={c: float(v) for c, v in zip(C.CLASSES, p)}, idx=int(p.argmax()), conf=float(p.max()), ms=(time.time() - t) * 1000)
def conf_band(c): return "High" if c >= C.CONF_HIGH else "Moderate" if c >= C.CONF_MED else "Low"
def conv_layers(ver): return [l.name for l in load(ver).layers if isinstance(l, keras.layers.Conv2D)]
def gradcam(ver, arr, idx=None, layer=None):
    """Approximate model attention (not tumor segmentation)."""
    m = load(ver)
    conv = m.get_layer(layer) if layer else [l for l in m.layers if isinstance(l, keras.layers.Conv2D)][-1]
    gm = keras.Model(m.inputs, [conv.output, m.output])
    with tf.GradientTape() as tape:
        fm, out = gm(arr[None]); idx = int(tf.argmax(out[0])) if idx is None else idx; score = out[:, idx]
    g = tape.gradient(score, fm); w = tf.reduce_mean(g, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(fm[0] * w, axis=-1)).numpy(); cam = cam / (cam.max() + 1e-8)
    cam = cv2.resize(cam, (C.IMG, C.IMG)); heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_INFERNO)[..., ::-1]
    return cam, heat, np.uint8(0.55 * arr + 0.45 * heat)
