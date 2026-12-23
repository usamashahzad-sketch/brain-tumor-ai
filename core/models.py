"""Custom CNN (primary) + EfficientNetB0 (two-stage transfer learning). Flat functional graphs so Grad-CAM finds the last conv layer."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as L
import config as C
OPT = {"adam": lambda lr: keras.optimizers.Adam(lr), "adamw": lambda lr: keras.optimizers.AdamW(lr), "sgd": lambda lr: keras.optimizers.SGD(lr, momentum=.9)}
def compile_(m, lr, optimizer="adam"):
    m.compile(OPT[optimizer](lr), "sparse_categorical_crossentropy", metrics=["accuracy"]); return m
def custom_cnn(lr=1e-3, dropout=.25, filters=32, optimizer="adam", **_):
    i = keras.Input((C.IMG, C.IMG, 3)); x = L.Rescaling(1 / 255.)(i)
    for f in (filters, filters * 2, filters * 4, filters * 8):
        for _n in range(2): x = L.Conv2D(f, 3, padding="same")(x); x = L.BatchNormalization()(x); x = L.ReLU()(x)
        x = L.MaxPooling2D()(x); x = L.Dropout(dropout)(x)
    x = L.GlobalAveragePooling2D()(x); x = L.Dense(128, activation="relu")(x); x = L.Dropout(min(.6, dropout * 2))(x)
    return compile_(keras.Model(i, L.Dense(len(C.CLASSES), activation="softmax")(x), name="custom_cnn"), lr, optimizer)
def efficientnet(lr=1e-3, weights="imagenet", dropout=.3, optimizer="adam", **_):
    base = keras.applications.EfficientNetB0(include_top=False, weights=weights, input_shape=(C.IMG, C.IMG, 3))  # expects 0..255
    base.trainable = False                                                                                           # stage 1: frozen base
    x = L.GlobalAveragePooling2D()(base.output); x = L.Dropout(dropout)(x)
    return compile_(keras.Model(base.input, L.Dense(len(C.CLASSES), activation="softmax")(x), name="efficientnetb0"), lr, optimizer)
def set_finetune(m, n_layers, lr, optimizer="adam"):
    """Stage 2: unfreeze the last n layers except BatchNorm (kept frozen for stable statistics), recompile with a lower LR."""
    for l in m.layers[-n_layers:]:
        if not isinstance(l, L.BatchNormalization): l.trainable = True
    return compile_(m, lr, optimizer)
BUILDERS = {"custom_cnn": custom_cnn, "efficientnetb0": efficientnet}
def gpu_info(): return [g.name for g in tf.config.list_physical_devices("GPU")] or ["CPU only"]
