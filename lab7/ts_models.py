"""Архітектури нейромереж, навчання, рекурсивний прогноз, схема мережі."""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def build_lstm(lookback: int) -> models.Model:
    return models.Sequential([
        layers.Input((lookback, 1)),
        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(32),
        layers.Dense(16, activation="relu"),
        layers.Dense(1),
    ], name="LSTM")


def build_cnn(lookback: int) -> models.Model:
    return models.Sequential([
        layers.Input((lookback, 1)),
        layers.Conv1D(32, 3, padding="causal", activation="relu"),
        layers.Conv1D(32, 3, padding="causal", dilation_rate=2, activation="relu"),
        layers.MaxPooling1D(2),
        layers.Flatten(),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(1),
    ], name="CNN1D")


def train(model, data, epochs=200, batch=16, lr=1e-3, huber_delta=0.05):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss=tf.keras.losses.Huber(delta=huber_delta), metrics=["mae"])
    cb = [callbacks.EarlyStopping(patience=25, restore_best_weights=True),
          callbacks.ReduceLROnPlateau(factor=0.5, patience=10, min_lr=1e-5)]
    return model.fit(data["X_tr"], data["y_tr"],
                     validation_data=(data["X_va"], data["y_va"]),
                     epochs=epochs, batch_size=batch, callbacks=cb, verbose=0)


def predict_one_step(model, X):
    return model.predict(X, verbose=0).ravel()


def recursive_forecast(model, history_scaled, lookback, steps):
    """Прогноз на `steps` кроків уперед: кожен прогноз повертається у вікно."""
    window = history_scaled[-lookback:].astype("float32").copy()
    out = []
    for _ in range(steps):
        p = float(model(window.reshape(1, lookback, 1), training=False)[0, 0])
        out.append(p)
        window = np.append(window[1:], p)
    return np.array(out)


def draw_architecture(model, path):
    """Схема мережі (matplotlib, без Graphviz)."""
    boxes = [("Input", f"{model.input_shape[1:]}")]
    for l in model.layers:
        cfg = l.get_config()
        extra = ""
        if "units" in cfg: extra = f"units={cfg['units']}"
        elif "filters" in cfg: extra = f"filters={cfg['filters']}, k={cfg['kernel_size'][0]}"
        elif "rate" in cfg: extra = f"rate={cfg['rate']}"
        boxes.append((f"{l.__class__.__name__} {extra}".strip(), f"{l.output.shape[1:]}"))
    h = 0.9
    fig, ax = plt.subplots(figsize=(5.5, 1.1 * len(boxes)))
    for i, (name, shape) in enumerate(boxes):
        y = (len(boxes) - i) * 1.1
        ax.add_patch(FancyBboxPatch((0.5, y), 4.5, h, boxstyle="round,pad=0.05",
                                    fc="#dbe9f6", ec="#2b5d8a"))
        ax.text(2.75, y + 0.6, name, ha="center", va="center", fontsize=10, weight="bold")
        ax.text(2.75, y + 0.25, f"output: {shape}", ha="center", va="center", fontsize=8)
        if i < len(boxes) - 1:
            ax.annotate("", xy=(2.75, y - 0.15), xytext=(2.75, y),
                        arrowprops=dict(arrowstyle="->", color="#2b5d8a"))
    ax.set_xlim(0, 5.5); ax.set_ylim(0.5, len(boxes) * 1.1 + 1.2); ax.axis("off")
    ax.set_title(f"Архітектура: {model.name} ({model.count_params()} параметрів)")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
