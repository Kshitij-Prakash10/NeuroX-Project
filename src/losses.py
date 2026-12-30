"""Losses, class weights, schedules and epoch-level macro F1 checkpointing."""
import keras
import numpy as np
from keras import ops

from src.data import CLASSES
from src.metrics import macro_f1


def make_loss(name="ce", label_smoothing=0.0):
    """`ce`, `focal1` or `focal2` (focal loss with gamma 1 or 2)."""
    if name == "ce":
        return keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
    gamma = float(name.removeprefix("focal"))

    def focal(y, p):
        y = y * (1 - label_smoothing) + label_smoothing / len(CLASSES)
        p = ops.clip(p, 1e-7, 1)
        return ops.sum(-y * (1 - p) ** gamma * ops.log(p), axis=-1)

    return focal


def class_weights(y, power):
    """Inverse class frequency to a power: 0 none, 0.5 square root, 1 full."""
    n = np.bincount(y, minlength=len(CLASSES)).astype(float)
    w = (n.sum() / n) ** power
    return dict(enumerate(w / np.average(w, weights=n)))  # mean weight is 1


@keras.saving.register_keras_serializable()
class WarmupCosine(keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, peak, steps, warmup=0.1):
        self.peak, self.steps, self.warmup = peak, steps, warmup

    def __call__(self, step):
        t = ops.cast(step, "float32") / self.steps
        up = t / max(self.warmup, 1e-6)
        down = 0.5 * (1 + ops.cos(np.pi * ops.clip((t - self.warmup) / (1 - self.warmup), 0, 1)))
        return self.peak * ops.where(t < self.warmup, up, down)

    def get_config(self):
        return {"peak": self.peak, "steps": self.steps, "warmup": self.warmup}


class MacroF1Checkpoint(keras.callbacks.Callback):
    """Macro F1 over a whole inner validation set; optionally restores the best epoch.

    Only for inner validation data, never for a fold or split being scored.
    """

    def __init__(self, X, y, patience=None, restore=True):
        super().__init__()
        self.X, self.y, self.patience, self.restore = X, y, patience, restore
        self.scores, self.best = [], None

    def on_epoch_end(self, epoch, logs=None):
        pred = self.model.predict(self.X, batch_size=64, verbose=0).argmax(1)
        self.scores.append(macro_f1(self.y, pred))
        if self.scores[-1] >= max(self.scores):
            self.best = self.model.get_weights()
        elif self.patience and epoch - int(np.argmax(self.scores)) >= self.patience:
            self.model.stop_training = True

    def on_train_end(self, logs=None):
        if self.restore and self.best is not None:
            self.model.set_weights(self.best)
