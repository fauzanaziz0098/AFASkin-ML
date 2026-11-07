"""Memuat dan menjalankan dua model CNN (tipe kulit & kondisi kulit)."""
from pathlib import Path

import numpy as np
import keras
import tensorflow as tf


@keras.saving.register_keras_serializable(package="afaskin")
class CaffePreprocess(keras.layers.Layer):
    """Preprocessing ResNet50 (mode caffe): RGB→BGR lalu dikurangi rata-rata ImageNet.
    Harus sama persis dengan layer di notebook 03/04 supaya model .keras bisa dimuat."""

    def call(self, x):
        return x[..., ::-1] - tf.constant([103.939, 116.779, 123.68], dtype=x.dtype)


class Models:
    def __init__(self, model_dir: Path):
        self.skin = keras.models.load_model(model_dir / "skintype.keras", compile=False)
        self.cond = keras.models.load_model(model_dir / "condition.keras", compile=False)
        size = self.skin.input_shape[1]
        self._warmup(self.skin, size); self._warmup(self.cond, self.cond.input_shape[1])

    @staticmethod
    def _warmup(model, size):
        model(np.zeros((1, size, size, 3), "float32"), training=False)

    @staticmethod
    def _to_batch(images):
        return np.stack([np.asarray(im.convert("RGB"), dtype="float32") for im in images])

    def predict_skin(self, face_img) -> np.ndarray:
        """Probabilitas softmax tipe kulit untuk satu crop wajah 224x224."""
        return self.skin(self._to_batch([face_img]), training=False).numpy()[0]

    def predict_tiles(self, tiles, batch=32) -> np.ndarray:
        """Probabilitas softmax kondisi kulit untuk banyak patch kulit 224x224."""
        if not tiles:
            return np.zeros((0, self.cond.output_shape[-1]), "float32")
        out = [self.cond(self._to_batch(tiles[i:i + batch]), training=False).numpy()
               for i in range(0, len(tiles), batch)]
        return np.concatenate(out)
