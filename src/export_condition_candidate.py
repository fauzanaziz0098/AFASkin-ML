"""Export the validation-selected condition ensemble as an opt-in Flutter model."""

import json

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from evaluate_classifier_upgrade import CONDITION, OUT, ROOT, SEED_HEADS
from export_tflite import OUT as ASSETS, tflite_predict
from train_condition_v3 import CaffePreprocess


MODEL_ID = "ResNet50Ensemble"
MODEL_FILE = "condition_resnet50_ensemble.tflite"


class L2Norm(keras.layers.Layer):
    def call(self, inputs):
        return inputs / (tf.norm(inputs, axis=-1, keepdims=True) + 1e-6)


def load_backbone():
    deployed = keras.models.load_model(
        CONDITION / "condition_resnet50_v31.keras",
        custom_objects={
            "L2Norm": L2Norm, "afaskin>L2Norm": L2Norm,
            "CaffePreprocess": CaffePreprocess,
        },
        compile=False,
    )
    return keras.Model(deployed.input, deployed.get_layer("gap").output)


def ensemble(features, dense, seed_heads):
    branches = [
        keras.Model(head.inputs[0], head.outputs[0], name=f"condition_head_{index}")(features, training=False)
        for index, head in enumerate([dense, *seed_heads])
    ]
    average = keras.layers.Average()(branches[1:])
    return keras.layers.Average()([branches[0], average])


def test_patches():
    data = ROOT / "data" / "processed" / "condition_v3"
    manifest = pd.read_csv(data / "condition_manifest.csv")
    test = manifest.loc[manifest.split.eq("test")].reset_index(drop=True)
    cached = pd.read_csv(CONDITION / "features" / "meta_test.csv")
    pd.testing.assert_series_equal(test.source_id, cached.source_id)
    indices = test.groupby("label").sample(n=6, random_state=42).index.to_numpy()
    images = [
        keras.utils.img_to_array(keras.utils.load_img(
            data / filename.replace("\\", "/"), target_size=(224, 224),
        ))
        for filename in test.loc[indices, "file"]
    ]
    features = np.load(CONDITION / "features" / "gap_test.npy", mmap_mode="r")[indices]
    return np.asarray(images), features


def main():
    report = json.loads((OUT / "condition.json").read_text(encoding="utf-8"))
    if report["selected"] != "dense_seed_ensemble":
        raise ValueError("This export requires the validation-selected dense_seed_ensemble.")
    backbone = load_backbone()
    dense = keras.models.load_model(OUT / "condition_dense.keras", compile=False)
    paths = sorted(SEED_HEADS.glob("kondisi_head_s[0-9].keras"))
    if not paths:
        raise FileNotFoundError("No seed checkpoints for the condition ensemble.")
    seed_heads = [keras.models.load_model(path, compile=False) for path in paths]
    normalized = L2Norm(name="candidate_normalization")(backbone.output)
    candidate = keras.Model(backbone.input, ensemble(normalized, dense, seed_heads))

    images, cached_features = test_patches()
    normalized_cache = cached_features / (np.linalg.norm(cached_features, axis=1, keepdims=True) + 1e-6)
    reference = .5 * dense(normalized_cache, training=False).numpy()
    reference += .5 * np.mean([head(normalized_cache, training=False).numpy() for head in seed_heads], axis=0)
    keras_probs = candidate.predict(images, batch_size=8, verbose=0)
    np.testing.assert_allclose(keras_probs, reference, atol=.002)

    converter = tf.lite.TFLiteConverter.from_keras_model(candidate)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    work = OUT / MODEL_FILE
    work.write_bytes(converter.convert())
    lite_probs = tflite_predict(work, images)
    if lite_probs.shape != reference.shape or not np.isfinite(lite_probs).all():
        raise ValueError("Unexpected TFLite output shape or non-finite probabilities.")
    # The fp16 converter rounds the reciprocal used by the five-head average.
    np.testing.assert_allclose(lite_probs.sum(axis=1), 1., atol=2e-4)
    np.testing.assert_allclose(lite_probs, keras_probs, atol=.025)
    agreement = float(np.mean(lite_probs.argmax(axis=1) == keras_probs.argmax(axis=1)))
    if agreement < .95:
        raise ValueError(f"TFLite top-class agreement too low: {agreement:.1%}")

    config_path = ASSETS / "ml_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    models = config["condition"]["models"]
    reference_fusion = models["ResNet50"]
    models[MODEL_ID] = {
        "model": MODEL_FILE,
        "T": report["results"]["dense_seed_ensemble"]["temperature"],
        **{key: reference_fusion[key] for key in ("alpha", "rule", "T_fusion")},
        "_catatan": "Eksperimen per patch. Kalibrasi presence per wajah belum divalidasi untuk model ini.",
    }
    staged_config = OUT / "ml_config_candidate.json"
    staged_config.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (ASSETS / MODEL_FILE).write_bytes(work.read_bytes())
    config_path.write_bytes(staged_config.read_bytes())
    verification = {
        "samples": len(images), "top_class_agreement": agreement,
        "max_probability_difference": float(np.max(np.abs(lite_probs - keras_probs))),
        "model_size_bytes": work.stat().st_size,
    }
    (OUT / "tflite_verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
