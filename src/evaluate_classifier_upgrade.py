"""Train and evaluate candidate classifiers with the existing AFASkin splits.

Run with the local TensorFlow environment. Candidate selection and calibration
use validation data; experimental files live under outputs/arsip/classifier_upgrade/.
"""

import argparse
import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import accuracy_score, f1_score, log_loss


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "outputs" / "arsip"
OUT = ARCHIVE / "classifier_upgrade"
CONDITION = ROOT / "outputs" / "condition_v31"
SEED_HEADS = ARCHIVE / "condition_v31"
SKIN = ROOT / "outputs" / "skintype_v2"
MODELS = ("ResNet50", "MobileNetV2", "CustomCNN")


def metrics(y, p):
    p = np.asarray(p, dtype=np.float64)
    p = p / p.sum(axis=1, keepdims=True)
    prediction = p.argmax(axis=1)
    confidence = p.max(axis=1)
    correct = prediction == y
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = sum(
        abs((correct - confidence)[bins == bin_id].sum())
        for bin_id in range(10)
    ) / len(y)
    confident = confidence > .80
    return {
        "n": len(y),
        "accuracy": float(accuracy_score(y, prediction)),
        "f1_macro": float(f1_score(y, prediction, average="macro")),
        "mean_confidence": float(confidence.mean()),
        "ece_10": float(ece),
        "nll": float(log_loss(y, p, labels=np.arange(p.shape[1]))),
        "coverage_above_80": float(confident.mean()),
        "accuracy_above_80": float(correct[confident].mean()) if confident.any() else None,
    }


def logits(p):
    return np.log(np.clip(p, 1e-8, 1))


def fit_temperature(scores, y):
    def nll(log_t):
        return -log_softmax(scores / np.exp(log_t), axis=1)[np.arange(len(y)), y].mean()

    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def key(y, p):
    prediction = p.argmax(axis=1)
    return min(accuracy_score(y, prediction), f1_score(y, prediction, average="macro"))


def assess(name, valid, test, y_valid, y_test):
    temperature = fit_temperature(logits(valid), y_valid)
    calibrated = softmax(logits(test) / temperature, axis=1)
    result = {
        "candidate": name,
        "validation": metrics(y_valid, valid),
        "test_raw": metrics(y_test, test),
        "temperature": temperature,
        "test_calibrated": metrics(y_test, calibrated),
    }
    print(name, result["test_calibrated"], flush=True)
    return result


def train_head(x_train, y_train, x_valid, y_valid):
    import keras

    keras.utils.set_random_seed(42)
    head = keras.Sequential([
        keras.Input((x_train.shape[1],)),
        keras.layers.GaussianNoise(.005),
        keras.layers.Dense(768, use_bias=False),
        keras.layers.BatchNormalization(),
        keras.layers.Activation("gelu"),
        keras.layers.Dropout(.25),
        keras.layers.Dense(384, activation="gelu"),
        keras.layers.Dropout(.20),
        keras.layers.Dense(10, activation="softmax"),
    ])
    head.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=.001, weight_decay=.0001),
        loss="sparse_categorical_crossentropy",
    )
    class_weight = (len(y_train) / (10 * np.bincount(y_train))) ** .5
    head.fit(
        x_train, y_train, validation_data=(x_valid, y_valid),
        class_weight=dict(enumerate(class_weight)), batch_size=384, epochs=32, verbose=2,
        callbacks=[
            keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(patience=2, factor=.5),
        ],
    )
    head.save(OUT / "condition_dense.keras")
    return head


def condition_experiment():
    import keras

    features = CONDITION / "features"
    y_train, y_valid, y_test = (np.load(features / f"y_{s}.npy") for s in ("train", "valid", "test"))
    groups = [set(pd.read_csv(features / f"meta_{s}.csv").source_id) for s in ("train", "valid", "test")]
    if (groups[0] & groups[1]) or (groups[0] & groups[2]) or (groups[1] & groups[2]):
        raise ValueError("Condition source_id overlap across splits")
    arrays = []
    for split in ("train", "valid", "test"):
        x = np.load(features / f"gap_{split}.npy")
        x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-6
        arrays.append(x)
    x_train, x_valid, x_test = arrays
    baseline = keras.models.load_model(CONDITION / "kondisi_head.keras", compile=False)
    valid_base = baseline.predict(x_valid, batch_size=512, verbose=0)
    test_base = baseline.predict(x_test, batch_size=512, verbose=0)
    np.testing.assert_allclose(test_base, np.load(CONDITION / "probs_test_head.npy"), atol=2e-4)
    head = train_head(x_train, y_train, x_valid, y_valid)
    valid_new = head.predict(x_valid, batch_size=512, verbose=0)
    heads = [keras.models.load_model(p, compile=False) for p in sorted(SEED_HEADS.glob("kondisi_head_s[0-9].keras"))]
    valid_ensemble = np.mean([m.predict(x_valid, batch_size=512, verbose=0) for m in heads], axis=0)
    options = {"baseline": valid_base, "dense": valid_new, "seed_ensemble": valid_ensemble}
    options["dense_seed_ensemble"] = (valid_new + valid_ensemble) / 2
    chosen = max(options, key=lambda name: key(y_valid, options[name]))
    print("Condition selected on validation:", chosen, flush=True)
    test_new = head.predict(x_test, batch_size=512, verbose=0)
    test_ensemble = np.mean([m.predict(x_test, batch_size=512, verbose=0) for m in heads], axis=0)
    test = {"baseline": test_base, "dense": test_new, "seed_ensemble": test_ensemble,
            "dense_seed_ensemble": (test_new + test_ensemble) / 2}
    source = pd.read_csv(features / "meta_test.csv").source.to_numpy()
    result = {}
    for name in dict.fromkeys(("baseline", chosen)):
        row = assess(name, options[name], test[name], y_valid, y_test)
        p = softmax(logits(test[name]) / row["temperature"], axis=1)
        row["test_by_source"] = {str(s): metrics(y_test[source == s], p[source == s]) for s in np.unique(source)}
        result[name] = row
    return chosen, result


def skin_experiment():
    y_valid, y_test = (np.load(SKIN / f"y_{s}.npy") for s in ("val", "test"))
    valid, test = (
        {m: np.load(SKIN / f"probs_{s}_{m}.npy") for m in MODELS} for s in ("val", "test")
    )
    weights = [(a, b, 10 - a - b) for a in range(11) for b in range(11 - a)]
    best = max(weights, key=lambda w: key(y_valid, np.average(list(valid.values()), axis=0, weights=w)))
    valid_candidate = np.average(list(valid.values()), axis=0, weights=best)
    test_candidate = np.average(list(test.values()), axis=0, weights=best)
    return {
        "validation_selected_weights": dict(zip(MODELS, [w / 10 for w in best])),
        "baseline": assess("ResNet50", valid["ResNet50"], test["ResNet50"], y_valid, y_test),
        "candidate": assess("ensemble", valid_candidate, test_candidate, y_valid, y_test),
    }


def simulated_questionnaire(y, config, task, sigma, seeds, questionnaire):
    classes = np.asarray(config["classes"])[y]
    if task == "skin":
        ideals = {
            "Q1": {"dry": 1.5, "normal": 3., "oily": 4.5},
            "Q4": {"dry": 1.5, "normal": 2.5, "oily": 4.5},
            "Q5": {"dry": 4.5, "normal": 1.5, "oily": 1.5},
        }
        required = "Q1"
    else:
        groups = {"Q3": config["acne_group"], "Q6": config["comedo_group"], "Q7": ["Scars"]}
        ideals = {
            q: {c: 4.5 if c in group else 1.5 if c == "Clear" else 2. for c in config["classes"]}
            for q, group in groups.items()
        }
        required = "Q3"

    batches = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        answers = [{} for _ in y]
        for question, values in ideals.items():
            center = [values[c] for c in classes]
            noisy = np.clip(np.round(center + rng.normal(0, sigma, len(y))), 1, 5)
            present = np.ones(len(y), dtype=bool) if question == required else rng.random(len(y)) >= .3
            for answer, value in zip(answers, np.where(present, noisy, np.nan)):
                if np.isfinite(value):
                    answer[question] = int(value)
        batches.append(np.array([questionnaire(answer) for answer in answers]))
    return np.concatenate(batches)


def fusion_experiment():
    fusion = runpy.run_path(str(ROOT / "outputs" / "fusion" / "afaskin_fusion.py"))
    app_path = ROOT / "app" / "flutter" / "afaskin" / "assets" / "ml" / "ml_config.json"
    app = json.loads(app_path.read_text(encoding="utf-8"))
    cond = app["condition"]
    noise_levels = (.5, 1., 1.5, 2., 2.5)
    report = {"evaluation": "Simulated questionnaire from labels; condition evaluated per patch."}
    for task, config, runtime, questionnaire, directory, tag in (
        ("skin", app["skin_type"], app["skin_type"], fusion["q_skin"], SKIN, "ResNet50"),
        ("condition", cond, cond["models"][cond["default_model"]], fusion["q_condition"], CONDITION, "head"),
    ):
        val = "val" if task == "skin" else "valid"
        label_path = directory if task == "skin" else directory / "features"
        y_valid = np.load(label_path / f"y_{val}.npy")
        y_test = np.load(label_path / "y_test.npy")
        p_valid = np.load(directory / f"probs_{val}_{tag}.npy")
        p_test = np.load(directory / f"probs_test_{tag}.npy")
        scenarios = {}
        for sigma in noise_levels:
            splits = {}
            for split, y, p, seeds in (
                ("valid", y_valid, p_valid, range(5)),
                ("test", y_test, p_test, range(100, 105)),
            ):
                q = simulated_questionnaire(y, config, task, sigma, seeds, questionnaire)
                cnn = softmax(logits(np.tile(p, (len(seeds), 1))) / runtime["T"], axis=1)
                splits[split] = (cnn, q, np.tile(y, len(seeds)))
            scenarios[sigma] = splits

        def evaluate_alpha(alpha):
            scores = []
            for splits in scenarios.values():
                cnn, q, labels = splits["valid"]
                scores.append(key(labels, fusion["_fuse"](cnn, q, alpha, runtime["rule"])))
            return np.mean(scores)

        alpha = float(max(np.linspace(0, 1, 21), key=evaluate_alpha))
        validation = []
        for splits in scenarios.values():
            cnn, q, labels = splits["valid"]
            validation.append((logits(fusion["_fuse"](cnn, q, alpha, runtime["rule"])), labels))
        scores, labels = zip(*validation)
        calibrated_t = fit_temperature(np.concatenate(scores), np.concatenate(labels))
        task_result = {
            "current_alpha": runtime["alpha"], "candidate_alpha": alpha,
            "current_temperature": runtime.get("T_fusion", 1.), "candidate_temperature": calibrated_t,
        }
        for sigma, splits in scenarios.items():
            cnn, q, labels = splits["test"]
            current = fusion["_fuse"](cnn, q, runtime["alpha"], runtime["rule"])
            candidate = fusion["_fuse"](cnn, q, alpha, runtime["rule"])
            task_result[str(sigma)] = {
                "current": metrics(labels, softmax(logits(current) / task_result["current_temperature"], axis=1)),
                "candidate": metrics(labels, softmax(logits(candidate) / calibrated_t, axis=1)),
            }
        report[task] = task_result
    (OUT / "fusion_simulation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fusion-only", action="store_true", help="Evaluate fusion without CNN training.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.fusion_only:
        fusion_experiment()
        return
    skin = skin_experiment()
    (OUT / "skin.json").write_text(json.dumps(skin, indent=2), encoding="utf-8")
    chosen, condition = condition_experiment()
    (OUT / "condition.json").write_text(
        json.dumps({"selected": chosen, "results": condition}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
