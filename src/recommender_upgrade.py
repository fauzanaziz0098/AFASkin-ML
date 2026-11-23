"""Validation-selected ranking and calibrated proxy relevance for notebook 06."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


def review_quality(reviews, stats, skins, train_ids, product_ids):
    """Predict target-skin preference from reviews by other skin types."""
    reviews = reviews[reviews.skin_type.isin([*skins, "combination"])].copy()
    reviews["five_star"] = reviews.rating.eq(5)
    reviews["low_rating"] = reviews.rating.le(3)
    answer = reviews.is_recommended.astype("string").str.lower().str.split().str[0]
    reviews["recommended"] = answer.map({"yes": 1, "no": 0})
    result = pd.DataFrame(index=product_ids)
    for skin in skins:
        other = reviews[reviews.skin_type.ne(skin)]
        grouped = other.groupby("product_id")
        count = grouped.size().reindex(product_ids, fill_value=0)
        features = {"log_count": np.log1p(count)}
        for column in ("rating", "five_star", "low_rating", "recommended"):
            values = pd.to_numeric(other[column], errors="coerce")
            prior = values[other.product_id.isin(train_ids)].mean()
            if pd.isna(prior):
                continue
            sums = values.groupby(other.product_id).sum().reindex(product_ids, fill_value=0)
            n = values.groupby(other.product_id).count().reindex(product_ids, fill_value=0)
            features[column] = (sums + 10 * prior) / (n + 10)
        matrix = pd.DataFrame(features, index=product_ids)
        enough = stats.loc[train_ids, f"n_{skin}"].ge(10)
        train = enough.index[enough]
        target = stats.loc[train_ids, f"score_{skin}"]
        labels = target.loc[train].ge(target.median())
        fit = LogisticRegression().fit(matrix.loc[train], labels)
        result[skin] = fit.predict_proba(matrix)[:, 1]
    return result


def profile_data(ids, profiles, tag_scores, quality, learned_quality, relevance, score_products):
    outcomes = []
    qual = learned_quality.loc[ids].apply(lambda s: rankdata(s) / len(s))
    for skin, condition, sensitive in profiles:
        arguments = (ids, {skin: 1.0}, {condition: 1.0}, sensitive)
        base, concern, existing_quality, knowledge = score_products(
            *arguments, (.7, .3, 0), tag_scores, quality
        )
        outcomes.append((
            relevance(ids, skin, condition), np.isfinite(base.to_numpy()),
            concern.to_numpy(), existing_quality.to_numpy(), knowledge.to_numpy(),
            qual[skin].to_numpy(), base.to_numpy(),
        ))
    return outcomes


def score_profiles(rows, weights):
    for _, allowed, concern, quality, knowledge, learned, base in rows:
        if weights is None:
            yield base[allowed]
            continue
        a, b, c, mix, geometric = weights
        quality = (1 - mix) * quality + mix * learned
        if geometric:
            score = np.exp(
                a * np.log(np.maximum(concern, 1e-6))
                + b * np.log(np.maximum(quality, 1e-6))
                + c * np.log(np.maximum(knowledge, 1e-6))
            )
        else:
            score = a * concern + b * quality + c * knowledge
        yield score[allowed]


def ranking_features(rows):
    for _, allowed, concern, quality, knowledge, learned, _ in rows:
        yield np.column_stack([
            concern, quality, knowledge, learned, concern * quality, concern * learned,
        ])[allowed]


def fit_ranker(rows):
    x = np.concatenate(list(ranking_features(rows)))
    y = np.concatenate([row[0][row[1]] for row in rows])
    return LogisticRegression().fit(x, y)


def evaluate(rows, scores, calibrator=None, threshold=None):
    precision, ndcg, top_scores, top_labels, all_labels, all_scores = [], [], [], [], [], []
    for row, score in zip(rows, scores):
        relevance, allowed = row[:2]
        labels = relevance[allowed]
        top = np.argsort(-score, kind="stable")[:10]
        if not len(top):
            continue
        precision.append(labels[top].sum() / min(10, len(relevance)))
        if relevance.any() and len(relevance) > 1:
            # Keep the notebook's ideal ranking across the entire test catalog,
            # while blocked products contribute zero gain in the actual list.
            actual = np.sum(labels[top] / np.log2(np.arange(len(top)) + 2))
            ideal_count = min(10, int(relevance.sum()))
            ideal = np.sum(1 / np.log2(np.arange(ideal_count) + 2))
            ndcg.append(actual / ideal)
        top_labels.extend(labels[top])
        top_scores.extend(score[top])
        all_labels.extend(labels)
        all_scores.extend(score)
    result = {"precision_at_10": float(np.mean(precision)), "ndcg_at_10": float(np.mean(ndcg))}
    if threshold is not None:
        top_prob, all_prob = np.asarray(top_scores), np.asarray(all_scores)
        if calibrator is not None:
            top_prob = calibrator.predict_proba(top_prob[:, None])[:, 1]
            all_prob = calibrator.predict_proba(all_prob[:, None])[:, 1]
        result["mean_top10_relevance_probability"] = float(top_prob.mean())
        result["top10_calibration_gap"] = float(abs(top_prob.mean() - np.mean(top_labels)))
        result["accuracy"] = float(accuracy_score(all_labels, all_prob >= threshold))
        result["f1_macro"] = float(f1_score(all_labels, all_prob >= threshold, average="macro"))
    return result


def compare(valid_rows, test_rows):
    """Select weights, relevance calibrator, and binary threshold on validation."""
    candidates = [None]
    for a, b, mix, geometric in product(range(0, 11, 2), range(0, 11, 2), (0, .5, 1), (False, True)):
        if a + b <= 10:
            candidates.append((a / 10, b / 10, (10 - a - b) / 10, mix, geometric))
    validation = {w: evaluate(valid_rows, score_profiles(valid_rows, w)) for w in candidates}
    best = max(validation, key=lambda w: min(validation[w].values()))
    result = {"selected_weights": best, "validation": validation[best]}
    for name, weights in (("baseline", None), ("candidate", best)):
        pairs = list(score_profiles(valid_rows, weights))
        y = np.concatenate([row[0][row[1]] for row in valid_rows])
        x = np.concatenate(pairs)[:, None]
        calibrator = LogisticRegression().fit(x, y)
        probability = calibrator.predict_proba(x)[:, 1]
        threshold = max(
            np.arange(.1, .91, .02),
            key=lambda t: min(accuracy_score(y, probability >= t), f1_score(y, probability >= t, average="macro")),
        )
        result[name] = evaluate(test_rows, score_profiles(test_rows, weights), calibrator, threshold)
    ranker = fit_ranker(valid_rows)
    valid_probability = np.concatenate([
        ranker.predict_proba(x)[:, 1] for x in ranking_features(valid_rows)
    ])
    threshold = max(
        np.arange(.1, .91, .02),
        key=lambda t: min(
            accuracy_score(y, valid_probability >= t),
            f1_score(y, valid_probability >= t, average="macro"),
        ),
    )
    # The ranker's probability comes directly from its logistic link.
    test_probability = [ranker.predict_proba(x)[:, 1] for x in ranking_features(test_rows)]
    result["logistic_ranker"] = evaluate(test_rows, test_probability, threshold=threshold)
    return result
