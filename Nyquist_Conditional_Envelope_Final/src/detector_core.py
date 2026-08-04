from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score


EPSILON = 0.1


def robust(values):
    center = np.median(values)
    scale = 1.4826 * np.median(np.abs(values - center))
    return float(center), max(float(scale), 1e-6)


def robust_matrix(values, floor=1e-6):
    center = np.median(values, axis=0)
    scale = 1.4826 * np.median(np.abs(values - center[None]), axis=0)
    return center, np.maximum(scale, floor)


def z(values, projection):
    return np.clip((values - projection["center"]) / projection["scale"], -8, 8)


def fit_projection(original, views, sources, roles, protocol):
    reference = roles == "reference_fit"
    center, scale = robust_matrix(original[reference])
    rows = []
    for factor_index in range(1, 4):
        for source in np.unique(sources):
            take = sources == source
            rows.append(np.median((views[take, factor_index] - original[take]) / scale, axis=0))
    effects = np.stack(rows)
    signs = np.sign(effects)
    consistent = np.all(signs == signs[:1], axis=0) & (signs[0] != 0)
    minimum = np.min(np.abs(effects), axis=0)
    source_medians = np.stack([
        np.median(original[reference & (sources == source)], axis=0)
        for source in np.unique(sources)
    ])
    source_shift = np.max(np.abs((source_medians - center) / scale), axis=0)
    cfg = protocol["surrogate_projection"]
    selected = (consistent & (minimum >= cfg["minimum_stable_effect"]) &
                (source_shift <= cfg["maximum_real_source_shift"]))
    weight = np.zeros(original.shape[1])
    weight[selected] = signs[0, selected] * np.minimum(minimum[selected], 1)
    weight /= np.abs(weight).sum()
    raw = z(original, {"center": center, "scale": scale}) @ weight
    score_center, score_scale = robust(raw[reference])
    return {"center": center, "scale": scale, "selected": selected,
            "weight": weight, "score_center": score_center,
            "score_scale": score_scale, "minimum_effect": minimum,
            "source_shift": source_shift}


def rows_by_path(paths, source_paths, values):
    index = {str(path).lower(): i for i, path in enumerate(source_paths)}
    return values[[index[str(path).lower()] for path in paths]]


def balanced_weight(projection, split=45):
    weight = projection["weight"].copy()
    for section in (slice(0, split), slice(split, None)):
        mass = np.abs(weight[section]).sum()
        if mass > 0:
            weight[section] *= 0.5 / mass
    projection["weight"] = weight


def response_shape(responses):
    denominator = np.maximum(np.linalg.norm(responses[2], axis=1, keepdims=True), 0.5)
    return np.concatenate([responses[factor] / denominator for factor in (2, 3, 4)], axis=1)


def curve_coordinates(delta2, delta3, delta4):
    denominator = np.maximum(np.abs(delta2), EPSILON)
    increment = -(delta3 - delta2) / denominator
    midpoint = -(delta3 - 0.5 * (delta2 + delta4)) / denominator
    return increment, midpoint


def source_balanced_kmeans(values, sources, clusters, seed, iterations=50):
    rng = np.random.default_rng(seed)
    centers = values[rng.choice(len(values), clusters, replace=False)].copy()
    labels = np.zeros(len(values), dtype=np.int64)
    for iteration in range(iterations):
        previous = labels.copy()
        for source in np.unique(sources):
            indices = np.flatnonzero(sources == source)
            if len(indices) % clusters:
                raise ValueError("each source count must be divisible by cluster count")
            slots = np.repeat(np.arange(clusters), len(indices) // clusters)
            distances = np.sum((values[indices, None] - centers[None]) ** 2, axis=2)
            rows, columns = linear_sum_assignment(distances[:, slots])
            labels[indices[rows]] = slots[columns]
        centers = np.stack([values[labels == k].mean(axis=0) for k in range(clusters)])
        if iteration and np.array_equal(previous, labels):
            break
    return labels, centers


class BalancedCurveRouter:
    def fit(self, original, responses, sources, selected, global_sign, seed,
            clusters=16, rank=3, expert_shrinkage=1.0, routing_responses=None):
        self.clusters, self.selected = clusters, selected
        shapes = response_shape(responses if routing_responses is None else routing_responses)
        self.pca = PCA(rank, whiten=True, random_state=seed).fit(shapes)
        embedded = self.pca.transform(shapes)
        labels, self.centers = source_balanced_kmeans(embedded, sources, clusters, seed)
        mean_response = np.mean(np.stack([responses[f] for f in (2, 3, 4)]), axis=0)
        global_effect = np.median(mean_response, axis=0)
        global_effect = global_sign * np.maximum(global_sign * global_effect, 0.0)
        global_weight = LedoitWolf().fit(original[:, selected]).precision_ @ global_effect
        self.experts = []
        for cluster in range(clusters):
            take = labels == cluster
            effect = np.median(mean_response[take], axis=0)
            effect = global_sign * np.maximum(global_sign * effect, 0.0)
            local_weight = LedoitWolf().fit(original[take][:, selected]).precision_ @ effect
            weight = (1 - expert_shrinkage) * global_weight + expert_shrinkage * local_weight
            center, scale = robust(original[take][:, selected] @ weight)
            self.experts.append((weight / scale, center / scale))
        nearest = np.min(np.sum((embedded[:, None] - self.centers[None]) ** 2, axis=2), axis=1)
        self.temperature = max(float(np.median(nearest)), 1e-3)
        return self

    def score(self, original, responses, routing_responses=None):
        shapes = response_shape(responses if routing_responses is None else routing_responses)
        embedded = self.pca.transform(shapes)
        distances = np.sum((embedded[:, None] - self.centers[None]) ** 2, axis=2)
        probabilities = np.exp(np.clip(-distances / (2 * self.temperature), -40, 0))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        expert_scores = np.stack([
            original[:, self.selected] @ weight - center
            for weight, center in self.experts
        ], axis=1)
        return np.sum(probabilities * expert_scores, axis=1)


def metrics(frame: pd.DataFrame, score):
    y = frame.label.astype(str).str.lower().isin(("fake", "1", "ai")).astype(int).to_numpy()
    result = {"auroc": float(roc_auc_score(y, score)),
              "ap": float(average_precision_score(y, score))}
    if "generator" in frame:
        by_generator = {}
        for generator in sorted(frame.loc[y == 1, "generator"].astype(str).unique()):
            take = (y == 0) | ((y == 1) & frame.generator.astype(str).eq(generator).to_numpy())
            by_generator[generator] = float(roc_auc_score(y[take], score[take]))
        if by_generator:
            result["macro_auroc"] = float(np.mean(list(by_generator.values())))
            result["minimum_generator_auroc"] = float(np.min(list(by_generator.values())))
            result["by_generator"] = by_generator
    return result
