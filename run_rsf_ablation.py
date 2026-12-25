"""Four-fold ablation. Importance is the held-out drop in Uno concordance."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sksurv.nonparametric import CensoringDistributionEstimator
from threadpoolctl import threadpool_limits

from run_mros_rsf import CACHE, ROOT, CONT, CAT, FLAGS, cohort, transform, evaluate

DEST = ROOT / "rsf_ablation"
QCT = ["QSVTTBMD", "QSVMIBMD", "QSVSIL1", "QSVSIL2"]
MODELS = ["clinical", "image", "qct", "clinical+qct", "clinical+image"]
REPEATS = 20


def importance(model, frame, train_y, test_y, reference, uno):
    # Score just the final survival probability for each leaf. Check against
    # the public full-curve prediction before running the permutations.
    def predict(x):
        total = np.zeros(len(x))
        for tree in model.estimators_:
            leaves = tree.tree_.apply(x)
            total += tree.tree_.value[leaves, -1, 1]
        return 1 - total / len(model.estimators_)

    x = np.ascontiguousarray(frame, dtype=np.float32)
    np.testing.assert_allclose(predict(x), reference, atol=1e-10)
    event, time = test_y["event"], test_y["time"]
    weights = CensoringDistributionEstimator().fit(train_y).predict_ipcw(test_y) ** 2
    # Comparable pairs include censored observations tied with an event.
    left, right = np.where(event[:, None] & ((time[:, None] < time) |
                            ((time[:, None] == time) & ~event)))
    pair_weights = weights[left]
    def concordance(scores):
        delta = scores[:, left] - scores[:, right]
        points = (delta > 1e-8) + 0.5 * (np.abs(delta) <= 1e-8)
        return points @ pair_weights / pair_weights.sum()

    np.testing.assert_allclose(concordance(reference[None]), uno)
    groups = {}
    for j, name in enumerate(frame.columns):
        groups.setdefault(name.removesuffix("_missing"), []).append(j)
    for name, prefix in [("Clinical block", CONT + CAT), ("QCT block", QCT),
                         ("Image block", ["layer"]), *[(f"Layer {i}", [f"layer{i}"]) for i in range(1,5)]]:
        cols = [j for j, col in enumerate(frame.columns) if col.startswith(tuple(prefix))]
        if cols:
            groups[name] = cols
    rng = np.random.default_rng(42)
    orders = np.stack([rng.permutation(len(x)) for _ in range(REPEATS)])
    for name, cols in groups.items():
        permuted = np.tile(x, (REPEATS, 1))
        permuted[:, cols] = x[orders.ravel()][:, cols]
        scores = predict(permuted).reshape(REPEATS, len(x))
        yield dict(feature=name, drop=float(uno - concordance(scores).mean()))


def main():
    people, y, blocks = cohort()
    rows = pd.read_csv(json.loads((CACHE / "extraction_config.json").read_text())["labels"], sep=";")
    grouped = rows.groupby("SubjectID")[QCT]
    assert (grouped.nunique(dropna=False) <= 1).all().all()
    qct = grouped.first().loc[people.index]
    folds = people.Dataset.to_numpy()
    DEST.mkdir(exist_ok=True)
    def run_fold(fold):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        _, design = transform(people, blocks, train)
        names = CONT + CAT + [k + "_missing" for k in FLAGS]
        pcs = [f"{layer}_PC{k}" for layer in blocks for k in range(1, 5)]
        frame = pd.DataFrame(design(np.arange(len(y)), 4), columns=names + pcs, index=people.index)
        parts = {"clinical": frame[names], "image": frame[pcs],
                 "qct": pd.concat([qct.fillna(qct.iloc[train].median()), qct.isna().astype(float).add_suffix("_missing")], axis=1)}
        metrics, drops, predictions = [], [], []
        for method in MODELS:
            features = pd.concat([parts[key] for key in method.split("+")], axis=1)
            matrix = features.to_numpy()
            model, risk, scores = evaluate(y, train, test, lambda idx, k: matrix[idx],
                                           4 if "image" in method else 0, 1000, 12)
            metrics.append(dict(model=method, fold=fold, n=len(test), events=y[test]["event"].sum(), **scores))
            predictions.append(pd.DataFrame(dict(SubjectID=people.index[test], fold=fold, model=method, risk=risk)))
            for row in importance(model, features.iloc[test], y[train], y[test], risk, scores["uno_c"]):
                drops.append(dict(model=method, fold=fold, **row))
            print(fold, method, round(scores["uno_c"], 4), flush=True)
        return metrics, drops, predictions

    with ThreadPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(run_fold, range(4)))
    metrics, drops, predictions = ([item for fold in group for item in fold] for group in zip(*runs))
    scores = pd.DataFrame(metrics)
    predictions = pd.concat(predictions)
    assert len(predictions) == len(people)*5 and not predictions.duplicated(["SubjectID","model"]).any()
    scores.to_csv(DEST / "metrics.csv", index=False)
    predictions.to_csv(DEST / "predictions.csv", index=False)
    summary = scores.groupby("model")[["auroc","uno_c","harrell_c"]].agg(["mean","std"])
    print(summary)
    summary.to_csv(DEST / "summary.csv")
    drops = pd.DataFrame(drops)
    drops.to_csv(DEST / "importance_by_fold.csv", index=False)
    matrix = drops.pivot_table(index="feature",columns="model",values="drop")[MODELS]
    print(matrix.round(4))
    matrix.to_csv(DEST / "importance_matrix.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
