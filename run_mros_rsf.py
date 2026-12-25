"""Nested participant-level MrOS validation using frozen CT features and seven baseline predictors."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored, concordance_index_ipcw, cumulative_dynamic_auc
from sksurv.util import Surv
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent / "survival_outputs"
CACHE = ROOT / "extracted_features"
OUT = ROOT / "rsf_10y"
CONT = ["GIAGE1", "HWHTLOSS", "HWBMI", "GSGRPMAX", "NFCHAIR10"]
CAT = ["XMMAXSQ", "FFNT502"]
FLAGS = ["XMMAXSQ", "GSGRPMAX", "NFCHAIR10"]
GRID = (2, 4, 8, 16, 32, 64)
HORIZON = 3653


def cohort(cache=CACHE):
    labels = json.loads((cache / "extraction_config.json").read_text())["labels"]
    rows = pd.read_csv(labels, sep=";")
    metadata = pd.read_csv(cache / "metadata.csv")
    if not metadata[["SubjectID", "Vertebra", "Filename"]].equals(rows[["SubjectID", "Vertebra", "Filename"]]):
        raise ValueError("Cache and CSV alignment failed")
    fields = CONT + CAT + ["Dataset", "IF10SQ1", "TimeToFrax", "HasFracture"]
    groups = rows.groupby("SubjectID", sort=True)
    if (groups[fields].nunique(dropna=False) > 1).any().any():
        raise ValueError("Conflicting subject records")
    people = groups[fields].first()
    if people[fields[-4:]].isna().any().any():
        raise ValueError("Missing survival or fold data")
    blocks = {}
    for layer in range(1, 5):
        name = f"layer{layer}"
        matrix = np.load(cache / f"{name}.npy")
        blocks[name] = pd.DataFrame(matrix).groupby(rows.SubjectID).mean().loc[people.index]
    # Keep the SQ1 flag authoritative, including the nonqualifying day-1035 record.
    people = people.loc[people.TimeToFrax > 0].copy()
    time = people.TimeToFrax.clip(upper=HORIZON).to_numpy()
    event = people.IF10SQ1.astype(bool).to_numpy()
    if (time[event] >= HORIZON).any() or (time != np.floor(time)).any():
        raise ValueError("Revisit integer-day evaluation boundary for changed outcomes")
    return people, Surv.from_arrays(event, time), {k: v.loc[people.index].to_numpy() for k,v in blocks.items()}


def transform(people, blocks, train):
    fitted = {}
    clinical = []
    for cols, strategy in [(CONT, "median"), (CAT, "most_frequent")]:
        imputer = SimpleImputer(strategy=strategy).fit(people.iloc[train][cols])
        fitted[strategy] = imputer
        clinical.append(imputer.transform(people[cols]))
    clinical.append(people[FLAGS].isna().to_numpy(dtype=float))
    clinical = np.column_stack(clinical)
    images = []
    for key, matrix in blocks.items():
        pipeline = make_pipeline(StandardScaler(), PCA(n_components=max(GRID), svd_solver="randomized",
                                                        random_state=42, whiten=False))
        pipeline.fit(matrix[train])
        fitted[key] = pipeline
        images.append(pipeline.transform(matrix))
    def design(indices, count):
        return np.column_stack([clinical[indices]] + [x[indices, :count] for x in images])
    return fitted, design


def evaluate(y, train, test, design, count, trees, jobs):
    model = RandomSurvivalForest(n_estimators=trees, max_depth=5, min_samples_leaf=20,
                                 min_samples_split=40, max_features="sqrt", random_state=42, n_jobs=jobs)
    model.fit(design(train, count), y[train])
    survival = model.predict_survival_function(design(test, count), return_array=True)
    risk = 1 - survival[:, -1]
    truth = y[test]
    # Integer days: controls observed through day 3653 are eligible. No day-3653 events.
    auc = cumulative_dynamic_auc(y[train], truth, risk, [HORIZON - 0.5])[0][0]
    uno = concordance_index_ipcw(y[train], truth, risk, tau=HORIZON)[0]
    harrell = concordance_index_censored(truth["event"], truth["time"], risk)[0]
    metrics = dict(pcs_per_layer=count, auroc=auc, uno_c=uno, harrell_c=harrell)
    return model, risk, metrics


def main():
    people, y, blocks = cohort()
    folds = people.Dataset.to_numpy()
    OUT.mkdir(exist_ok=True)

    def run_fold(outer):
        results, tuning, predictions = [], [], []
        train = np.flatnonzero(folds != outer)
        test = np.flatnonzero(folds == outer)
        for inner in sorted(set(folds) - {outer}):
            fit = train[folds[train] != inner]
            valid = train[folds[train] == inner]
            _, design = transform(people, blocks, fit)
            scores = joblib.Parallel(n_jobs=6, prefer="threads")(
                joblib.delayed(evaluate)(y, fit, valid, design, k, 200, max(1, k // 4)) for k in GRID)
            for _, _, metrics in scores:
                tuning.append(dict(outer=outer, inner=inner, **metrics))
            del scores
        table = pd.DataFrame(tuning)
        best = int(table[table.outer == outer].groupby("pcs_per_layer").uno_c.mean().idxmax())
        fitted, design = transform(people, blocks, train)
        for method, count in [("fixed16", 4), ("nested", best)]:
            model, risk, metrics = evaluate(y, train, test, design, count, 1000, 24)
            results.append(dict(method=method, fold=outer, subjects=len(test),
                                events=int(y[test]["event"].sum()), **metrics))
            predictions.append(pd.DataFrame(dict(SubjectID=people.index[test], fold=outer,
                               method=method, time=y[test]["time"], event=y[test]["event"], risk=risk)))
            joblib.dump(dict(fitted=fitted, forest=model, pcs_per_layer=count,
                             continuous=CONT, categorical=CAT, missing_flags=FLAGS),
                        OUT / f"{method}_fold{outer}.joblib", compress=1)
            print(results[-1], flush=True)
        return results, tuning, predictions

    with ThreadPoolExecutor(max_workers=4) as executor:
        runs = list(executor.map(run_fold, range(4)))
    results, tuning, predictions = ([item for fold in group for item in fold] for group in zip(*runs))
    scores = pd.DataFrame(results)
    output = pd.concat(predictions)
    assert not output.duplicated(["SubjectID", "method"]).any() and len(output) == 2 * len(people)
    output.to_csv(OUT / "predictions.csv", index=False)
    scores.to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(tuning).to_csv(OUT / "inner_scores.csv", index=False)
    print(scores.groupby("method")[["auroc", "uno_c", "harrell_c"]].agg(["mean", "std"]))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
