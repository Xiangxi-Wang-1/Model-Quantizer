"""Grouped out-of-fold evaluation, then fit first predictor on all observations."""

import argparse
import hashlib
import pickle
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from benchmarks.schema import read_csv
from predictor.baseline import decode_tok_s
from predictor.evaluate import comparison_table, metrics
from predictor.features import CATEGORICAL, NUMERIC, build_features


def make_pipeline():
    numeric = SimpleImputer(strategy="median", keep_empty_features=True)
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return Pipeline(
        [
            (
                "features",
                ColumnTransformer(
                    [("numeric", numeric, NUMERIC), ("category", categorical, CATEGORICAL)]
                ),
            ),
            ("regressor", GradientBoostingRegressor(random_state=595, n_estimators=60)),
        ]
    )


def train(rows):
    models, report = {}, []
    # Task quality is kept separate by task/protocol name; never pool unrelated scores.
    tasks = sorted({r.task_name for r in rows if r.task_score is not None})
    targets = [("gen_tok_s", None), ("peak_mem_gb", None), ("perplexity", None)]
    targets += [("task_score", task) for task in tasks]
    for target, task in targets:
        subset = [
            r
            for r in rows
            if getattr(r, target) is not None and (task is None or r.task_name == task)
        ]
        groups = np.array([r.hardware_name for r in subset])
        if len(set(groups)) < 2:
            continue
        x = build_features(subset)
        y = np.array([getattr(r, target) for r in subset])
        predicted, reference = np.zeros(len(y)), np.zeros(len(y))
        for train_idx, test_idx in LeaveOneGroupOut().split(x, y, groups):
            model = make_pipeline().fit(x.iloc[train_idx], y[train_idx])
            predicted[test_idx] = model.predict(x.iloc[test_idx])
            # No physics quality formula: compare to training-fold mean instead.
            reference[test_idx] = (
                [
                    decode_tok_s(subset[i].mem_bandwidth_gbs, subset[i].file_size_gb)
                    for i in test_idx
                ]
                if target == "gen_tok_s"
                else y[train_idx].mean()
            )
        name = f"{target}:{task}" if task else target
        for method, values in [
            ("gradient_boosting", predicted),
            ("bandwidth" if target == "gen_tok_s" else "fold_mean", reference),
        ]:
            report.append(
                {"target": name, "method": method, "label": "estimated", **metrics(y, values)}
            )
        models[name] = make_pipeline().fit(x, y)
    if not models:
        raise ValueError("Need labeled observations from at least two distinct hardware names")
    speed_rows = [r for r in rows if r.gen_tok_s is not None]
    return {
        "label": "estimated",
        "models": models,
        "validation": report,
        "n_speed_rows": len(speed_rows),
        "n_speed_hardware": len({r.hardware_name for r in speed_rows}),
        "domain": {
            "model_families": sorted({r.model_family for r in speed_rows}),
            "min_bandwidth": min((r.mem_bandwidth_gbs for r in speed_rows), default=0),
            "max_bandwidth": max((r.mem_bandwidth_gbs for r in speed_rows), default=0),
            "min_size": min((r.file_size_gb for r in speed_rows), default=0),
            "max_size": max((r.file_size_gb for r in speed_rows), default=0),
            "quant_methods": sorted({r.quant_method for r in speed_rows}),
            "min_context": min((r.context_length for r in speed_rows), default=0),
            "max_context": max((r.context_length for r in speed_rows), default=0),
        },
    }, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="data/benchmarks.csv")
    parser.add_argument("--output", default="predictor/artifacts/model.pkl")
    args = parser.parse_args()
    try:
        artifact, report = train(read_csv(args.csv))
    except ValueError as error:
        parser.exit(2, f"{error}\n")
    artifact["data_sha256"] = hashlib.sha256(Path(args.csv).read_bytes()).hexdigest()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("wb") as stream:
        pickle.dump(artifact, stream)
    print(comparison_table(report))


if __name__ == "__main__":
    main()
