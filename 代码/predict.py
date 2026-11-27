"""Outer leave-one-state-out validation with grouped tuning entirely inside each training set."""
from itertools import product, repeat
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from prepare import FEATURES, EC, read_result, save

DEPTHS = [2, 3]
ROUNDS = [80, 160]
PENALTIES = (0., .0001, .0003, .001, .003, .01, .03, .1, .3, 1., 3., 10.)
FAMILIES = ("ols", "lasso", "ridge", "tree")
MODELS = [f"{family}_{suffix}" for family in FAMILIES for suffix in ("base", "ec")]


def boosting(depth, rounds):
    return HistGradientBoostingRegressor(max_depth=depth, max_iter=rounds, max_bins=64,
             learning_rate=0.06, min_samples_leaf=25, early_stopping=False, random_state=141)


def tune(x, y, states):
    errors = {key: 0.0 for key in product(DEPTHS, ROUNDS)}
    for train, test in GroupKFold(n_splits=4).split(x, y, states):
        assert not set(states[train]) & set(states[test])
        for depth in DEPTHS:
            fitted = boosting(depth, max(ROUNDS)).fit(x[train], y[train])
            for iteration, predicted in enumerate(fitted.staged_predict(x[test]), start=1):
                if iteration in ROUNDS:
                    errors[depth, iteration] += np.abs(y[test] - predicted).sum()
    scores = {key: value / len(y) for key, value in errors.items()}
    return min(scores, key=scores.get), scores


def penalized_model(family, penalty, n):
    if penalty == 0:
        return LinearRegression()
    if family == "lasso":
        return Lasso(alpha=penalty, max_iter=10000, tol=1e-8)
    # sklearn Ridge minimizes the sum of square errors; scale by n for a mean loss.
    return Ridge(alpha=n * penalty, solver="svd")


def penalized_predictions(x, y, xt, groups):
    scores = {(family, penalty): 0. for family in ("lasso", "ridge") for penalty in PENALTIES}
    for train, valid in GroupKFold(n_splits=4).split(x, y, groups):
        scaler = StandardScaler().fit(x[train])
        inner_x, valid_x = scaler.transform(x[train]), scaler.transform(x[valid])
        for family, penalty in scores:
            model = penalized_model(family, penalty, len(train)).fit(inner_x, y[train])
            scores[family, penalty] += np.abs(y[valid] - model.predict(valid_x)).sum()
    scaler = StandardScaler().fit(x)
    scaled_x, scaled_xt = scaler.transform(x), scaler.transform(xt)
    predictions, records = {}, []
    for family in ("lasso", "ridge"):
        best = min(PENALTIES, key=lambda penalty: scores[family, penalty])
        model = penalized_model(family, best, len(x)).fit(scaled_x, y)
        predictions[family] = model.predict(scaled_xt)
        for penalty in PENALTIES:
            records.append(dict(model=family, penalty=penalty, inner_mae=scores[family, penalty]/len(x),
                                selected=penalty == best))
    return predictions, records


def fit_split(training, test, holdout):
    assert set(training.state).isdisjoint(test.state)
    predictions = test[["fips", "state", "rank"]].copy()
    tree_records, penalty_records = [], []
    groups = training.state.to_numpy()
    y = training["rank"].to_numpy()
    for suffix, columns in [("base", FEATURES), ("ec", FEATURES + [EC])]:
        x, xt = training[columns].to_numpy(), test[columns].to_numpy()
        predictions["ols_" + suffix] = LinearRegression().fit(x, y).predict(xt)
        reg_predictions, records = penalized_predictions(x, y, xt, groups)
        for family, values in reg_predictions.items():
            predictions[f"{family}_{suffix}"] = values
        penalty_records.extend(dict(holdout=holdout, features=suffix, **row) for row in records)
        best, scores = tune(x, y, groups)
        predictions["tree_" + suffix] = boosting(*best).fit(x, y).predict(xt)
        tree_records.extend({"holdout": holdout, "features": suffix, "depth": k[0],
                             "trees": k[1], "inner_mae": v, "selected": k == best}
                            for k, v in scores.items())
    return predictions, tree_records, penalty_records


def evaluate_state(data, holdout):
    with threadpool_limits(limits=1):
        train = data.state.ne(holdout)
        return fit_split(data.loc[train], data.loc[~train], holdout)


def predict(n_jobs=4):
    data = read_result("analysis_sample")
    states = sorted(data.state.unique())
    results = []
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        for state, result in zip(states, pool.map(evaluate_state, repeat(data), states)):
            results.append(result)
            print(f"{len(results)}/{len(states)} {state}", flush=True)
    predictions = pd.concat([r[0] for r in results], ignore_index=True).sort_values("fips")
    assert predictions.fips.is_unique and set(data.fips) == set(predictions.fips)
    assert predictions.notna().all().all()
    save(predictions, "heldout_predictions")
    save(pd.DataFrame([row for _, records, _ in results for row in records]), "tuning")
    save(pd.DataFrame([row for _, _, records in results for row in records]), "penalty_tuning")
    metric_rows = []
    for state, group in [("ALL", predictions), *predictions.groupby("state")]:
        for model in MODELS:
            error = group[model] - group["rank"]
            metric_rows.append({"state": state, "model": model, "n": len(group),
                                "mae": error.abs().mean(), "rmse": np.sqrt((error**2).mean())})
    scores = pd.DataFrame(metric_rows)
    save(scores, "prediction_metrics")
    by_state = scores.pivot(index="state", columns="model", values="mae")
    for family in FAMILIES:
        by_state[family+"_gain"] = by_state[family+"_base"] - by_state[family+"_ec"]
    save(by_state.reset_index(), "state_mae")


if __name__ == "__main__":
    predict()
