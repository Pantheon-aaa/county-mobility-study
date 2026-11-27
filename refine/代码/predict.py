"""Leave-one-state-out validation comparing baseline linear, Path A (interpretable spline+interaction),
Path B (semi-automated spline+all-pairwise regularized), HistGBR, and XGBoost on the same 12 features."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product, repeat
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from prepare import (
    FEATURES_12,
    build_path_a_matrix,
    build_path_b_matrix,
    read_result,
    save,
)
from regression import dl_weights, harvey_weights

DEPTHS = [2, 3, 4]
ROUNDS = [80, 160, 240]
PENALTIES_BASE = (0.0, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
PENALTIES_PATHB = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)

MODELS = [
    "ols_12",
    "ridge_12",
    "lasso_12",
    "pathA_ols",
    "pathA_dl_fgls",
    "pathA_harvey_fgls",
    "pathB_ridge",
    "pathB_lasso",
    "tree_12",
    "xgb_12",
]


def boosting(depth, rounds):
    return HistGradientBoostingRegressor(
        max_depth=depth,
        max_iter=rounds,
        max_bins=64,
        learning_rate=0.06,
        min_samples_leaf=25,
        early_stopping=False,
        random_state=141,
    )


def xgboost_model(depth, rounds):
    return XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        max_depth=depth,
        n_estimators=rounds,
        learning_rate=0.06,
        max_bin=64,
        min_child_weight=25,
        reg_lambda=1.0,
        subsample=1.0,
        colsample_bytree=1.0,
        n_jobs=1,
        random_state=141,
    )


def tune_tree(x, y, states, builder):
    errors = {key: 0.0 for key in product(DEPTHS, ROUNDS)}
    for train, valid in GroupKFold(n_splits=4).split(x, y, states):
        assert not (set(states[train]) & set(states[valid]))
        for depth in DEPTHS:
            fitted = builder(depth, max(ROUNDS)).fit(x[train], y[train])
            if isinstance(fitted, XGBRegressor):
                stages = ((n, fitted.predict(x[valid], iteration_range=(0, n))) for n in ROUNDS)
            else:
                stages = (
                    (n, pred) for n, pred in enumerate(fitted.staged_predict(x[valid]), 1) if n in ROUNDS
                )
            for rounds, pred in stages:
                errors[depth, rounds] += float(np.abs(y[valid] - pred).sum())
    scores = {k: v / len(y) for k, v in errors.items()}
    return min(scores, key=scores.get), scores


def penalized_estimator(family, penalty, n):
    if penalty == 0.0:
        return LinearRegression()
    if family == "lasso":
        return Lasso(alpha=penalty, max_iter=15000, tol=1e-6)
    return Ridge(alpha=n * penalty, solver="svd")


def fit_penalized_base(x, y, xt, groups):
    scores = {(fam, pen): 0.0 for fam in ("ridge", "lasso") for pen in PENALTIES_BASE}
    for tr, va in GroupKFold(n_splits=4).split(x, y, groups):
        scaler = StandardScaler().fit(x[tr])
        xtr, xva = scaler.transform(x[tr]), scaler.transform(x[va])
        for fam, pen in scores:
            pred = penalized_estimator(fam, pen, len(tr)).fit(xtr, y[tr]).predict(xva)
            scores[fam, pen] += float(np.abs(y[va] - pred).sum())
    scaler = StandardScaler().fit(x)
    sx, sxt = scaler.transform(x), scaler.transform(xt)
    preds, recs = {}, []
    for fam in ("ridge", "lasso"):
        best = min(PENALTIES_BASE, key=lambda p: scores[fam, p])
        preds[fam] = penalized_estimator(fam, best, len(x)).fit(sx, y).predict(sxt)
        recs.append(dict(model=f"{fam}_12", best_penalty=best, inner_mae=scores[fam, best] / len(x)))
    return preds, recs


def fit_path_b(training, test, groups):
    """Fit Path B (splines + all pairwise interactions + Ridge/Lasso) with inner-fold transformation."""
    y = training["rank"].to_numpy()
    scores = {(fam, pen): 0.0 for fam in ("ridge", "lasso") for pen in PENALTIES_PATHB}
    for tr, va in GroupKFold(n_splits=4).split(training, y, groups):
        xtr_raw, xva_raw, _ = build_path_b_matrix(training.iloc[tr], training.iloc[va])
        scaler = StandardScaler().fit(xtr_raw)
        xtr, xva = scaler.transform(xtr_raw), scaler.transform(xva_raw)
        for fam, pen in scores:
            pred = penalized_estimator(fam, pen, len(tr)).fit(xtr, y[tr]).predict(xva)
            scores[fam, pen] += float(np.abs(y[va] - pred).sum())

    x_full_raw, xt_raw, _ = build_path_b_matrix(training, test)
    scaler = StandardScaler().fit(x_full_raw)
    sx, sxt = scaler.transform(x_full_raw), scaler.transform(xt_raw)
    preds, recs = {}, []
    for fam in ("ridge", "lasso"):
        best = min(PENALTIES_PATHB, key=lambda p: scores[fam, p])
        preds[f"pathB_{fam}"] = penalized_estimator(fam, best, len(training)).fit(sx, y).predict(sxt)
        recs.append(dict(model=f"pathB_{fam}", best_penalty=best, inner_mae=scores[fam, best] / len(y)))
    return preds, recs


def fit_wls_predict(x_tr, y_tr, x_te, weights):
    sw = np.sqrt(weights)
    x_tr_c = np.column_stack([np.ones(len(x_tr)), x_tr])
    x_te_c = np.column_stack([np.ones(len(x_te)), x_te])
    beta, *_ = np.linalg.lstsq(x_tr_c * sw[:, None], y_tr * sw, rcond=None)
    return x_te_c @ beta


def fit_split(training, test, holdout):
    assert set(training.state).isdisjoint(test.state)
    preds = test[["fips", "state", "rank"]].copy()
    groups = training.state.to_numpy()
    y = training["rank"].to_numpy()
    s2_tr = (training["rank_se"].to_numpy()) ** 2

    # 1. Baseline 12 linear models
    x_tr = training[FEATURES_12].to_numpy()
    x_te = test[FEATURES_12].to_numpy()
    preds["ols_12"] = LinearRegression().fit(x_tr, y).predict(x_te)
    base_pen, pen_recs = fit_penalized_base(x_tr, y, x_te, groups)
    preds["ridge_12"] = base_pen["ridge"]
    preds["lasso_12"] = base_pen["lasso"]

    # 2. Path A (Interpretable Splines + 5 Theory Interactions): OLS, DL-FGLS, Harvey-FGLS
    xpa_tr_df, xpa_te_df, _ = build_path_a_matrix(training, test)
    xpa_tr, xpa_te = xpa_tr_df.to_numpy(), xpa_te_df.to_numpy()
    ols_pa = LinearRegression().fit(xpa_tr, y)
    preds["pathA_ols"] = ols_pa.predict(xpa_te)

    fitted_tr = ols_pa.predict(xpa_tr)
    resid_tr = y - fitted_tr
    w_dl, _ = dl_weights(resid_tr, s2_tr, len(y), xpa_tr.shape[1] + 1)
    preds["pathA_dl_fgls"] = fit_wls_predict(xpa_tr, y, xpa_te, w_dl)

    w_harvey, _ = harvey_weights(resid_tr, fitted_tr, s2_tr)
    preds["pathA_harvey_fgls"] = fit_wls_predict(xpa_tr, y, xpa_te, w_harvey)

    # 3. Path B (Semi-automated Splines + All 66 Pairwise Interactions + Ridge/Lasso)
    pb_preds, pb_recs = fit_path_b(training, test, groups)
    for k, v in pb_preds.items():
        preds[k] = v
    pen_recs.extend(pb_recs)
    for r in pen_recs:
        r["holdout"] = holdout

    # 4. Fairly tuned HistGBR & XGBoost on identical 12 raw features
    tree_recs = []
    for name, builder in [("tree_12", boosting), ("xgb_12", xgboost_model)]:
        best, scores = tune_tree(x_tr, y, groups, builder)
        preds[name] = builder(*best).fit(x_tr, y).predict(x_te).astype(float)
        tree_recs.append(
            dict(holdout=holdout, model=name, best_depth=best[0], best_rounds=best[1], inner_mae=scores[best])
        )

    return preds, tree_recs, pen_recs


def evaluate_state(data, holdout):
    with threadpool_limits(limits=1):
        train_mask = data.state.ne(holdout)
        return fit_split(data.loc[train_mask], data.loc[~train_mask], holdout)


def predict(n_jobs=4):
    data = read_result("analysis_sample").sort_values("fips").reset_index(drop=True)
    states = sorted(data.state.unique())
    results = []
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        for st, res in zip(states, pool.map(evaluate_state, repeat(data), states)):
            results.append(res)
            print(f"{len(results)}/{len(states)} {st}", flush=True)

    predictions = pd.concat([r[0] for r in results], ignore_index=True).sort_values("fips")
    assert predictions.fips.is_unique and set(data.fips) == set(predictions.fips)
    assert predictions[MODELS].notna().all().all()
    save(predictions, "heldout_predictions")
    save(pd.DataFrame([row for _, trecs, _ in results for row in trecs]), "tree_tuning")
    save(pd.DataFrame([row for _, _, precs in results for row in precs]), "penalty_tuning")

    rows = []
    for st, grp in [("ALL", predictions), *predictions.groupby("state")]:
        y_g = grp["rank"].to_numpy()
        sst = float(np.sum((y_g - y_g.mean()) ** 2))
        for m in MODELS:
            err = grp[m].to_numpy() - y_g
            sse = float(np.sum(err ** 2))
            rows.append(
                dict(
                    state=st,
                    model=m,
                    n=len(grp),
                    mae=float(np.mean(np.abs(err))),
                    rmse=float(np.sqrt(sse / len(grp))),
                    r2=float(1.0 - sse / sst) if sst > 0 else np.nan,
                )
            )
    save(pd.DataFrame(rows), "prediction_metrics")


if __name__ == "__main__":
    predict()
