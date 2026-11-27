"""30,000-draw paired state-block bootstrap for LOSO and fixed 17-state split."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from predict import MODELS, fit_split
from prepare import read_result, save

DRAWS = 30000
SEED = 20261127

LINEAR_MODELS = [
    "ols_12",
    "ridge_12",
    "lasso_12",
    "pathA_ols",
    "pathA_dl_fgls",
    "pathA_harvey_fgls",
    "pathB_ridge",
    "pathB_lasso",
]

COMPARISONS = (
    [(m, "xgb_12") for m in LINEAR_MODELS]
    + [(m, "tree_12") for m in LINEAR_MODELS]
    + [
        ("ols_12", "pathA_ols"),
        ("ols_12", "pathA_dl_fgls"),
        ("ols_12", "pathA_harvey_fgls"),
        ("ols_12", "pathB_ridge"),
        ("ols_12", "pathB_lasso"),
        ("pathA_ols", "pathA_dl_fgls"),
        ("pathA_dl_fgls", "pathB_ridge"),
        ("pathA_dl_fgls", "pathB_lasso"),
        ("tree_12", "xgb_12"),
    ]
)


def state_weights(n_states, seed):
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_states, np.full(n_states, 1.0 / n_states), size=DRAWS)


def interval(draws):
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"lower": float(lo), "upper": float(hi)}


def evaluate_predictions(predictions, scheme):
    assert predictions.fips.is_unique and predictions[MODELS].notna().all().all()
    data = predictions.reset_index(drop=True)
    states = data.groupby("state", sort=True)
    county_count = states.size().to_numpy()
    target = data["rank"] - data["rank"].mean()
    target_sum = target.groupby(data.state).sum().to_numpy()
    target_ss = target.pow(2).groupby(data.state).sum().to_numpy()
    error = data[MODELS].sub(data["rank"], axis=0)
    abs_sum = error.abs().groupby(data.state).sum().to_numpy()
    sq_sum = error.pow(2).groupby(data.state).sum().to_numpy()

    weights = np.vstack([np.ones(len(county_count)), state_weights(len(county_count), SEED)])
    n = weights @ county_count
    sst = weights @ target_ss - (weights @ target_sum) ** 2 / n
    sse = weights @ sq_sum
    scores = {
        "MAE": (weights @ abs_sum) / n[:, None],
        "RMSE": np.sqrt(sse / n[:, None]),
        "R2": 1.0 - sse / sst[:, None],
    }

    metrics, gains = [], []
    for metric, values in scores.items():
        for i, model in enumerate(MODELS):
            metrics.append(
                dict(
                    scheme=scheme,
                    n=len(data),
                    states=len(county_count),
                    model=model,
                    metric=metric,
                    estimate=float(values[0, i]),
                    **interval(values[1:, i]),
                )
            )
        for ref, comp in COMPARISONS:
            s_ref = values[:, MODELS.index(ref)]
            s_comp = values[:, MODELS.index(comp)]
            # Positive gain means `comp` improves over `ref` (lower MAE/RMSE, higher R2)
            gain = s_comp - s_ref if metric == "R2" else s_ref - s_comp
            ci = interval(gain[1:])
            rec = dict(
                scheme=scheme,
                reference=ref,
                comparison=comp,
                metric=metric,
                gain=float(gain[0]),
                **ci,
                crosses_zero=bool(ci["lower"] <= 0.0 <= ci["upper"]),
            )
            if metric != "R2":
                rel = 100.0 * gain / s_ref
                rci = interval(rel[1:])
                rec.update(
                    relative_pct=float(rel[0]),
                    relative_lower=rci["lower"],
                    relative_upper=rci["upper"],
                )
            gains.append(rec)
    return metrics, gains


def fixed_split(data):
    split = GroupShuffleSplit(n_splits=1, test_size=1 / 3, random_state=SEED)
    tr, te = next(split.split(data, groups=data.state))
    training, test = data.iloc[tr], data.iloc[te]
    assert set(training.state).isdisjoint(test.state)
    preds, trecs, precs = fit_split(training, test, "fixed_17_states")
    save(pd.DataFrame(trecs), "fixed_tree_tuning")
    save(pd.DataFrame(precs), "fixed_penalty_tuning")
    return preds


def calculate():
    data = read_result("analysis_sample").sort_values("fips").reset_index(drop=True)
    oof = read_result("heldout_predictions").sort_values("fips").reset_index(drop=True)
    assert set(data.fips) == set(oof.fips)
    holdout = fixed_split(data)
    save(holdout, "fixed_split_predictions")

    score_rows, gain_rows = [], []
    for name, frame in [("leave_one_state_out", oof), ("fixed_17_states", holdout)]:
        m, g = evaluate_predictions(frame, name)
        score_rows.extend(m)
        gain_rows.extend(g)
    save(pd.DataFrame(score_rows), "prediction_intervals")
    save(pd.DataFrame(gain_rows), "paired_improvement_intervals")
    print("Bootstrap intervals completed for LOSO and fixed 17-state split.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        calculate()
