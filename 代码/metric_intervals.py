"""State-block paired bootstrap for prediction scores and state-resampled OLS fit."""
import numpy as np
import pandas as pd
from itertools import combinations
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from predict import FAMILIES, MODELS, FEATURE_SETS, fit_split
from prepare import EC, FEATURES, read_result, save, with_rucc_indicators

COMPARISONS = [(f"{first}_{suffix}", f"{second}_{suffix}")
               for suffix in FEATURE_SETS for first, second in combinations(FAMILIES, 2)]
COMPARISONS += [(f"{family}_base", f"{family}_ec") for family in FAMILIES]
COMPARISONS += [(f"{family}_ec", f"{family}_nine") for family in FAMILIES]
DRAWS = 30000
SEED = 20261127


def state_weights(n_states, seed):
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_states, np.full(n_states, 1 / n_states), size=DRAWS)


def interval(draws):
    low, high = np.quantile(draws, [.025, .975])
    return {"lower": low, "upper": high}


def prediction_scores(predictions, scheme):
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
    sst = weights @ target_ss - (weights @ target_sum)**2 / n
    sse = weights @ sq_sum
    scores = {"MAE": (weights @ abs_sum) / n[:, None],
              "RMSE": np.sqrt(sse / n[:, None]),
              "R2": 1 - sse / sst[:, None]}
    metrics, gains = [], []
    for metric, values in scores.items():
        for i, model in enumerate(MODELS):
            metrics.append(dict(scheme=scheme, n=len(data), states=len(county_count),
                                model=model, metric=metric, estimate=values[0,i], **interval(values[1:,i])))
        for first, second in COMPARISONS:
            first_score = values[:, MODELS.index(first)]
            second_score = values[:, MODELS.index(second)]
            gain = second_score - first_score if metric == "R2" else first_score - second_score
            record = dict(scheme=scheme, reference=first, comparison=second, metric=metric,
                          gain=gain[0], **interval(gain[1:]))
            if metric != "R2":
                relative = 100 * gain / first_score
                bounds = interval(relative[1:])
                record.update(relative_pct=relative[0], relative_lower=bounds["lower"],
                              relative_upper=bounds["upper"])
            gains.append(record)
    return metrics, gains


def fixed_split(data):
    split = GroupShuffleSplit(n_splits=1, test_size=1/3, random_state=SEED)
    tr, te = next(split.split(data, groups=data.state))
    training, test = data.iloc[tr], data.iloc[te]
    assert not set(training.state) & set(test.state)
    predictions, tree_settings, settings = fit_split(training, test, "fixed_17_states")
    save(pd.DataFrame(tree_settings), "fixed_tree_tuning")
    save(pd.DataFrame(settings), "fixed_penalty_tuning")
    return predictions


def explanatory_fit(data):
    # Removing state means is equivalent to fitting one intercept per state.
    data = with_rucc_indicators(data)
    groups = list(data.groupby("state",sort=True))
    weights = np.vstack([np.ones(len(groups)),state_weights(len(groups),SEED)])
    n = weights @ np.array([len(frame) for _,frame in groups])
    y_by_state = [frame["rank"].to_numpy() for _,frame in groups]
    sst = weights @ [y @ y for y in y_by_state] - (weights @ [y.sum() for y in y_by_state])**2 / n
    within_ss = weights @ [np.sum((y-y.mean())**2) for y in y_by_state]
    rows, ec_draws = [], {}
    for model, terms in [("income_state", FEATURES[:1]), ("social_controls", FEATURES),
                         ("full", FEATURE_SETS["ec"]), ("nine", FEATURE_SETS["nine"])]:
        moments, cross = [], []
        for (_,frame), y in zip(groups, y_by_state):
            x = frame[terms].to_numpy()
            x = x - x.mean(axis=0)
            moments.append(x.T @ x)
            cross.append(x.T @ (y-y.mean()))
        k = len(terms)
        gram = (weights @ np.reshape(moments,(len(groups),k*k))).reshape(-1,k,k)
        xy = weights @ np.array(cross)
        beta = np.linalg.solve(gram, xy[:,:,None])[:,:,0]
        if EC in terms:
            ec_draws[model] = beta[:,terms.index(EC)]
        sse = within_ss - (beta*xy).sum(axis=1)
        r2 = 1 - sse / sst
        # Each sampled state-block has its own intercept, including repeated blocks.
        adjusted = 1 - (1-r2)*(n-1)/(n-len(groups)-k)
        for metric, values in [("R2",r2),("adjusted_R2",adjusted),("SSE",sse),
                               ("in_sample_RMSE",np.sqrt(sse/n))]:
            rows.append(dict(model=model, metric=metric, estimate=values[0], **interval(values[1:])))
    # Compare slopes from the same state draws; positive means a larger adjusted slope.
    change = ec_draws["nine"] - ec_draws["full"]
    save(pd.DataFrame([dict(contrast="nine_minus_six", estimate=change[0], **interval(change[1:]))]),
         "paired_ec_coefficient_change")
    return pd.DataFrame(rows)


def calculate():
    data = read_result("analysis_sample")
    oof = read_result("heldout_predictions")
    assert set(data.fips)==set(oof.fips)
    holdout = fixed_split(data)
    save(holdout, "fixed_split_predictions")
    score_rows, gain_rows = [], []
    for name, predictions in [("leave_one_state_out",oof),("fixed_17_states",holdout)]:
        metrics, gains = prediction_scores(predictions,name)
        score_rows.extend(metrics)
        gain_rows.extend(gains)
    save(pd.DataFrame(score_rows),"prediction_intervals")
    save(pd.DataFrame(gain_rows),"paired_improvement_intervals")
    save(explanatory_fit(data),"explanatory_fit_intervals")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        calculate()
