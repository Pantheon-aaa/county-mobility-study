"""Tune AdaBoost.R2 on geographically held-out counties.

The two search stages are nested in the outer leave-state or fixed split. The
short first stage ranks estimator families on two of the four inner group
folds; finalists are scored on all four. The legacy model and search space
are retained in the second stage.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

SEED = 141
DATA = None
X = None
Y = None
STATES = None
FIXED_STATES = None

# Family order: depth, minimum leaf size, learning rate, AdaBoost.R2 loss.
LEGACY = ((1, 10, 0.3, 'linear'), (3, 10, 0.3, 'linear'))
SCREEN_FAMILIES = sorted(set(
    LEGACY
    + tuple((d, leaf, rate, 'linear')
            for d in (2, 3, 4, 5, 6) for leaf, rate in ((5, 0.2), (15, 0.5)))
    + tuple((d, 10, 0.3, loss)
            for d, loss in product((3, 5, 6), ('square', 'exponential')))
    + ((4, 20, 0.1, 'linear'), (6, 5, 0.8, 'linear'))
))
SCREEN_ROUNDS = (12, 24)
SCREEN_FOLDS = (0, 2)
FINALIST_COUNT = 3
FINAL_ROUNDS = (12, 24, 30, 36, 48, 60, 72, 96)


def init(project):
    global DATA, X, Y, STATES, FIXED_STATES

    refine = project / 'refine'
    sys.path.insert(0, str(refine / '代码'))
    from prepare import FEATURES_12

    DATA = pd.read_csv(refine / '结果' / 'analysis_sample.csv', dtype={'fips': str})
    DATA = DATA.sort_values('fips').reset_index(drop=True)
    X = DATA[FEATURES_12].to_numpy(dtype=float)
    Y = DATA['rank'].to_numpy()
    STATES = DATA['state'].to_numpy()
    fixed = pd.read_csv(project / 'refine' / '结果' / 'fixed_split_predictions.csv',
                        dtype={'fips': str})
    FIXED_STATES = fixed['state'].unique()
    assert DATA['fips'].is_unique and X.shape == (2962, 12)
    assert len(np.unique(STATES)) == 49 and len(FIXED_STATES) == 17
    assert len(fixed) == 954 and set(fixed['fips']) == set(DATA.loc[np.isin(STATES, FIXED_STATES), 'fips'])


def scaled(train, test):
    scaler = StandardScaler().fit(train)
    return np.ascontiguousarray(scaler.transform(train), dtype=np.float32), np.ascontiguousarray(
        scaler.transform(test), dtype=np.float32)


def fit_family(family, rounds, x, y):
    depth, leaf, rate, loss = family
    tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=SEED)
    return AdaBoostRegressor(
        estimator=tree, n_estimators=rounds, learning_rate=rate, loss=loss, random_state=SEED
    ).fit(x, y)


def prediction_prefixes(model, features, rounds):
    """Use the same weighted-median rule as sklearn and cache tree predictions."""
    predictions = np.stack(
        [tree.predict(features, check_input=False) for tree in model.estimators_], axis=1
    )
    result = {}
    for step in rounds:
        limit = min(step, predictions.shape[1])
        values = predictions[:, :limit]
        positions = np.argsort(values, axis=1)
        cumulative = np.cumsum(model.estimator_weights_[positions], axis=1, dtype=np.float64)
        median = (cumulative >= 0.5 * cumulative[:, -1:]).argmax(axis=1)
        selected = positions[np.arange(len(features)), median]
        result[step] = values[np.arange(len(features)), selected]
    return result


def score_families(families, rounds, folds):
    losses = {family: np.zeros(len(rounds)) for family in families}
    for x, v, y, outcomes in folds:
        for family in families:
            model = fit_family(family, max(rounds), x, y)
            forecasts = prediction_prefixes(model, v, rounds)
            losses[family] += [np.abs(outcomes - forecasts[rounds_i]).sum() for rounds_i in rounds]
    return losses


def outer_split(holdout):
    with threadpool_limits(limits=1):
        test_mask = np.isin(STATES, FIXED_STATES) if holdout == 'fixed_17_states' else STATES == holdout
        x, y, states = X[~test_mask], Y[~test_mask], STATES[~test_mask]
        assert set(states).isdisjoint(STATES[test_mask])
        folds = []
        for tr, val in GroupKFold(n_splits=4).split(x, y, states):
            assert set(states[tr]).isdisjoint(states[val])
            train, validation = scaled(x[tr], x[val])
            folds.append((train, validation, y[tr], y[val]))

        screening = score_families(
            SCREEN_FAMILIES, SCREEN_ROUNDS, [folds[index] for index in SCREEN_FOLDS]
        )
        top = sorted(SCREEN_FAMILIES, key=lambda family: (min(screening[family]), family))[:FINALIST_COUNT]
        finalists = list(dict.fromkeys(top + list(LEGACY)))
        validation = score_families(finalists, FINAL_ROUNDS, folds)

        # Match the legacy order of preference on an exact error tie.
        best_score, best_family, best_rounds = min(
            (float(validation[family][j]), family, rounds)
            for family in finalists for j, rounds in enumerate(FINAL_ROUNDS)
        )
        train, test = scaled(x, X[test_mask])
        model = fit_family(best_family, best_rounds, train, y)
        forecast = model.predict(test)
        np.testing.assert_allclose(
            forecast, prediction_prefixes(model, test, (best_rounds,))[best_rounds], rtol=0, atol=1e-10
        )

        old_score = min(
            validation[family][FINAL_ROUNDS.index(rounds)]
            for family in LEGACY for rounds in (30, 60)
        )
        frame = DATA.loc[test_mask, ['fips', 'state', 'rank']].assign(ada_tuned=forecast)
        depth, leaf, rate, loss = best_family
        selected = dict(holdout=holdout, depth=depth, min_samples_leaf=leaf,
                        learning_rate=rate, loss=loss, rounds=best_rounds,
                        actual_rounds=len(model.estimators_), finalists=len(finalists),
                        cv_mae=best_score / len(y), old_grid_cv_mae=old_score / len(y))
        score_rows = [
            dict(holdout=holdout, depth=f[0], min_samples_leaf=f[1],
                 learning_rate=f[2], loss=f[3], rounds=r,
                 cv_mae=validation[f][i] / len(y))
            for f in finalists for i, r in enumerate(FINAL_ROUNDS)
        ]
        return frame, selected, score_rows


def compare(project, output, split, rows):
    original_name = 'fixed_split_predictions.csv' if split == 'fixed_17_states' else 'heldout_predictions.csv'
    path = project / 'refine' / '结果' / original_name
    references = pd.read_csv(path, dtype={'fips': str})[['fips', 'state', 'rank', 'ols_12', 'ridge_12', 'lasso_12']]
    aligned = rows.merge(references, on=['fips', 'state'], validate='1:1', suffixes=('', '_reference'))
    assert len(rows) == len(aligned) == len(references)
    np.testing.assert_allclose(aligned['rank'], aligned.pop('rank_reference'), rtol=0, atol=1e-9)
    aligned.sort_values('fips').to_csv(output / f'{split}_predictions.csv', index=False)

    state_groups = aligned.groupby('state', sort=True)
    n_groups = state_groups.ngroups
    counts = state_groups.size().to_numpy()
    rng = np.random.default_rng(20261127)
    weights = rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=30_000)
    n_star = weights @ counts
    data_mae = np.abs(aligned['rank'] - aligned['ada_tuned'])
    y = aligned['rank'].to_numpy()
    residual = y - aligned['ada_tuned'].to_numpy()
    print(split, 'n', len(rows), 'states', n_groups,
          'MAE', data_mae.mean(), 'RMSE', np.sqrt(np.mean(residual**2)),
          'R2', 1.0 - (residual @ residual) / ((y-y.mean()) @ (y-y.mean())), flush=True)

    summary = []
    for model in ('ols_12', 'ridge_12', 'lasso_12'):
        original_mae = np.abs(aligned['rank'] - aligned[model])
        diff = data_mae - original_mae
        totals = diff.groupby(aligned['state'], sort=True).sum().to_numpy()
        lower, upper = np.quantile((weights @ totals) / n_star, [0.025, 0.975])
        summary.append(dict(split=split, comparator=model, ada_mae=data_mae.mean(),
                            comparator_mae=original_mae.mean(), gap=diff.mean(),
                            lower95=lower, upper95=upper))
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=10)
    args = parser.parse_args()

    init(args.project)
    args.output.mkdir(parents=True, exist_ok=True)
    keys = ['fixed_17_states', *sorted(np.unique(STATES))]
    print(f'{len(SCREEN_FAMILIES)} candidate families, {FINALIST_COUNT} finalists plus legacy, '
          f'{len(keys)} outer splits, {args.workers} workers', flush=True)

    all_frames = {}
    selected = []
    score_rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init, initargs=(args.project,)) as pool:
        futures = {pool.submit(outer_split, key): key for key in keys}
        for index, future in enumerate(as_completed(futures), start=1):
            key = futures[future]
            prediction, tuning, scores = future.result()
            all_frames[key] = prediction
            selected.append(tuning)
            score_rows.extend(scores)
            print(f'{index}/{len(keys)} {key} depth={tuning["depth"]} leaf={tuning["min_samples_leaf"]} '
                  f'lr={tuning["learning_rate"]} loss={tuning["loss"]} rounds={tuning["rounds"]} '
                  f'inner MAE={tuning["cv_mae"]:.5f}', flush=True)
            if key == 'fixed_17_states':
                compare(args.project, args.output, 'fixed_17_states', prediction)

    pd.DataFrame(selected).sort_values('holdout').to_csv(args.output / 'ada_tuned_parameters.csv', index=False)
    pd.DataFrame(score_rows).sort_values(['holdout', 'depth', 'min_samples_leaf', 'learning_rate', 'loss', 'rounds']).to_csv(
        args.output / 'ada_tuned_cv_scores.csv', index=False
    )
    comparisons = compare(args.project, args.output, 'leave_one_state_out',
                          pd.concat([all_frames[key] for key in keys[1:]], ignore_index=True))
    comparisons += compare(args.project, args.output, 'fixed_17_states', all_frames['fixed_17_states'])
    pd.DataFrame(comparisons).to_csv(args.output/'ada_tuned_paired_comparisons.csv', index=False)


if __name__ == '__main__':
    main()
