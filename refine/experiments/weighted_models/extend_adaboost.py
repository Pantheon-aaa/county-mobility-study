"""Extend the AdaBoost search only where the inner-fold compact search ended.

This program reads the existing outer-split CV choice, tests its depth and
depth 8 at the selected round count and at 96, 120, and 160, and uses only
that split's four inner training/validation folds to choose the model.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

import tune_adaboost as base

TUNING = None
FORECASTS = None


def init(project, original):
    global TUNING, FORECASTS

    base.init(project)
    TUNING = pd.read_csv(original / 'ada_tuned_parameters.csv').set_index('holdout')
    FORECASTS = pd.concat([
        pd.read_csv(original / f'{split}_predictions.csv', dtype={'fips': str}).assign(split=split)
        for split in ('leave_one_state_out', 'fixed_17_states')
    ])


def outer_split(key):
    with threadpool_limits(1):
        fixed = key == 'fixed_17_states'
        test_mask = (np.isin(base.STATES, base.FIXED_STATES) if fixed else base.STATES == key)
        x, y, states = base.X[~test_mask], base.Y[~test_mask], base.STATES[~test_mask]
        assert set(states).isdisjoint(base.STATES[test_mask])
        folds = []
        for tr, va in GroupKFold(n_splits=4).split(x, y, states):
            assert set(states[tr]).isdisjoint(states[va])
            train, validation = base.scaled(x[tr], x[va])
            folds.append((train, validation, y[tr], y[va]))

        initial = TUNING.loc[key]
        current = (int(initial.depth), int(initial.min_samples_leaf), float(initial.learning_rate), initial.loss)
        current_rounds = int(initial.rounds)
        families = (current, (8, *current[1:]))
        rounds = sorted({current_rounds, 96, 120, 160})
        scores = base.score_families(families, rounds, folds)
        original_cv = float(initial.cv_mae)
        np.testing.assert_allclose(scores[current][rounds.index(current_rounds)] / len(y),
                                   original_cv, rtol=0, atol=1e-10)
        cv, family, final_rounds = min((float(scores[f][j]) / len(y), f, r)
                                       for f in families for j, r in enumerate(rounds))
        forecast = base.DATA.loc[test_mask, ['fips', 'state', 'rank']].copy()
        split = 'fixed_17_states' if fixed else 'leave_one_state_out'
        forecast = forecast.merge(FORECASTS.loc[FORECASTS['split'].eq(split), ['fips', 'ada_tuned']]
                                  .rename(columns={'ada_tuned': 'ada_base'}), on='fips', validate='1:1')
        assert len(forecast) == np.count_nonzero(test_mask)
        if cv >= original_cv - 1e-12:
            cv, family, final_rounds = original_cv, current, current_rounds
            forecast['ada_tuned'] = forecast['ada_base']
        else:
            x_train, x_test = base.scaled(x, base.X[test_mask])
            model = base.fit_family(family, final_rounds, x_train, y)
            forecast['ada_tuned'] = model.predict(x_test)
            np.testing.assert_allclose(forecast['ada_tuned'],
                                       base.prediction_prefixes(model, x_test, (final_rounds,))[final_rounds],
                                       rtol=0, atol=1e-10)

        depth, leaf, rate, loss = family
        tune = dict(holdout=key, depth=depth, min_samples_leaf=leaf, learning_rate=rate, loss=loss,
                    rounds=final_rounds, cv_mae=cv,
                    initial_depth=current[0], initial_rounds=current_rounds, initial_cv_mae=original_cv)
        per_fold = [dict(holdout=key, depth=f[0], min_samples_leaf=f[1], learning_rate=f[2],
                         loss=f[3], rounds=r, cv_mae=scores[f][j] / len(y))
                    for f in families for j, r in enumerate(rounds)]
        return forecast, tune, per_fold


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[3])
    cli.add_argument('--base-output', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=12)
    cli.add_argument('--holdouts', nargs='+')
    args = cli.parse_args()
    init(args.project, args.base_output)
    keys = list(dict.fromkeys(['fixed_17_states', 'AK', 'CA', 'TX', *sorted(np.unique(base.STATES))]))
    if args.holdouts:
        keys = list(dict.fromkeys(args.holdouts))
        assert set(keys).issubset(TUNING.index)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'partial').mkdir(exist_ok=True)
    forecasts, records, scores = {}, [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init,
                             initargs=(args.project, args.base_output)) as pool:
        futures = {pool.submit(outer_split, key): key for key in keys}
        for i, future in enumerate(as_completed(futures), 1):
            key = futures[future]
            result, params, cv = future.result()
            forecasts[key] = result
            records.append(params)
            scores.extend(cv)
            result.to_csv(args.output / 'partial' / f'{key}_predictions.csv', index=False)
            pd.DataFrame([params]).to_csv(args.output / 'partial' / f'{key}_parameters.csv', index=False)
            print(f'{i}/{len(keys)} {key} depth={params["depth"]} rounds={params["rounds"]} '
                  f'inner MAE={params["cv_mae"]:.5f}', flush=True)
            if key == 'fixed_17_states':
                base.compare(args.project, args.output, key, result)

    pd.DataFrame(records).sort_values('holdout').to_csv(args.output / 'ada_tuned_parameters.csv', index=False)
    pd.DataFrame(scores).sort_values(['holdout', 'depth', 'rounds']).to_csv(
        args.output / 'ada_tuned_cv_scores.csv', index=False)
    comparisons = []
    if set(forecasts).issuperset(np.unique(base.STATES)):
        comparisons += base.compare(args.project, args.output, 'leave_one_state_out',
                                    pd.concat([forecasts[key] for key in sorted(np.unique(base.STATES))],
                                              ignore_index=True))
    if 'fixed_17_states' in forecasts:
        comparisons += base.compare(args.project, args.output, 'fixed_17_states', forecasts['fixed_17_states'])
    if comparisons:
        pd.DataFrame(comparisons).to_csv(args.output / 'ada_tuned_paired_comparisons.csv', index=False)


if __name__ == '__main__':
    main()
