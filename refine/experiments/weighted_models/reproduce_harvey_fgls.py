"""Reproduce county OLS/FGLS in-sample inference and held-out predictions without changing project outputs."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def configure():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    return parser.parse_args()


def metrics(y, fitted):
    y = np.asarray(y)
    fitted = np.asarray(fitted)
    error = y - fitted
    return {'mae': np.mean(np.abs(error)), 'rmse': np.sqrt(np.mean(error ** 2)), 'r2': r2_score(y, fitted)}


def in_sample(df, features, friend, add_state_fe, fit_clustered, dl_weights, harvey_weights, het_diagnostics):
    x = df[features]
    y = df['rank']
    s2 = df['rank_se'].to_numpy() ** 2
    states = df['state']
    scaler = StandardScaler().fit(x)
    z = pd.DataFrame(scaler.transform(x), index=x.index, columns=features)
    design = add_state_fe(z, states)
    ols = fit_clustered(y, design, states)
    verify = sm.OLS(y, design).fit(cov_type='HC3', use_t=True)
    w_dl, tau2 = dl_weights(ols.resid.to_numpy(), s2, len(df), design.shape[1])
    w_harvey, variance_model = harvey_weights(ols.resid.to_numpy(), ols.fittedvalues.to_numpy(), s2)
    sd = scaler.scale_[features.index(friend)]
    counties = df[['fips', 'state', 'county', 'rank', 'rank_se']].copy()
    model_summaries = []
    for key, weights in [('ols', None), ('dl_fgls', w_dl), ('harvey_fgls', w_harvey)]:
        model = ols if weights is None else fit_clustered(y, design, states, weights=weights)
        e = model.resid.to_numpy()
        fitted = model.fittedvalues.to_numpy()
        counties[key + '_fit'] = fitted
        counties[key + '_residual'] = e
        counties[key + '_weighted_residual'] = e / np.sqrt(np.mean(e ** 2)) if weights is None else e * np.sqrt(weights)
        fit_summary = metrics(y, fitted)
        h = het_diagnostics(key, e, fitted, s2, states, weights)
        w = np.ones(len(df)) if weights is None else weights
        counties[key + '_weight'] = w
        ci = model.conf_int().loc[friend].to_numpy() / sd
        model_summaries.append(dict(model=key, n=len(df), n_states=states.nunique(),
                                    design_rank=model.model.rank, **fit_summary,
                                    var_f=h['var_vs_fitted_F'], var_df_num=2, var_df_den=states.nunique()-1,
                                    var_p=h['var_vs_fitted_p'], q4_q1_rms=h['q4_to_q1_ratio'],
                                    friendship_coef_per_5pp=model.params.loc[friend] / sd,
                                    friendship_cluster_se_per_5pp=model.bse.loc[friend] / sd,
                                    friendship_cluster_ci_lo=ci[0], friendship_cluster_ci_hi=ci[1],
                                    weights_q10=np.quantile(w, .1), weights_median=np.median(w),
                                    weights_q90=np.quantile(w, .9),
                                    weights_q90_div_q10=np.quantile(w, .9)/np.quantile(w, .1)))
    print('HC3 OLS coefficient and 95% interval (same per-5pp units):',
          float(verify.params[friend] / sd), (verify.conf_int().loc[friend].to_numpy() / sd).tolist(), flush=True)
    points = pd.DataFrame(dict(model=['dl_fgls', 'harvey_fgls_intercept', 'harvey_fgls_log_rank_se_squared',
                                       'harvey_fgls_fitted_centered','harvey_fgls_fitted_centered_squared'],
                               estimate=[tau2] + np.asarray(variance_model.params).tolist()))
    return pd.DataFrame(model_summaries), counties, points


def external_split(train, test, features, dl_weights, harvey_weights):
    if set(train['state']) & set(test['state']):
        raise ValueError('A training state appears in the holdout')
    scaler = StandardScaler().fit(train[features])
    x, v = scaler.transform(train[features]), scaler.transform(test[features])
    y = train['rank'].to_numpy()
    s2 = train['rank_se'].to_numpy() ** 2
    base = LinearRegression().fit(x,y)
    fitted = base.predict(x)
    residuals = y-fitted
    w_dl, _ = dl_weights(residuals,s2,len(y),x.shape[1]+1)
    w_harvey, _ = harvey_weights(residuals,fitted,s2)
    return test[['fips','state','rank']].assign(
        ols_12=base.predict(v),
        dl_fgls_12=LinearRegression().fit(x,y,sample_weight=w_dl).predict(v),
        harvey_fgls_12=LinearRegression().fit(x,y,sample_weight=w_harvey).predict(v))


def verify_and_join(predicted, archived):
    assert set(predicted['fips']) == set(archived['fips']) and predicted['fips'].is_unique and archived['fips'].is_unique
    archive_cols=['fips','state','rank','ols_12','ridge_12','lasso_12']
    m = predicted.merge(archived[archive_cols], on='fips', suffixes=('','_archive'), validate='one_to_one').sort_values('fips')
    assert (m['state']==m['state_archive']).all()
    np.testing.assert_allclose(m['rank'],m['rank_archive'],rtol=0,atol=1e-12)
    np.testing.assert_allclose(m['ols_12'],m['ols_12_archive'],rtol=0,atol=1e-10)
    print('OLS max absolute archive difference:',np.max(np.abs(m['ols_12']-m['ols_12_archive'])),flush=True)
    return m[['fips','state','rank','ols_12','ridge_12','lasso_12','dl_fgls_12','harvey_fgls_12']]


def bootstrap(predicted, labels):
    losses = (predicted[labels].sub(predicted['rank'],axis=0)).abs().assign(state=predicted['state'],n=1).groupby('state').sum()
    k = len(losses)
    w = np.random.default_rng(20261127).multinomial(k, np.full(k,1/k), size=30000)
    n = w @ losses['n'].to_numpy()
    rows = []
    for comparator in ('ols_12','ridge_12','lasso_12','dl_fgls_12'):
        d = losses['harvey_fgls_12'] - losses[comparator]
        lo, hi = np.quantile((w @ d.to_numpy())/n,[.025,.975])
        rows.append(dict(candidate='harvey_fgls_12', reference=comparator, mae_diff=d.sum()/len(predicted), ci_lo=lo,ci_hi=hi))
    return pd.DataFrame(rows)


def main():
    args=configure()
    root=args.project.resolve()
    source=root/'refine'
    report=source/'结果'
    target=args.output.resolve()
    target.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(source/'代码'))
    from prepare import read_result, FEATURES_12, EC
    from regression import add_state_fe, fit_clustered, dl_weights, harvey_weights, het_diagnostics

    df=read_result('analysis_sample').sort_values('fips').reset_index(drop=True)
    assert len(df)==2962 and df['state'].nunique()==49
    with threadpool_limits(1):
        summary, data, weights=in_sample(df,FEATURES_12,EC,add_state_fe,fit_clustered,dl_weights,harvey_weights,het_diagnostics)
        summary.to_csv(target/'in_sample_metrics.csv',index=False)
        data.to_csv(target/'in_sample_counties.csv',index=False)
        weights.to_csv(target/'variance_model.csv',index=False)
        print(summary.to_string(index=False),flush=True)
        forecast_summaries = []
        intervals = []
        for split, archive_name in [('leave_one_state_out','heldout_predictions.csv'),('fixed_17_states','fixed_split_predictions.csv')]:
            archived=pd.read_csv(report/archive_name,dtype={'fips':str})
            if split=='leave_one_state_out':
                masks=[df['state'].eq(s) for s in sorted(df['state'].unique())]
            else:
                states=archived['state'].unique()
                assert len(states)==17 and len(archived)==954
                masks=[df['state'].isin(states)]
            pred=pd.concat([external_split(df[~mask],df[mask],FEATURES_12,dl_weights,harvey_weights) for mask in masks],
                           ignore_index=True)
            result=verify_and_join(pred,archived)
            result.to_csv(target/(split+'.csv'),index=False)
            model_names=list(result.columns[3:])
            for name in model_names:
                forecast_summaries.append(dict(split=split,n=len(result),n_states=result['state'].nunique(),model=name,
                                               **metrics(result['rank'],result[name])))
            intervals.append(bootstrap(result,model_names).assign(split=split))
        external=pd.DataFrame(forecast_summaries)
        paired=pd.concat(intervals,ignore_index=True)
        external.to_csv(target/'forecast_metrics.csv',index=False)
        paired.to_csv(target/'paired_mae.csv',index=False)
        print(external.to_string(index=False),paired.to_string(index=False),sep='\n',flush=True)


if __name__=='__main__':
    main()
