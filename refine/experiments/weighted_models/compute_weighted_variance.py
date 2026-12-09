"""Compare six county models with held-out MAE and common weighted residual variance."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[3])
parser.add_argument("--ada-predictions", type=Path, required=True)
parser.add_argument("--fgls-predictions", type=Path, required=True)
parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
args = parser.parse_args()
project = args.project
refine = project / "refine"
report = refine / "结果"
out = args.output
out.mkdir(parents=True, exist_ok=True)
sys.dont_write_bytecode = True
sys.path.insert(0, str(refine / "代码"))
from prepare import FEATURES_12
from regression import add_state_fe, fit_clustered, harvey_weights

BOOT_SEED = 20261127
MODELS = ["ols_12", "ridge_12", "lasso_12", "pcr", "harvey_fgls_12", "ada_tuned"]

def read(path):
    return pd.read_csv(path, dtype={"fips": str}).sort_values("fips").reset_index(drop=True)

def join(base, extra, fields):
    keys = ["fips", "state"]
    assert len(base) == len(extra) and base.fips.is_unique and extra.fips.is_unique
    merged = base.merge(extra[[*keys, "rank", *fields]].rename(columns={"rank": "rank_check"}),
                        on=keys, validate="1:1")
    assert len(merged) == len(base)
    np.testing.assert_allclose(merged["rank"], merged.pop("rank_check"), atol=1e-12, rtol=0)
    return merged

def test_weights(train, test):
    scaler = StandardScaler().fit(train[FEATURES_12])
    x = scaler.transform(train[FEATURES_12])
    v = scaler.transform(test[FEATURES_12])
    y = train["rank"].to_numpy()
    model = LinearRegression().fit(x, y)
    fit = model.predict(x)
    e = y - fit
    w_train, aux = harvey_weights(e, fit, train["rank_se"].to_numpy()**2)
    pred_ols = model.predict(v)
    fc = pred_ols - fit.mean()
    Z_test = np.column_stack([np.ones(len(v)), np.log(test["rank_se"].to_numpy() ** 2), fc, fc**2])
    var_scale = np.mean(e**2 / np.exp(aux.fittedvalues))
    np.testing.assert_allclose(w_train, 1 / (var_scale * np.exp(aux.fittedvalues)), rtol=1e-12)
    w_test = 1 / (var_scale * np.exp(aux.predict(Z_test)))
    assert (w_test > 0).all() and np.isfinite(w_test).all()
    return w_test, pred_ols

def pcr_train(a, b, y):
    scaler = StandardScaler().fit(a)
    a,b = scaler.transform(a),scaler.transform(b)
    pca = PCA(svd_solver="full").fit(a)
    a,b = pca.transform(a),pca.transform(b)
    coef = a.T @ (y-y.mean()) / np.sum(a*a, axis=0)
    return y.mean() + np.cumsum(b*coef,axis=1)

def fit_pcr(train, test):
    a,b=train[FEATURES_12].to_numpy(),test[FEATURES_12].to_numpy()
    y=train["rank"].to_numpy()
    cv_ae=np.zeros(len(FEATURES_12))
    for t,v in GroupKFold(4).split(a,y,train.state):
        cv_ae+=np.abs(pcr_train(a[t],a[v],y[t])-y[v,None]).sum(axis=0)
    k=int(np.argmin(cv_ae)+1)
    return test[["fips","state","rank"]].assign(pcr=pcr_train(a,b,y)[:,k-1],components=k)

def metrics(pred, name):
    state_count = pred.groupby("state").size()
    n = len(state_count)
    rng = np.random.default_rng(BOOT_SEED)
    bootstrap = rng.multinomial(n, np.full(n, 1/n), size=30_000)
    boot_n = bootstrap @ state_count.to_numpy()
    actual = pred["rank"].to_numpy()
    w = pred["weight"].to_numpy()
    ada_error = np.abs(actual-pred["ada_tuned"].to_numpy())
    records = []
    for model in MODELS:
        e = actual-pred[model].to_numpy()
        ae = np.abs(e)
        wmean = np.average(e, weights=w)
        boot_count = pred.assign(diff=ada_error-ae).groupby("state")["diff"].sum().to_numpy()
        ci = np.quantile((bootstrap @ boot_count)/boot_n, [0.025,0.975])
        records.append(dict(split=name,model=model,n=len(pred),mae=ae.mean(),
                            rmse=np.sqrt(np.mean(e**2)),wv=np.average((e-wmean)**2,weights=w),
                            weighted_bias=wmean,weighted_rmse=np.sqrt(np.average(e**2,weights=w)),
                            delta_ada_minus_model=(ada_error-ae).mean(),paired95_lo=ci[0],paired95_hi=ci[1]))
    return pd.DataFrame(records)

def main():
    df = read(refine / "结果" / "analysis_sample.csv")
    z = StandardScaler().fit_transform(df[FEATURES_12])
    design = add_state_fe(pd.DataFrame(z, columns=FEATURES_12, index=df.index), df.state)
    insample = fit_clustered(df["rank"], design, df.state)
    e = insample.resid.to_numpy()
    w, _ = harvey_weights(e, insample.fittedvalues.to_numpy(), df.rank_se.to_numpy()**2)
    print('In-sample state-FE OLS weighted variance', np.average((e-np.average(e,weights=w))**2,weights=w),flush=True)
    fgls = args.fgls_predictions
    ada = args.ada_predictions
    all_metrics = []
    for name, archive_file, n_state in [
        ("leave_one_state_out", "heldout_predictions.csv", 49),
        ("fixed_17_states", "fixed_split_predictions.csv", 17),
    ]:
        base = read(report / archive_file)[["fips","state","rank","ols_12","ridge_12","lasso_12"]]
        fixed_states = set(base.state)
        assert len(fixed_states) == n_state
        masks = ([df.state.eq(s) for s in sorted(df.state.unique())]
                 if n_state == 49 else [df.state.isin(fixed_states)])
        joined = join(base, read(fgls / f"{name}.csv"), ["harvey_fgls_12"])
        joined = join(joined, read(ada / f"{name}_predictions.csv"), ["ada_tuned"])
        scored = []
        for mask in masks:
            train, test = df[~mask], df[mask]
            assert set(test.state).isdisjoint(train.state)
            w, ols = test_weights(train, test)
            scored.append(fit_pcr(train, test).assign(weight=w, ols_check=ols))
        pred = join(joined, pd.concat(scored, ignore_index=True), ["pcr", "components", "weight", "ols_check"])
        np.testing.assert_allclose(pred["ols_12"], pred.pop("ols_check"), rtol=0, atol=1e-10)
        pred.to_csv(out/f"{name}_evaluation.csv",index=False)
        m=metrics(pred,name)
        all_metrics.append(m)
        print(name,"weight percentiles",np.quantile(pred.weight,[0,.1,.5,.9,1]),"effective n",pred.weight.sum()**2 / np.sum(pred.weight**2))
        print(m.to_string(index=False,float_format=lambda f:f"{f:.9f}"),flush=True)
    pd.concat(all_metrics,ignore_index=True).to_csv(out/"weighted_metrics.csv",index=False)

if __name__=="__main__":
    with threadpool_limits(1):
        main()
