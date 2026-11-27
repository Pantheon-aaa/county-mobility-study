"""State fixed effects, state-clustered inference, residual and sensitivity analyses."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import pearsonr
from statsmodels.stats.outliers_influence import variance_inflation_factor
from threadpoolctl import threadpool_limits
from prepare import ADDED_TERMS, FEATURES, EC, read_result, save, with_rucc_indicators


def design(data, columns):
    indicators = pd.get_dummies(data.state, prefix="state", drop_first=True, dtype=float)
    return sm.add_constant(pd.concat([data[columns].astype(float), indicators], axis=1), has_constant="add")


def fit(data, columns, weighted=False):
    matrix = design(data, columns)
    if weighted:
        model = sm.WLS(data["rank"], matrix, weights=data.child_weight)
    else:
        model = sm.OLS(data["rank"], matrix)
    return model.fit(cov_type="cluster", cov_kwds={"groups": data.state, "use_correction": True,
                     "df_correction": True}, use_t=True)


def estimate(model, term):
    ci = model.conf_int().loc[term]
    return dict(coef=model.params[term], se=model.bse[term], lo=ci.iloc[0], hi=ci.iloc[1],
                t=model.tvalues[term], p=model.pvalues[term])


def joint(model, terms):
    restriction = np.zeros((len(terms), len(model.params)))
    for row, term in enumerate(terms):
        restriction[row, model.params.index.get_loc(term)] = 1
    test = model.f_test(restriction)
    return dict(F=float(test.fvalue), df_num=float(test.df_num), df_den=float(test.df_denom), p=float(test.pvalue))


def analyze():
    data = with_rucc_indicators(read_result("analysis_sample"))
    audit = read_result("county_audit")
    features = FEATURES + [EC]
    summary, coefficients = [], []
    for name, cols in [("income_state", FEATURES[:1]), ("social_controls", FEATURES),
                       ("full", features), ("nine", features + ADDED_TERMS)]:
        m = fit(data, cols)
        summary.append(dict(model=name, n=len(data), states=data.state.nunique(), r2=m.rsquared,
                            adj_r2=m.rsquared_adj, sse=m.ssr))
        coefficients.extend(dict(model=name, term=t, **estimate(m,t)) for t in cols)
    save(pd.DataFrame(summary), "model_fit")
    save(pd.DataFrame(coefficients), "coefficients")
    full = fit(data, features)
    base = fit(data, FEATURES)
    statistics = [dict(test="four_social_controls", **joint(base, FEATURES[1:])),
                  dict(test="three_added_features", **joint(fit(data, features + ADDED_TERMS), ADDED_TERMS))]
    x = design(data, features)
    importance = []
    for term in features:
        reduced = fit(data, [col for col in features if col != term])
        iqr = data[term].quantile(.75) - data[term].quantile(.25)
        importance.append(dict(term=term, iqr=iqr, rank_change_iqr=full.params[term]*iqr,
                               partial_r2=1-full.ssr/reduced.ssr,
                               vif=variance_inflation_factor(x.to_numpy(), x.columns.get_loc(term))))
    save(pd.DataFrame(importance), "partial_r2_vif")
    influence = sm.OLS(data["rank"], x).fit().get_influence()
    obs = data[["fips","county","state","rank","rank_se","ec_county"]].copy()
    obs["fitted"], obs["resid"] = full.fittedvalues, full.resid
    obs["leverage"], obs["cook"] = influence.hat_matrix_diag, influence.cooks_distance[0]
    obs["studentized"] = influence.resid_studentized_internal
    obs["friend_pct"] = 50*data.ec_county
    obs["adjusted_friend_pct"] = sm.OLS(obs.friend_pct, design(data,FEATURES)).fit().resid
    obs["adjusted_rank"] = base.resid
    save(obs, "county_diagnostics")
    assert np.isclose(np.polyfit(obs.adjusted_friend_pct,obs.adjusted_rank,1)[0]*5,full.params[EC])
    d = obs.dropna(subset=["rank_se"]).copy()
    d["se_quartile"] = pd.qcut(d.rank_se, 4, labels=[1,2,3,4])
    save(d.groupby("se_quartile", observed=True).agg(n=("fips","size"), min_se=("rank_se","min"),
            max_se=("rank_se","max"), residual_sd=("resid","std"),
            rms_residual=("resid",lambda r: np.sqrt(np.mean(r**2)))).reset_index(), "residual_spread")
    centered = obs.fitted-obs.fitted.mean()
    aux = sm.OLS(obs.resid**2, sm.add_constant(pd.DataFrame({"fitted_c":centered,"square":centered**2}))).fit(
        cov_type="cluster", cov_kwds={"groups":data.state}, use_t=True)
    statistics.append(dict(test="variance_vs_fitted", **joint(aux, ["fitted_c","square"])))
    median = data[EC].median()
    piece = data.assign(hinge=(data[EC]-median).clip(lower=0))
    spline = fit(piece, features + ["hinge"])
    statistics.append(dict(test="slope_difference_at_median", **joint(spline, ["hinge"])))
    def slope_contrast(terms):
        c = np.array([int(t in terms) for t in spline.params.index])
        test = spline.t_test(c)
        return dict(coef=test.effect.item(), se=test.sd.item(), lo=test.conf_int()[0,0], hi=test.conf_int()[0,1])
    save(pd.DataFrame([dict(slope=key, knot_friend_pct=median*5, **slope_contrast(terms)) for key, terms in
                       [("below", [EC]),("above", [EC,"hinge"]),("difference",["hinge"])]]), "piecewise")
    save(pd.DataFrame(statistics), "joint_tests")
    common = audit.loc[audit.main & audit.score_sample]
    alternative = [("score" if t=="spending" else t) for t in features]
    loose = audit.dropna(subset=["rank"]+features)
    original = loose.loc[(loose.cov_fips==loose.social_fips) & (loose.cov_fips==loose.outcome_fips)]
    with_weights = data.loc[data.child_weight.gt(0)]
    specs = [("main",data,features,False), ("direct_match_as_planned",original,features,False),
             ("including_changed_boundaries",loose,features,False),
             ("weight_sample_equal",with_weights,features,False),("child_weights",with_weights,features,True),
             ("common_spending",common,features,False),("common_score",common,alternative,False),
             ("score_all_states",audit.loc[audit.score_sample],alternative,False)]
    top = obs.nlargest(5,"cook").fips
    unusual = data.loc[data.gini.gt(1),"fips"]
    for county in pd.unique(pd.concat([top,unusual])):
        specs.append(("drop_"+county,data.loc[data.fips.ne(county)],features,False))
    sensitivity = []
    for label, frame, cols, weighted in specs:
        if weighted:
            assert frame.child_weight.gt(0).all()
        m = fit(frame,cols,weighted)
        sensitivity.append(dict(spec=label,n=len(frame),states=frame.state.nunique(),**estimate(m,EC)))
    save(pd.DataFrame(sensitivity), "sensitivity")
    leave = []
    for state in sorted(data.state.unique()):
        m = fit(data.loc[data.state.ne(state)], features)
        leave.extend(dict(omitted=state, term=t, **estimate(m,t)) for t in features)
    save(pd.DataFrame(leave), "leave_state_coefficients")
    raw = sm.OLS(obs["rank"], sm.add_constant(data[[EC]])).fit(cov_type="cluster",
                 cov_kwds={"groups":data.state},use_t=True)
    save(pd.DataFrame([dict(spec="unadjusted",correlation=pearsonr(obs.friend_pct,obs["rank"]).statistic,
                            **estimate(raw,EC))]),"raw_association")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        analyze()
