"""Nested state-FE regression, diagnostics, three-layer heteroscedasticity FGLS, quantile regression, and sensitivity."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from threadpoolctl import threadpool_limits

from prepare import (
    EC,
    FEATURES_6,
    FEATURES_12,
    FEATURES_ADDED,
    FEATURES_BASE,
    build_path_a_matrix,
    read_result,
    save,
)


def add_state_fe(x_df, states):
    indicators = pd.get_dummies(states, prefix="state", drop_first=True, dtype=float)
    return sm.add_constant(pd.concat([x_df.astype(float), indicators], axis=1), has_constant="add")


def fit_clustered(y, x_mat, states, weights=None):
    model = sm.OLS(y, x_mat) if weights is None else sm.WLS(y, x_mat, weights=weights)
    return model.fit(
        cov_type="cluster",
        cov_kwds={"groups": states, "use_correction": True, "df_correction": True},
        use_t=True,
    )


def estimate_term(model, term):
    ci = model.conf_int().loc[term]
    return dict(
        coef=float(model.params[term]),
        se=float(model.bse[term]),
        lo=float(ci.iloc[0]),
        hi=float(ci.iloc[1]),
        t=float(model.tvalues[term]),
        p=float(model.pvalues[term]),
    )


def joint_f(model, terms):
    restriction = np.zeros((len(terms), len(model.params)))
    for i, term in enumerate(terms):
        restriction[i, model.params.index.get_loc(term)] = 1.0
    test = model.f_test(restriction)
    return dict(F=float(test.fvalue), df_num=float(test.df_num), df_den=float(test.df_denom), p=float(test.pvalue))


def dl_weights(resid, s2, n, k):
    """Hanushek (1974) / DerSimonian-Laird two-component variance FGLS weights."""
    tau2 = max(0.0, (float(np.sum(resid ** 2)) - float(np.sum(s2)) * (n - k) / n) / (n - k))
    w = 1.0 / (tau2 + s2)
    return w, tau2


def harvey_weights(resid, fitted, s2):
    """Harvey (1976) multiplicative auxiliary variance FGLS combining log(s2) and fitted curvature."""
    fc = fitted - fitted.mean()
    z = sm.add_constant(np.column_stack([np.log(s2), fc, fc ** 2]))
    aux = sm.OLS(np.log(resid ** 2 + 1e-4), z).fit()
    raw_var = np.exp(aux.fittedvalues)
    # Bias-correction scale factor so E[r^2 / sigma_hat^2] = 1
    scale = float(np.mean((resid ** 2) / raw_var))
    sigma2_hat = raw_var * scale
    return 1.0 / sigma2_hat, aux


def het_diagnostics(name, resid, fitted, s2, states, weights=None):
    std_r = resid / np.sqrt(np.mean(resid ** 2)) if weights is None else resid * np.sqrt(weights)
    fc = fitted - fitted.mean()
    aux = sm.OLS(std_r ** 2, sm.add_constant(pd.DataFrame({"fc": fc, "fc2": fc ** 2}))).fit(
        cov_type="cluster", cov_kwds={"groups": states, "use_correction": True, "df_correction": True}, use_t=True
    )
    ft = joint_f(aux, ["fc", "fc2"])
    q = pd.qcut(np.sqrt(s2), 4, labels=[1, 2, 3, 4])
    q_rms = [float(np.sqrt(np.mean(std_r[np.asarray(q == i)] ** 2))) for i in [1, 2, 3, 4]]
    return dict(
        model=name,
        var_vs_fitted_F=ft["F"],
        var_vs_fitted_p=ft["p"],
        q1_std_rms=q_rms[0],
        q2_std_rms=q_rms[1],
        q3_std_rms=q_rms[2],
        q4_std_rms=q_rms[3],
        q4_to_q1_ratio=q_rms[3] / q_rms[0],
        resid_skew=float(stats.skew(std_r)),
        resid_kurt=float(stats.kurtosis(std_r)),
    )


def analyze():
    data = read_result("analysis_sample").sort_values("fips").reset_index(drop=True)
    audit = read_result("county_audit")
    y = data["rank"]
    s2 = (data["rank_se"].to_numpy()) ** 2
    states = data["state"]

    # 1. Nested linear models (M1 - M4)
    summary, coef_rows = [], []
    nested_specs = [
        ("M1_income_state", FEATURES_BASE[:1]),
        ("M2_base5", FEATURES_BASE),
        ("M3_base6_ec", FEATURES_6),
        ("M4_pool12_ols", FEATURES_12),
    ]
    models = {}
    for name, cols in nested_specs:
        x_mat = add_state_fe(data[cols], states)
        m = fit_clustered(y, x_mat, states)
        models[name] = (m, x_mat)
        summary.append(
            dict(
                model=name,
                n=len(data),
                states=states.nunique(),
                p_features=len(cols),
                r2=float(m.rsquared),
                adj_r2=float(m.rsquared_adj),
                rmse=float(np.sqrt(m.mse_resid)),
                sse=float(m.ssr),
            )
        )
        for t in cols:
            coef_rows.append(dict(model=name, term=t, **estimate_term(m, t)))

    # 2. Path A (Splines + Interactions) with OLS, DL-FGLS, Harvey-FGLS
    x_pa_df, _, pa_groups = build_path_a_matrix(data, data)
    x_pa_fe = add_state_fe(x_pa_df, states)
    m_pa_ols = fit_clustered(y, x_pa_fe, states)
    w_dl, tau2_pa = dl_weights(m_pa_ols.resid.to_numpy(), s2, len(data), x_pa_fe.shape[1])
    m_pa_dl = fit_clustered(y, x_pa_fe, states, weights=w_dl)
    w_harvey, aux_harvey = harvey_weights(m_pa_ols.resid.to_numpy(), m_pa_ols.fittedvalues.to_numpy(), s2)
    m_pa_harvey = fit_clustered(y, x_pa_fe, states, weights=w_harvey)

    # Also compute DL-FGLS on M4_pool12 for clean linear EC coefficient comparison
    m4_ols, x_m4 = models["M4_pool12_ols"]
    w_dl_m4, tau2_m4 = dl_weights(m4_ols.resid.to_numpy(), s2, len(data), x_m4.shape[1])
    m4_dl = fit_clustered(y, x_m4, states, weights=w_dl_m4)
    for t in FEATURES_12:
        coef_rows.append(dict(model="M4_pool12_dl_fgls", term=t, **estimate_term(m4_dl, t)))

    for name, m_obj in [
        ("M5_pathA_ols", m_pa_ols),
        ("M6_pathA_dl_fgls", m_pa_dl),
        ("M7_pathA_harvey_fgls", m_pa_harvey),
    ]:
        # Unweighted R2 on original Y scale for apples-to-apples comparison
        yhat = m_obj.fittedvalues.to_numpy()
        sse_orig = float(np.sum((y.to_numpy() - yhat) ** 2))
        sst = float(np.sum((y.to_numpy() - y.mean()) ** 2))
        r2_orig = 1.0 - sse_orig / sst
        p_tot = x_pa_fe.shape[1] - 1
        adj_r2_orig = 1.0 - (1.0 - r2_orig) * (len(data) - 1) / (len(data) - p_tot - 1)
        summary.append(
            dict(
                model=name,
                n=len(data),
                states=states.nunique(),
                p_features=x_pa_df.shape[1],
                r2=r2_orig,
                adj_r2=adj_r2_orig,
                rmse=float(np.sqrt(sse_orig / (len(data) - x_pa_fe.shape[1]))),
                sse=sse_orig,
            )
        )
        for t in x_pa_df.columns:
            coef_rows.append(dict(model=name, term=t, **estimate_term(m_obj, t)))

    save(pd.DataFrame(summary), "model_fit")
    save(pd.DataFrame(coef_rows), "coefficients")

    # 3. Joint F-tests (Nested mechanism verification)
    joint_rows = [
        dict(test="added_6_principled_controls", **joint_f(m4_ols, FEATURES_ADDED)),
        dict(test="pathA_all_spline_nonlinearity", **joint_f(m_pa_ols, pa_groups["all_nonlinear"])),
        dict(test="pathA_5_interactions_ols", **joint_f(m_pa_ols, pa_groups["interactions"])),
        dict(test="pathA_5_interactions_dl_fgls", **joint_f(m_pa_dl, pa_groups["interactions"])),
        dict(test="pathA_5_interactions_harvey_fgls", **joint_f(m_pa_harvey, pa_groups["interactions"])),
    ]
    for key, terms in pa_groups.items():
        if key.startswith("spline_"):
            joint_rows.append(dict(test=f"pathA_{key}", **joint_f(m_pa_ols, terms)))
    save(pd.DataFrame(joint_rows), "joint_tests")

    # 4. Partial R2 & VIF on 12-feature linear model
    x_m4_np = x_m4.to_numpy()
    imp_rows = []
    for term in FEATURES_12:
        reduced = fit_clustered(y, add_state_fe(data[[c for c in FEATURES_12 if c != term]], states), states)
        iqr = float(data[term].quantile(0.75) - data[term].quantile(0.25))
        imp_rows.append(
            dict(
                term=term,
                iqr=iqr,
                rank_change_iqr=float(m4_ols.params[term] * iqr),
                partial_r2=float(1.0 - m4_ols.ssr / reduced.ssr),
                vif=float(variance_inflation_factor(x_m4_np, x_m4.columns.get_loc(term))),
            )
        )
    save(pd.DataFrame(imp_rows), "partial_r2_vif")

    # 5. Heteroscedasticity comparison (before vs after mean refinement & FGLS)
    het_rows = [
        het_diagnostics("M4_pool12_ols", m4_ols.resid.to_numpy(), m4_ols.fittedvalues.to_numpy(), s2, states, None),
        het_diagnostics("M5_pathA_ols", m_pa_ols.resid.to_numpy(), m_pa_ols.fittedvalues.to_numpy(), s2, states, None),
        het_diagnostics("M6_pathA_dl_fgls", m_pa_dl.resid.to_numpy(), m_pa_dl.fittedvalues.to_numpy(), s2, states, w_dl),
        het_diagnostics("M7_pathA_harvey_fgls", m_pa_harvey.resid.to_numpy(), m_pa_harvey.fittedvalues.to_numpy(), s2, states, w_harvey),
    ]
    het_df = pd.DataFrame(het_rows)
    het_df["tau2_est"] = [np.nan, tau2_pa, tau2_pa, np.nan]
    save(het_df, "heteroscedasticity_comparison")

    # Save county-level diagnostics for plotting (OLS vs Harvey/DL FGLS)
    m_base_no_ec = fit_clustered(y, add_state_fe(data[FEATURES_BASE + FEATURES_ADDED], states), states)
    adj_friend = sm.OLS(50.0 * data.ec_county, add_state_fe(data[FEATURES_BASE + FEATURES_ADDED], states)).fit().resid
    diag = data[["fips", "county", "state", "rank", "rank_se", "ec_county", "single_mother", "log_pop_density", "log_income", "rel_tot"]].copy()
    diag["friend_pct"] = 50.0 * data.ec_county
    diag["adjusted_friend_pct"] = adj_friend
    diag["adjusted_rank"] = m_base_no_ec.resid
    diag["m4_fitted"] = m4_ols.fittedvalues
    diag["m4_resid"] = m4_ols.resid
    diag["m4_std_resid"] = m4_ols.resid / np.sqrt(np.mean(m4_ols.resid ** 2))
    diag["pa_ols_fitted"] = m_pa_ols.fittedvalues
    diag["pa_ols_resid"] = m_pa_ols.resid
    diag["pa_dl_fitted"] = m_pa_dl.fittedvalues
    diag["pa_dl_std_resid"] = m_pa_dl.resid * np.sqrt(w_dl)
    diag["pa_harvey_fitted"] = m_pa_harvey.fittedvalues
    diag["pa_harvey_std_resid"] = m_pa_harvey.resid * np.sqrt(w_harvey)
    save(diag, "county_diagnostics")

    # 6. Quantile Regression (tau = 0.25, 0.50, 0.75) on 12-feature linear model + State FE
    qr_rows = []
    for tau in [0.25, 0.50, 0.75]:
        qr = sm.QuantReg(y, x_m4).fit(q=tau, max_iter=3000)
        for term in FEATURES_12:
            ci = qr.conf_int().loc[term]
            qr_rows.append(
                dict(
                    tau=tau,
                    pseudo_r2=float(qr.prsquared),
                    term=term,
                    coef=float(qr.params[term]),
                    se=float(qr.bse[term]),
                    lo=float(ci.iloc[0]),
                    hi=float(ci.iloc[1]),
                    p=float(qr.pvalues[term]),
                )
            )
    save(pd.DataFrame(qr_rows), "quantile_regression")

    # 7. Sensitivity checks on 12-feature model (EC slope stability)
    sens_rows = []
    specs = [
        ("main_12_ols", data, FEATURES_12, None),
        ("main_12_dl_fgls", data, FEATURES_12, w_dl_m4),
        ("drop_gini_gt_1", data.loc[data.gini.le(1)], FEATURES_12, None),
        ("replace_gini_with_gini99", data.dropna(subset=["gini99"]), [("gini99" if c == "gini" else c) for c in FEATURES_12], None),
        ("child_weighted_wls", data.loc[data.child_weight.gt(0)], FEATURES_12, "child"),
        ("score_all_50_states", audit.loc[audit.score_sample], [("score" if c == "spending" else c) for c in FEATURES_12], None),
    ]
    for label, frame, cols, w_opt in specs:
        xm = add_state_fe(frame[cols], frame["state"])
        w = frame["child_weight"].to_numpy() if isinstance(w_opt, str) and w_opt == "child" else w_opt
        m = fit_clustered(frame["rank"], xm, frame["state"], weights=w)
        sens_rows.append(dict(spec=label, n=len(frame), states=frame.state.nunique(), **estimate_term(m, EC)))
    save(pd.DataFrame(sens_rows), "sensitivity")

    print(f"Regression & diagnostics done. M4 AdjR2={m4_ols.rsquared_adj:.4f}, M5 PathA AdjR2={summary[4]['adj_r2']:.4f}, Harvey F={het_rows[3]['var_vs_fitted_F']:.2f} (p={het_rows[3]['var_vs_fitted_p']:.3f})")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        analyze()
