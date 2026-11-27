"""Publication-grade figures for the refined study (PNG 300 dpi + vector PDF)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

from prepare import (
    EC,
    FEATURES_12,
    ROOT,
    build_path_a_matrix,
    read_result,
)

BLUE, TEAL, RED, GRAY, AMBER = "#0F4D92", "#2A7F7B", "#B23A3A", "#758797", "#C97B2B"
OUT = ROOT / "图"


def style():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next(
        (
            f
            for f in [
                "PingFang SC",
                "Hiragino Sans GB",
                "STHeiti",
                "Songti SC",
                "Microsoft YaHei",
                "Noto Sans SC",
                "Noto Sans CJK SC",
                "Arial Unicode MS",
            ]
            if f in fonts
        ),
        None,
    )
    if cjk is None:
        cjk = "DejaVu Sans"
    plt.rcParams.update(
        {
            "font.family": cjk,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 1.1,
            "axes.unicode_minus": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    OUT.mkdir(exist_ok=True)


def finish(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def bin_means(x, y, count=20):
    d = pd.DataFrame({"x": x, "y": y})
    return d.groupby(pd.qcut(d.x, count, duplicates="drop"), observed=True)[["x", "y"]].mean()


def fig01_association(diag):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), layout="constrained")
    panels = [
        ("friend_pct", "rank", "A  原始县际关联", "跨阶层好友占比（%）", "成年家庭收入排名（百分位点）"),
        (
            "adjusted_friend_pct",
            "adjusted_rank",
            "B  控制州固定效应与 11 项县域特征后",
            "好友占比扣除控制变量后的剩余值（百分点）",
            "收入排名扣除控制变量后的剩余值（百分位点）",
        ),
    ]
    for ax, (xx, yy, title, xlabel, ylabel) in zip(axes, panels):
        x, y = diag[xx], diag[yy]
        ax.scatter(x, y, s=8, alpha=0.18, c=GRAY, linewidths=0, rasterized=True, zorder=1)
        b = bin_means(x, y, 10)
        ax.scatter(b.x, b.y, s=34, facecolor="white", edgecolor=BLUE, linewidth=1.4, zorder=3)
        lo, hi = x.quantile([0.01, 0.99])
        xs = np.array([lo, hi])
        ax.plot(xs, np.polyval(np.polyfit(x, y, 1), xs), c=BLUE, lw=2.0, zorder=2)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.set_title(title, loc="left", pad=9)
    finish(fig, "01_县际收入差距")


def fig02_heteroscedasticity(diag):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), layout="constrained")

    # Top row: Residuals vs Fitted (OLS vs Harvey-FGLS)
    for ax, (fx, ry, title, col) in zip(
        axes[0],
        [
            ("m4_fitted", "m4_std_resid", "A  修正前：12 项朴素 OLS 标准化残差", RED),
            ("pa_harvey_fitted", "pa_harvey_std_resid", "B  修正后：路线 A + Harvey-FGLS 标准化残差", TEAL),
        ],
    ):
        x, y = diag[fx], diag[ry]
        ax.axhline(0, color="#424242", ls="--", lw=1)
        ax.scatter(x, y, s=7, alpha=0.18, c=GRAY, linewidths=0, rasterized=True)
        b = bin_means(x, y, 20)
        ax.plot(b.x, b.y, c=col, marker="o", ms=3.2, lw=1.8, label="分组均值趋势")
        ax.set(xlabel="拟合收入排名（百分位点）", ylabel="标准化残差", ylim=(-5.2, 5.2))
        ax.set_title(title, loc="left", pad=8)

    # Bottom row: Q-Q plots
    for ax, (ry, title, col) in zip(
        axes[1],
        [
            ("m4_std_resid", "C  修正前：OLS 残差正态 Q-Q 图", RED),
            ("pa_harvey_std_resid", "D  修正后：路线 A + Harvey-FGLS Q-Q 图", TEAL),
        ],
    ):
        vals = np.sort(diag[ry].to_numpy())
        theo = stats.norm.ppf((np.arange(1, len(vals) + 1) - 0.5) / len(vals))
        ax.scatter(theo, vals, s=8, alpha=0.35, c=col, linewidths=0, rasterized=True)
        lim = (-3.6, 3.6)
        ax.plot(lim, lim, color="#424242", ls="--", lw=1.2)
        ax.set(xlabel="标准正态理论分位数", ylabel="标准化残差样本分位数", xlim=(-3.8, 3.8), ylim=(-5.2, 5.2))
        ax.set_title(title, loc="left", pad=8)

    finish(fig, "02_异方差与残差修正对比")


def fig03_spline_and_interaction(sample):
    # Fit Path A with state FE to visualize EC spline curve and EC x single_mother interaction
    x_pa, _, _ = build_path_a_matrix(sample, sample)
    st_dum = pd.get_dummies(sample["state"], prefix="state", drop_first=True, dtype=float)
    x_fe = sm.add_constant(pd.concat([x_pa, st_dum], axis=1), has_constant="add")
    m = sm.OLS(sample["rank"], x_fe).fit()

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")

    # Left: EC nonlinear spline curve holding other covariates at sample mean
    ec_grid = np.linspace(sample[EC].quantile(0.02), sample[EC].quantile(0.98), 80)
    base_row = sample[FEATURES_12].mean()
    grid_df = pd.DataFrame([base_row] * len(ec_grid))
    grid_df[EC] = ec_grid
    _, x_grid, _ = build_path_a_matrix(sample, grid_df)
    x_grid_fe = pd.DataFrame(0.0, index=range(len(ec_grid)), columns=x_fe.columns)
    x_grid_fe["const"] = 1.0
    x_grid_fe[x_grid.columns] = x_grid.to_numpy()
    # Center state intercept at average state effect
    for col in st_dum.columns:
        x_grid_fe[col] = st_dum[col].mean()
    pred_mean = m.predict(x_grid_fe)
    cov = m.cov_params().to_numpy()
    se = np.sqrt(np.einsum("ij,jk,ik->i", x_grid_fe.to_numpy(), cov, x_grid_fe.to_numpy()))
    friend_pct = ec_grid * 5.0

    axes[0].fill_between(friend_pct, pred_mean - 1.96 * se, pred_mean + 1.96 * se, color=BLUE, alpha=0.16)
    axes[0].plot(friend_pct, pred_mean, color=BLUE, lw=2.2, label="自然三次样条拟合")
    axes[0].set(xlabel="跨阶层好友占比（%）", ylabel="预期成年家庭收入排名（百分位点）")
    axes[0].set_title("A  跨阶层友谊的非线性边际曲线", loc="left", pad=9)

    # Right: EC curve stratified by single_mother quantiles (P15, P50, P85)
    for q_val, label, col, ls in [
        (0.15, "低单亲占比县（P15）", TEAL, "-"),
        (0.50, "中等单亲占比县（P50）", BLUE, "--"),
        (0.85, "高单亲占比县（P85）", RED, "-."),
    ]:
        gdf = grid_df.copy()
        gdf["single_mother"] = sample["single_mother"].quantile(q_val)
        _, xg, _ = build_path_a_matrix(sample, gdf)
        xfe = pd.DataFrame(0.0, index=range(len(ec_grid)), columns=x_fe.columns)
        xfe["const"] = 1.0
        xfe[xg.columns] = xg.to_numpy()
        for c in st_dum.columns:
            xfe[c] = st_dum[c].mean()
        axes[1].plot(friend_pct, m.predict(xfe), color=col, lw=2.1, ls=ls, label=label)
    axes[1].set(xlabel="跨阶层好友占比（%）", ylabel="预期成年家庭收入排名（百分位点）")
    axes[1].set_title("B  单亲家庭占比对友谊效应的调节作用", loc="left", pad=9)
    axes[1].legend(loc="upper left", fontsize=9.5)

    finish(fig, "03_样条非线性与交互机制")


def fig04_prediction_and_ci(intervals, paired):
    loso = intervals.loc[(intervals.scheme == "leave_one_state_out") & (intervals.metric == "MAE")].copy()
    order = [
        ("ols_12", "朴素 OLS（12 项）", GRAY),
        ("ridge_12", "朴素 Ridge（12 项）", GRAY),
        ("lasso_12", "朴素 Lasso（12 项）", GRAY),
        ("pathA_ols", "路线 A：精修 OLS", BLUE),
        ("pathA_dl_fgls", "路线 A：DL-FGLS", BLUE),
        ("pathA_harvey_fgls", "路线 A：Harvey-FGLS", BLUE),
        ("pathB_ridge", "路线 B：样条+全交互 Ridge", TEAL),
        ("pathB_lasso", "路线 B：样条+全交互 Lasso", TEAL),
        ("tree_12", "HistGBR（12 项）", AMBER),
        ("xgb_12", "XGBoost（12 项）", RED),
    ]
    loso = loso.set_index("model")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), layout="constrained", width_ratios=[1.05, 1.1])

    # Panel A: MAE with 95% CI
    ys = np.arange(len(order))
    for i, (key, label, col) in enumerate(order):
        r = loso.loc[key]
        axes[0].plot([r["lower"], r["upper"]], [i, i], color=col, lw=2.0, alpha=0.65)
        axes[0].scatter(r["estimate"], i, color=col, s=46, zorder=3)
        axes[0].annotate(f"{r['estimate']:.3f}", (r["upper"], i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.8, color=col)
    axes[0].set(yticks=ys, yticklabels=[o[1] for o in order], xlabel="留州预测 MAE（收入排名点，越小越好）")
    axes[0].set_xlim(1.78, 2.78)
    axes[0].invert_yaxis()
    axes[0].set_title("A  留一州预测 MAE 与 95% 区间", loc="left", pad=9)

    # Panel B: Paired MAE difference (Model - XGBoost); crossing 0 means no significant ML gain
    sub = paired.loc[
        (paired.scheme == "leave_one_state_out") & (paired.comparison == "xgb_12") & (paired.metric == "MAE")
    ].set_index("reference")
    lin_order = [o for o in order if o[0] not in ("tree_12", "xgb_12")]
    ys_b = np.arange(len(lin_order))
    axes[1].axvline(0, color="#333333", ls="--", lw=1.2)
    for i, (key, label, col) in enumerate(lin_order):
        r = sub.loc[key]
        if r["upper"] < 0:
            c_use, tag = BLUE, "< 0（线性更优）"
        elif r["crosses_zero"]:
            c_use, tag = TEAL, "跨 0"
        else:
            c_use, tag = RED, "> 0"
        axes[1].plot([r["lower"], r["upper"]], [i, i], color=c_use, lw=2.2, alpha=0.82)
        axes[1].scatter(r["gain"], i, color=c_use, s=48, zorder=3)
        axes[1].annotate(f"{r['gain']:+.3f} ({tag})", (r["upper"], i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.8, color=c_use)
    axes[1].set(yticks=ys_b, yticklabels=[o[1] for o in lin_order], xlabel="XGBoost 相对线性模型的 MAE 降幅（点）")
    axes[1].set_xlim(-0.16, 0.45)
    axes[1].invert_yaxis()
    axes[1].set_title("B  XGBoost 相对线性模型的配对增量（95% 区间）", loc="left", pad=9)

    finish(fig, "04_留州预测与增量区间")


def fig05_quantile(qr, coefs):
    ec_qr = qr.loc[qr.term == EC].sort_values("tau")
    ols_ec = coefs.loc[(coefs.model == "M4_pool12_ols") & (coefs.term == EC)].iloc[0]
    dl_ec = coefs.loc[(coefs.model == "M4_pool12_dl_fgls") & (coefs.term == EC)].iloc[0]

    fig, ax = plt.subplots(figsize=(6.4, 4.0), layout="constrained")
    ax.axhspan(ols_ec["lo"], ols_ec["hi"], color=GRAY, alpha=0.16, label="OLS 95% 区间")
    ax.axhline(ols_ec["coef"], color=GRAY, ls="--", lw=1.4, label=f"OLS 均值斜率（{ols_ec['coef']:.2f}）")
    ax.axhline(dl_ec["coef"], color=TEAL, ls=":", lw=1.6, label=f"DL-FGLS 斜率（{dl_ec['coef']:.2f}）")

    taus = ec_qr["tau"].to_numpy()
    ax.errorbar(
        taus,
        ec_qr["coef"],
        yerr=[ec_qr["coef"] - ec_qr["lo"], ec_qr["hi"] - ec_qr["coef"]],
        fmt="o-",
        color=BLUE,
        lw=2.0,
        ms=6,
        capsize=4,
        label="分位数回归（95% 区间）",
    )
    ax.set(
        xticks=[0.25, 0.50, 0.75],
        xticklabels=["P25（低流动县）", "P50（中位县）", "P75（高流动县）"],
        xlabel="条件收入排名分位点 τ",
        ylabel="好友占比高 5 个百分点对应的排名差（点）",
    )
    ax.set_title("跨阶层友谊效应在不同流动性分位点上的稳健性", loc="left", pad=9)
    ax.legend(loc="lower right", fontsize=9)
    finish(fig, "05_分位数回归效应")


def make_all():
    style()
    sample = read_result("analysis_sample").sort_values("fips").reset_index(drop=True)
    diag = read_result("county_diagnostics")
    intervals = read_result("prediction_intervals")
    paired = read_result("paired_improvement_intervals")
    qr = read_result("quantile_regression")
    coefs = read_result("coefficients")

    fig01_association(diag)
    fig02_heteroscedasticity(diag)
    fig03_spline_and_interaction(sample)
    fig04_prediction_and_ci(intervals, paired)
    fig05_quantile(qr, coefs)
    print("Generated all 5 figures (PNG + PDF).")


if __name__ == "__main__":
    make_all()
