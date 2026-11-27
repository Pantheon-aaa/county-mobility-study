"""Validate raw tables (read-only from original folder) and build the refined 12-feature sample."""
from pathlib import Path
import hashlib
import re
import unicodedata
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_RAW_CANDIDATES = [
    ROOT.parent / "数据" / "原始",
    ROOT.parent / "county-mobility-study-main" / "数据" / "原始",
]
RAW = next((p for p in _RAW_CANDIDATES if p.exists()), _RAW_CANDIDATES[0])
RESULT = ROOT / "结果"

EC = "ec_per_5pp"
FEATURES_BASE = ["log_income", "spending", "gini", "segregation", "single_mother"]
FEATURES_ADDED = [
    "labor_force_pct_age16plus_2000",
    "cs_elf_ind_man",
    "cs00_seg_inc",
    "rel_tot",
    "bachelors_pct_age25plus_1990",
    "log_pop_density",
]
FEATURES_6 = FEATURES_BASE + [EC]
FEATURES_12 = FEATURES_BASE + [EC] + FEATURES_ADDED

# Path A: diagnostic & theory-driven splines and interactions
SPLINE_VARS = ["ec_per_5pp", "single_mother", "log_pop_density", "rel_tot", "log_income"]
INTERACTION_PAIRS = [
    ("ec_per_5pp", "single_mother"),
    ("ec_per_5pp", "log_income"),
    ("ec_per_5pp", "log_pop_density"),
    ("single_mother", "log_pop_density"),
    ("ec_per_5pp", "rel_tot"),
]

HASHES = {
    "usda_education.csv": "4348b20e6f3ed96265b191443cffb7366f6bc3a73f7cba49c5a41e748dae2b7b",
    "county_outcomes_simple.dta": "18c4a709530cc9e340932ca4a93278996603447dd625d4eaf2e0a50a2ff92d89",
    "social_capital_county.csv": "69de384096214aad20d0739d522b3731d6fa9bee5cff32c66eb5df89b8fb3828",
    "online_table4.dta": "f40e26f0ce6decb5cbe9b2288e02958bb8ff4ffecb3a729b3f2e2d3d90a7aaaf",
}
RENAMES = {"02270": "02158", "46113": "46102"}
EVENTS = [
    ("1990 Denali creation", "02068 02290 02240"),
    ("1992 Yakutat split", "02231 02232 02282"),
    ("1997 Yellowstone National Park annexation", "30113 30031 30067"),
    ("1995 South Boston annexation", "51780 51083"),
    ("1990s Florida boundary correction", "12037 12045"),
    ("1997 Takoma Park transfer", "24031 24033"),
    ("1990s North Carolina boundary correction", "37031 37049"),
    ("1994 Waynesboro annexation", "51015 51820"),
    ("1993 Bedford annexation", "51019 51515"),
    ("1991/1994 Fairfax annexation", "51059 51600"),
    ("1990 Manassas Park annexation", "51153 51685"),
    ("1995 Franklin annexation", "51175 51620"),
    ("2007 Skagway split", "02232 02105 02230"),
    ("2008 Wrangell/Ketchikan reorganization", "02280 02201 02275 02195 02198 02130"),
    ("2001 Broomfield creation", "08014 08001 08013 08059 08123"),
    ("2001 Clifton Forge annexation", "51560 51005"),
    ("2007 York/Newport News exchange", "51199 51700"),
    ("2013 Petersburg reorganization", "02105 02195 02198"),
    ("2013 Bedford city merger", "51515 51019"),
    ("2019 Valdez-Cordova split", "02261 02063 02066"),
]


def save(table, name):
    RESULT.mkdir(exist_ok=True)
    table.to_csv(RESULT / f"{name}.csv", index=False, encoding="utf-8-sig")


def read_result(name):
    codes = ["fips", "state", "outcome_fips", "social_fips", "cov_fips", "cov_fips_1990"]
    return pd.read_csv(RESULT / f"{name}.csv", dtype=dict.fromkeys(codes, str))


def natural_spline_basis(x, knots):
    """Natural cubic spline basis with linear extrapolation beyond boundary knots."""
    k = np.asarray(knots, dtype=float)
    def d(u, kj, km):
        return (np.maximum(0.0, u - kj) ** 3 - np.maximum(0.0, u - km) ** 3) / (km - kj)
    cols = [np.asarray(x, dtype=float)]
    for j in range(len(k) - 2):
        cols.append(d(x, k[j], k[-1]) - d(x, k[-2], k[-1]))
    return np.column_stack(cols)


def build_path_a_matrix(train_df, test_df=None):
    """Build diagnostic & theory-driven design matrix strictly fit on train_df."""
    if test_df is None:
        test_df = train_df
    mu = train_df[FEATURES_12].mean()
    sd = train_df[FEATURES_12].std().replace(0, 1.0)
    z_tr = (train_df[FEATURES_12] - mu) / sd
    z_te = (test_df[FEATURES_12] - mu) / sd

    tr_cols, te_cols, names, groups = [], [], [], {}
    for col in FEATURES_12:
        if col in SPLINE_VARS:
            knots = np.quantile(z_tr[col].to_numpy(), [0.05, 0.35, 0.65, 0.95])
            b_tr = natural_spline_basis(z_tr[col].to_numpy(), knots)
            b_te = natural_spline_basis(z_te[col].to_numpy(), knots)
            col_names = [col] + [f"{col}_ns{i}" for i in range(1, b_tr.shape[1])]
            tr_cols.append(b_tr)
            te_cols.append(b_te)
            names.extend(col_names)
            groups[f"spline_{col}"] = col_names[1:]
        else:
            tr_cols.append(z_tr[col].to_numpy()[:, None])
            te_cols.append(z_te[col].to_numpy()[:, None])
            names.append(col)

    inter_names = []
    for a, b in INTERACTION_PAIRS:
        name = f"{a}_x_{b}"
        tr_cols.append((z_tr[a] * z_tr[b]).to_numpy()[:, None])
        te_cols.append((z_te[a] * z_te[b]).to_numpy()[:, None])
        names.append(name)
        inter_names.append(name)
    groups["interactions"] = inter_names
    groups["all_nonlinear"] = [n for k, v in groups.items() if k.startswith("spline_") for n in v]

    return (
        pd.DataFrame(np.hstack(tr_cols), columns=names, index=train_df.index),
        pd.DataFrame(np.hstack(te_cols), columns=names, index=test_df.index),
        groups,
    )


def build_path_b_matrix(train_df, test_df=None):
    """Build semi-automated spline + full pairwise interaction matrix strictly fit on train_df."""
    if test_df is None:
        test_df = train_df
    mu = train_df[FEATURES_12].mean()
    sd = train_df[FEATURES_12].std().replace(0, 1.0)
    z_tr = (train_df[FEATURES_12] - mu) / sd
    z_te = (test_df[FEATURES_12] - mu) / sd

    tr_cols, te_cols, names = [], [], []
    # Natural cubic spline (4 knots -> 3 df) for every continuous feature
    for col in FEATURES_12:
        knots = np.quantile(z_tr[col].to_numpy(), [0.05, 0.35, 0.65, 0.95])
        if np.unique(knots).size == 4:
            b_tr = natural_spline_basis(z_tr[col].to_numpy(), knots)
            b_te = natural_spline_basis(z_te[col].to_numpy(), knots)
            tr_cols.append(b_tr)
            te_cols.append(b_te)
            names.extend([col] + [f"{col}_ns{i}" for i in range(1, b_tr.shape[1])])
        else:
            tr_cols.append(z_tr[col].to_numpy()[:, None])
            te_cols.append(z_te[col].to_numpy()[:, None])
            names.append(col)

    # All pairwise interactions (12*11/2 = 66 terms)
    for i in range(len(FEATURES_12)):
        for j in range(i + 1, len(FEATURES_12)):
            a, b = FEATURES_12[i], FEATURES_12[j]
            tr_cols.append((z_tr[a] * z_tr[b]).to_numpy()[:, None])
            te_cols.append((z_te[a] * z_te[b]).to_numpy()[:, None])
            names.append(f"{a}_x_{b}")

    return (
        np.hstack(tr_cols),
        np.hstack(te_cols),
        names,
    )


def compare_name(name):
    ascii_text = unicodedata.normalize("NFKD", name.lower()).encode("ascii", "ignore").decode()
    return re.sub("[^a-z]", "", re.sub(r"\b(county|city)$", "", ascii_text.strip()))


def prepare():
    RESULT.mkdir(exist_ok=True)
    for filename, expected in HASHES.items():
        if hashlib.sha256((RAW / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source hash mismatch: {filename}")

    outcome = pd.read_stata(RAW / "county_outcomes_simple.dta")
    outcome = outcome.loc[(outcome.state < 57) & (outcome.state != 11)].copy()
    outcome["outcome_fips"] = (outcome.state * 1000 + outcome.county).astype(int).astype(str).str.zfill(5)
    outcome["rank"] = 100 * outcome.kfr_pooled_pooled_p25
    outcome["rank_se"] = 100 * outcome.kfr_pooled_pooled_p25_se
    outcome = outcome.rename(columns={"pooled_pooled_count": "child_weight"})
    outcome = outcome[["outcome_fips", "rank", "rank_se", "child_weight", "cz"]]

    social = pd.read_csv(RAW / "social_capital_county.csv", dtype={"county": str})
    social["social_fips"] = social.county.str.zfill(5)
    social[EC] = social.ec_county / 0.10
    social = social[["social_fips", "county_name", "ec_county", EC]].rename(columns={"county_name": "social_name"})

    cov_map = {
        "cty2000": "cov_fips",
        "cty1990": "cov_fips_1990",
        "county_name": "cov_name",
        "stateabbrv": "state",
        "hhinc00": "income",
        "ccd_exp_tot": "spending",
        "gini": "gini",
        "gini99": "gini99",
        "cs_fam_wkidsinglemom": "single_mother",
        "cs_race_theil_2000": "segregation",
        "cs00_seg_inc": "cs00_seg_inc",
        "cs_elf_ind_man": "cs_elf_ind_man",
        "rel_tot": "rel_tot",
        "log_pop_density": "log_pop_density",
        "score_r": "score",
        "cty_pop2000": "population2000",
    }
    cov = pd.read_stata(RAW / "online_table4.dta", columns=[*cov_map, "cs_labforce"]).rename(columns=cov_map)
    cov["labor_force_pct_age16plus_2000"] = 100 * cov.pop("cs_labforce").astype(float)
    for key in ["cov_fips", "cov_fips_1990"]:
        cov[key] = cov[key].astype(int).astype(str).str.zfill(5)
    cov["log_income"] = np.log(cov.income)

    for frame, key in [(outcome, "outcome_fips"), (social, "social_fips"), (cov, "cov_fips")]:
        frame["fips"] = frame[key].replace(RENAMES)
        assert frame.fips.is_unique and frame.fips.str.fullmatch(r"\d{5}").all()

    merged = (
        outcome.merge(social, on="fips", how="outer", validate="1:1")
        .merge(cov, on="fips", how="outer", validate="1:1")
    )
    a = merged.loc[(merged.fips.str[:2] < "57") & (merged.fips.str[:2] != "11")].sort_values("fips").copy()
    a["boundary_event"] = a.fips.map(lambda f: " | ".join(ev for ev, codes in EVENTS if f in codes.split()))
    a["county"] = a.cov_name.fillna(a.social_name.str.split(",").str[0])

    # Attach 1990 USDA bachelor's share
    edu = pd.read_csv(RAW / "usda_education.csv", dtype={"FIPS Code": str}, encoding="cp1252")
    edu = edu.loc[edu.Attribute.eq("Percent of adults with a bachelor's degree or higher, 1990")]
    edu = edu.rename(columns={"FIPS Code": "fips", "Value": "bachelors_pct_age25plus_1990", "State": "edu_state"})
    edu["fips"] = edu.fips.str.zfill(5)
    a = a.merge(edu[["fips", "bachelors_pct_age25plus_1990", "edu_state"]], on="fips", how="left", validate="1:1")

    geo_ok = a.boundary_event.eq("")
    have_y = a["rank"].notna()
    paired = have_y & a[EC].notna()
    joined = paired & a.cov_fips.notna()
    complete = a[FEATURES_12].notna().all(axis=1)
    a["main"] = joined & geo_ok & complete
    a["score_sample"] = joined & geo_ok & a[
        [("score" if c == "spending" else c) for c in FEATURES_12]
    ].notna().all(axis=1)

    sample = a.loc[a.main].copy()
    assert len(sample) == 2962 and sample.state.nunique() == 49
    assert sample["edu_state"].str.strip().eq(sample.state).all()
    assert sample[FEATURES_12 + ["rank", "rank_se"]].notna().all().all()
    sample = sample.drop(columns=["edu_state"])

    stages = [
        ("Outcome observed", have_y),
        ("Outcome and EC", paired),
        ("Three-table match after recodes", joined),
        ("Stable boundaries with three tables", joined & geo_ok),
        ("Final 12-feature sample", a.main),
        ("Score sensitivity sample (50 states)", a.score_sample),
    ]
    save(
        pd.DataFrame([
            {"stage": name, "counties": int(mask.sum()), "state_units": int(a.loc[mask, "fips"].str[:2].nunique())}
            for name, mask in stages
        ]),
        "sample_flow",
    )
    save(sample, "analysis_sample")
    save(a, "county_audit")
    print(f"Prepared analysis_sample: {len(sample)} counties across {sample.state.nunique()} states, 12 continuous features.")


if __name__ == "__main__":
    prepare()
