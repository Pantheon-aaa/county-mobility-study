"""Validate original data, harmonize county identifiers and save the audit trail."""
from pathlib import Path
import hashlib
import re
import unicodedata
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "数据" / "原始"
RESULT = ROOT / "结果"
FEATURES = ["log_income", "spending", "gini", "segregation", "single_mother"]
EC = "ec_per_5pp"
EDUCATION = "bachelors_pct_age25plus_1990"
LABOR = "labor_force_pct_age16plus_2000"
RUCC = "rucc_1993"
RUCC_DUMMIES = [f"rucc_level_{code}" for code in range(1, 10)]
ADDED_TERMS = [EDUCATION, LABOR, *RUCC_DUMMIES]
HASHES = {
    "usda_education.csv": "4348b20e6f3ed96265b191443cffb7366f6bc3a73f7cba49c5a41e748dae2b7b",
    "usda_rucc1993.xls": "869d57a94bb1bbcc988888b7b8836b8dea2fcd6354b3c269ebfc88d99f2570ec",
    "county_outcomes_simple.dta": "18c4a709530cc9e340932ca4a93278996603447dd625d4eaf2e0a50a2ff92d89",
    "social_capital_county.csv": "69de384096214aad20d0739d522b3731d6fa9bee5cff32c66eb5df89b8fb3828",
    "online_table4.dta": "f40e26f0ce6decb5cbe9b2288e02958bb8ff4ffecb3a729b3f2e2d3d90a7aaaf",
}
RENAMES = {"02270": "02158", "46113": "46102"}
# Census Bureau, Substantial Changes to Counties, 1990s/2000s/2010s.
# Include origin, successor, and transfer counterparts, even when the code survives.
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
    table.to_csv(RESULT / (name + ".csv"), index=False, encoding="utf-8-sig")


def read_result(name):
    codes = ["fips", "state", "outcome_fips", "social_fips", "cov_fips", "cov_fips_1990"]
    return pd.read_csv(RESULT / (name + ".csv"), dtype=dict.fromkeys(codes, str))


def compare_name(name):
    ascii_text = unicodedata.normalize("NFKD", name.lower()).encode("ascii", "ignore").decode()
    return re.sub("[^a-z]", "", re.sub(r"\b(county|city)$", "", ascii_text.strip()))


def with_rucc_indicators(data):
    if not data[RUCC].isin(range(10)).all():
        raise ValueError("Expected a 1993 USDA rural-urban code from 0 to 9")
    return data.assign(**{name: data[RUCC].eq(code).astype(float)
                          for code, name in enumerate(RUCC_DUMMIES, 1)})


def add_historical_features(sample):
    education = pd.read_csv(RAW / "usda_education.csv", dtype={"FIPS Code": str}, encoding="cp1252")
    education = education.loc[education.Attribute.eq("Percent of adults with a bachelor's degree or higher, 1990")]
    education = education.rename(columns={"FIPS Code": "fips", "Value": EDUCATION, "State": "edu_state"})
    education["fips"] = education.fips.str.zfill(5)
    rural = pd.read_excel(RAW / "usda_rucc1993.xls", dtype=str)
    rural.columns = ["fips", "rural_state", "name", RUCC]
    rural["fips"] = rural.fips.str.strip().str.zfill(5).replace({**RENAMES, "12025": "12086"})
    rural[RUCC] = pd.to_numeric(rural[RUCC])
    out = sample.merge(education[["fips", EDUCATION, "edu_state"]], how="left", validate="1:1", on="fips")
    out = out.merge(rural[["fips", RUCC, "rural_state"]], how="left", validate="1:1", on="fips")
    assert out.fips.tolist() == sample.fips.tolist() and out[RUCC].isin(range(10)).all()
    assert out[EDUCATION].between(0,100).all() and out[LABOR].between(0,100).all()
    for source_state in ("edu_state", "rural_state"):
        assert out[source_state].str.strip().eq(out.state).all()
    return out.drop(columns=["edu_state", "rural_state"])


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
    columns = {"cty2000": "cov_fips", "cty1990": "cov_fips_1990", "county_name": "cov_name",
               "stateabbrv": "state", "hhinc00": "income", "ccd_exp_tot": "spending", "gini": "gini",
               "cs_fam_wkidsinglemom": "single_mother", "cs_race_theil_2000": "segregation",
               "score_r": "score", "cty_pop2000": "population2000"}
    cov = pd.read_stata(RAW / "online_table4.dta", columns=[*columns, "cs_labforce"]).rename(columns=columns)
    cov[LABOR] = 100 * cov.pop("cs_labforce").astype(float)
    for key in ["cov_fips", "cov_fips_1990"]:
        cov[key] = cov[key].astype(int).astype(str).str.zfill(5)
    cov["log_income"] = np.log(cov.income)
    for frame, key in [(outcome, "outcome_fips"), (social, "social_fips"), (cov, "cov_fips")]:
        frame["fips"] = frame[key].replace(RENAMES)
        assert frame.fips.is_unique and frame.fips.str.fullmatch(r"\d{5}").all()
    merged = outcome.merge(social, on="fips", how="outer", validate="1:1").merge(
        cov, on="fips", how="outer", validate="1:1")
    a = merged.loc[(merged.fips.str[:2] < "57") & (merged.fips.str[:2] != "11")].sort_values("fips").copy()
    a["boundary_event"] = a.fips.map(lambda f: " | ".join(event for event, codes in EVENTS if f in codes.split()))
    a["county"] = a.cov_name.fillna(a.social_name.str.split(",").str[0])
    named = a.social_name.notna() & a.cov_name.notna()
    social_short = a.loc[named, "social_name"].str.split(",").str[0]
    same = a.loc[named, "cov_name"].map(compare_name) == social_short.map(compare_name)
    a.loc[named, "name_check"] = np.where(same, "consistent", "inspect")
    # Verified same FIPS: Dade/Miami-Dade, and garbled diacritics in the released social file.
    for fips, county in {"12086":"Miami-Dade", "35013":"Doña Ana", "02158":"Kusilvak",
                         "46102":"Oglala Lakota"}.items():
        a.loc[a.fips.eq(fips) & named, ["county", "name_check"]] = [county, "verified alias"]
    if a.name_check.eq("inspect").any():
        raise ValueError(a.loc[a.name_check.eq("inspect"), ["fips","cov_name","social_name"]])
    geo_ok = a.boundary_event.eq("")
    have_y = a["rank"].notna()
    paired = have_y & a[EC].notna()
    joined = paired & a.cov_fips.notna()
    direct = joined & (a.cov_fips == a.social_fips) & (a.cov_fips == a.outcome_fips)
    complete = a[FEATURES].notna().all(axis=1)
    a["main"] = joined & geo_ok & complete
    a["score_sample"] = joined & geo_ok & a[["log_income","score","gini","segregation","single_mother"]].notna().all(axis=1)
    a["reason"] = np.select([~have_y, ~paired, a.boundary_event.ne(""), ~joined, ~complete],
                            ["missing outcome", "missing EC", "changed boundaries",
                             "no matching covariates", "missing main covariate"], default="included")
    stages = [("Outcome observed", have_y), ("Outcome and EC", paired),
              ("Direct three-table match", direct), ("Direct match complete (plan)", direct & complete),
              ("Three-table match after recodes", joined), ("Stable boundaries with three tables", joined & geo_ok),
              ("Final spending sample", a.main), ("Common spending-score sample", a.main & a.score_sample),
              ("Final score sample", a.score_sample)]
    save(pd.DataFrame([{"stage": name, "counties": int(mask.sum()), "state_units": a.loc[mask,"fips"].str[:2].nunique()}
                       for name, mask in stages]), "sample_flow")
    save(a, "county_audit")
    save(add_historical_features(a.loc[a.main].copy()), "analysis_sample")
    save(pd.DataFrame([{"fips": f, "event": event} for event, codes in EVENTS for f in codes.split()]), "geography_events")


if __name__ == "__main__":
    prepare()
