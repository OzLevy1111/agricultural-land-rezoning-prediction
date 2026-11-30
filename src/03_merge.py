"""
Step 3 - Enrich the plans with settlement-level data and build the modeling table.

Inputs:
    data/processed/plans_clean.csv          (step 1)
    data/raw/cbs_localities_2018.csv        (step 2)
    data/raw/construction_progress.csv      (step 2)
    data/raw/socioeconomic_cluster_2019.csv (step 2)
Output:
    data/processed/plans_enriched.csv

Join logic
----------
* Plans on a regular settlement carry its CBS code -> join directly on the code.
* Plans on a regional council carry a code 99xx, where xx is the CBS council
  code (e.g. 9926 = council 26 = Mate Yehuda). For those rows the settlement
  features are AGGREGATED over all localities of that council
  (population summed, coordinates population-weighted, shares averaged...).
* Construction progress has only a settlement NAME -> mapped to a CBS code by a
  normalized name (+ a small alias table), then aggregated per code / council.
  Only projects contracted BEFORE the inventory snapshot (2018-02-28) are used,
  to avoid leaking future information.
"""

### CODE BY CLAUDE ###
import difflib
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
SNAPSHOT_DATE = pd.Timestamp("2018-02-28")
RC_OFFSET = 9900  # regional-council plan codes are 9900 + CBS council code

# Construction-progress names that differ from the CBS 2018 spelling
NAME_ALIASES = {
    "נוף הגליל": "נצרת עילית",  # renamed in 2019
    "מודיעין": "מודיעין-מכבים-רעות",
    "קרית שמונה": "קריית שמונה",
    "קרית ארבע": "קריית ארבע",
    "קרית מלאכי": "קריית מלאכי",
    "קרית מוצקין": "קריית מוצקין",
    "קרית גת": "קריית גת",
    "קרית עקרון": "קריית עקרון",
    "ביתר עלית": "ביתר עילית",
    "יקנעם עלית": "יקנעם עילית",
    "אפרתה": "אפרת",
    "נהריה": "נהרייה",
    "שיח  דנון": "שייח' דנון",
    "פרדס חנה-כרכו": "פרדס חנה-כרכור",
}


def norm_name(s) -> str:
    """Normalize a Hebrew settlement name for matching."""
    return re.sub(r"[\s\-'\"()`*.,]", "", str(s))


def norm_authority(s) -> str:
    """Looser normalization for local-authority names (welfare file)."""
    s = str(s).replace("מ.א.", "").replace("קריית", "קרית").replace("עילית", "עלית")
    s = re.sub(r"\(.*?\)", "", s)          # drop bracketed alt names
    s = re.sub(r"(^|\s)ה(?=\S)", r"\1", s)   # 'גליל העליון' -> 'גליל עליון'
    return norm_name(s)


# ---------------------------------------------------------------- CBS localities
def load_cbs() -> pd.DataFrame:
    c = pd.read_csv(RAW / "cbs_localities_2018.csv")
    c = c.rename(columns={
        "שם יישוב": "cbs_name",
        "סמל יישוב": "code",
        "מחוז": "district",
        "נפה": "sub_district",
        "אזור טבעי": "natural_region",
        "מעמד מונציפאלי": "municipal_status",
        "שיוך מטרופוליני": "metro",
        "דת יישוב": "religion",
        "סך הכל אוכלוסייה 2018": "population",
        "ערבים": "pop_arab",
        "שנת ייסוד": "founded",
        "צורת יישוב שוטפת": "settlement_form",
        "קואורדינטות": "coord",
        "גובה": "altitude",
    })
    c["founded"] = pd.to_numeric(c["founded"], errors="coerce")
    # CBS coordinate code: XXXXXYYYYY (ITM / 10)
    c["x"] = (c["coord"] // 100000) * 10
    c["y"] = (c["coord"] % 100000) * 10
    c.loc[~c["x"].between(100_000, 300_000), ["x", "y"]] = np.nan
    c["pop_arab"] = c["pop_arab"].fillna(0)
    # settlement form groups (CBS codes): <300 urban, 310/320 moshav, 330 kibbutz
    c["is_urban"] = (c["settlement_form"] < 300).astype(int)
    c["is_moshav"] = c["settlement_form"].isin([310, 320]).astype(int)
    c["is_kibbutz"] = (c["settlement_form"] == 330).astype(int)
    c["is_jewish"] = (c["religion"] == 1).astype(int)
    # municipal_status: 0 = city, 99 = local council, 1..76 = regional council code
    c["council_code"] = np.where(c["municipal_status"].between(1, 98), c["municipal_status"], np.nan)
    return c


def settlement_features(c: pd.DataFrame) -> pd.DataFrame:
    """Features for plans located on a single settlement."""
    f = c[["code", "district", "sub_district", "natural_region", "population", "pop_arab",
           "founded", "x", "y", "altitude", "is_urban", "is_moshav", "is_kibbutz",
           "is_jewish", "metro", "municipal_status"]].copy()
    f["share_arab"] = f["pop_arab"] / f["population"]
    f["in_metro"] = f["metro"].notna().astype(int)
    f["muni_type"] = np.select(
        [f["municipal_status"] == 0, f["municipal_status"] == 99], ["city", "local_council"],
        default="rc_locality")
    f["n_localities"] = 1
    return f.drop(columns=["pop_arab", "metro", "municipal_status"])


def council_features(c: pd.DataFrame) -> pd.DataFrame:
    """Features for plans on a regional council: aggregate over its localities."""
    rc = c[c["council_code"].notna()].copy()
    rc["w"] = rc["population"].fillna(0)
    mode = lambda s: s.mode().iloc[0] if s.notna().any() else np.nan

    def wmean(g, col):
        m = g[col].notna() & (g["w"] > 0)
        return np.average(g.loc[m, col], weights=g.loc[m, "w"]) if m.any() else g[col].mean()

    rows = []
    for cc, g in rc.groupby("council_code"):
        pop = g["population"].sum()
        rows.append({
            "code": int(cc) + RC_OFFSET,
            "district": mode(g["district"]),
            "sub_district": mode(g["sub_district"]),
            "natural_region": mode(g["natural_region"]),
            "population": pop,
            "share_arab": g["pop_arab"].sum() / pop if pop else np.nan,
            "founded": g["founded"].median(),
            "x": wmean(g, "x"),
            "y": wmean(g, "y"),
            "altitude": g["altitude"].mean(),
            "is_urban": g["is_urban"].mean(),       # shares, not flags
            "is_moshav": g["is_moshav"].mean(),
            "is_kibbutz": g["is_kibbutz"].mean(),
            "is_jewish": g["is_jewish"].mean(),
            "in_metro": int(g["metro"].notna().any()),
            "muni_type": "regional_council",
            "n_localities": len(g),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------- socio-economic cluster
WELFARE_YEAR = 2017  # last full year before the inventory snapshot

# Plan settlement name -> welfare-file authority name (manually verified)
AUTHORITY_ALIASES = {
    "יהוד": "יהוד - נווה  אפרים",
    "עספיא": "עוספיה",
    "יקנעם עילית": "יוקנעם",
    "נצרת עילית": "נוף הגליל",          # renamed in 2019; welfare file uses the new name
    "מעלה עירון": "מעלה עירון / זלפה",
    "חצור הגלילית": "חצור",
    "ג'דידה מכר": "מכאר-ג'דידה",
    "מ.א. חוף הכרמל": "חוף הכרמל - עתלית",
}


def locality_socio(c: pd.DataFrame) -> pd.DataFrame:
    """CBS 2019 cluster of single localities inside regional councils."""
    s = pd.read_csv(RAW / "socioeconomic_cluster_2019.csv")
    return s.rename(columns={"LOCALITY SYMBOL": "code", "ESHKOL 2019": "socio_cluster_loc"})[
        ["code", "socio_cluster_loc"]]


def authority_socio(plans: pd.DataFrame) -> pd.DataFrame:
    """Welfare-ministry cluster + welfare recipients per local authority, matched by
    (fuzzy) authority name. Returns one row per settlement_code in the plans."""
    w = pd.read_csv(RAW / "welfare_by_authority.csv")
    w = w[w["שנה"] == WELFARE_YEAR].copy()
    w["key"] = w["שם רשות"].map(norm_authority)
    w["socio_cluster_auth"] = pd.to_numeric(w["אשכול חברתי כלכלי"], errors="coerce")
    w["welfare_recipients"] = pd.to_numeric(w["מספר מוכרים"].astype(str).str.replace(",", ""), errors="coerce")
    w = w.drop_duplicates("key").set_index("key")

    rows = []
    for code, name, muni in plans[["settlement_code", "settlement_name", "muni_type"]] \
            .drop_duplicates("settlement_code").values:
        if muni == "rc_locality":
            continue  # a locality inside a regional council is not an authority (uses its 2019 cluster)
        key = norm_authority(AUTHORITY_ALIASES.get(name, name))
        hit = key if key in w.index else next(iter(difflib.get_close_matches(key, w.index, n=1, cutoff=0.8)), None)
        rows.append({"code": code, "auth_match": w.loc[hit, "שם רשות"] if hit else None,
                     "socio_cluster_auth": w.loc[hit, "socio_cluster_auth"] if hit else np.nan,
                     "welfare_recipients": w.loc[hit, "welfare_recipients"] if hit else np.nan})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ construction progress
def construction_features(c: pd.DataFrame) -> pd.DataFrame:
    h = pd.read_csv(RAW / "construction_progress.csv")
    h["contract_date"] = pd.to_datetime(h["TAARICH_KOBEA"], format="%d/%m/%Y", errors="coerce")
    h = h[h["contract_date"] <= SNAPSHOT_DATE]  # no future information

    name_to_code = dict(zip(c["cbs_name"].map(norm_name), c["code"]))
    name = h["YESHUV_LAMAS"].replace(NAME_ALIASES)
    h["code"] = name.map(norm_name).map(name_to_code)
    unmatched = h.loc[h["code"].isna(), "YESHUV_LAMAS"].unique()
    if len(unmatched):
        print("  [construction] unmatched names:", list(unmatched))

    h["units"] = pd.to_numeric(h["YEHIDOT_BINYAN"], errors="coerce")
    h["floors"] = pd.to_numeric(h["KOMOT_BINYAN"], errors="coerce")
    h["is_mehir_lamishtaken"] = h["SHITAT_SHIVUK"].fillna("").str.contains("מחיר למשתכן").astype(int)
    h = h.merge(c[["code", "council_code"]], on="code", how="left")

    def agg(df, key):
        return df.groupby(key).agg(
            moch_buildings=("units", "size"),
            moch_units=("units", "sum"),
            moch_sites=("ATAR", "nunique"),
            moch_mean_floors=("floors", "mean"),
            moch_share_mehir_lamishtaken=("is_mehir_lamishtaken", "mean"),
            moch_first_year=("contract_date", lambda d: d.dt.year.min()),
        ).reset_index()

    by_loc = agg(h.dropna(subset=["code"]), "code")
    by_rc = agg(h.dropna(subset=["council_code"]), "council_code")
    by_rc["code"] = by_rc.pop("council_code").astype(int) + RC_OFFSET
    return pd.concat([by_loc, by_rc], ignore_index=True)


# ---------------------------------------------------------------------- main
def main():
    plans = pd.read_csv(PROC / "plans_clean.csv")
    cbs = load_cbs()

    settle = pd.concat([settlement_features(cbs), council_features(cbs)], ignore_index=True)
    df = plans.merge(settle, left_on="settlement_code", right_on="code", how="left").drop(columns="code")
    auth = authority_socio(df)
    df = df.merge(auth, left_on="settlement_code", right_on="code", how="left").drop(columns="code")
    df = df.merge(locality_socio(cbs), left_on="settlement_code", right_on="code", how="left").drop(columns="code")
    df = df.merge(construction_features(cbs), left_on="settlement_code", right_on="code", how="left").drop(columns="code")

    # One socio-economic cluster: the authority's (cities, local councils, regional
    # councils); for a single locality inside a regional council - its own 2019 cluster.
    df["socio_cluster"] = np.where(df["muni_type"] == "rc_locality",
                                   df["socio_cluster_loc"], df["socio_cluster_auth"])
    df["socio_cluster"] = df["socio_cluster"].fillna(df["socio_cluster_auth"]).fillna(df["socio_cluster_loc"])
    df["welfare_rate"] = np.where(df["muni_type"] == "rc_locality", np.nan,
                                  df["welfare_recipients"] / df["population"])
    df = df.drop(columns=["socio_cluster_loc", "socio_cluster_auth", "welfare_recipients"])
    pd.DataFrame(auth).to_csv(PROC / "match_report_authorities.csv", index=False, encoding="utf-8-sig")

    # No ministry construction in a settlement = 0, not missing
    moch_cols = [c for c in df.columns if c.startswith("moch_") and c not in ("moch_mean_floors", "moch_first_year")]
    df["has_moch_construction"] = df["moch_buildings"].notna().astype(int)
    df[moch_cols] = df[moch_cols].fillna(0)
    df["log_population"] = np.log1p(df["population"])

    out = PROC / "plans_enriched.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")

    # ---- join quality report
    print(f"Saved {df.shape[0]} rows x {df.shape[1]} cols -> {out.relative_to(ROOT)}")
    print(f"  CBS match:          {df['district'].notna().mean():.1%}")
    print(f"  socio-cluster match:{df['socio_cluster'].notna().mean():.1%}")
    print(f"  has MoCH construction: {df['has_moch_construction'].mean():.1%}")
    print("  unmatched CBS settlements:",
          df.loc[df["district"].isna(), ["settlement_code", "settlement_name"]].drop_duplicates().values.tolist())
    print("\nMissing values (enrichment cols):")
    new_cols = [c for c in df.columns if c not in plans.columns]
    print(df[new_cols].isna().sum()[lambda s: s > 0].to_string())


if __name__ == "__main__":
    main()
####
