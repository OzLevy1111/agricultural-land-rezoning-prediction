"""
Step 1 - Load and clean the RMI planning inventory (מלאי תכנוני רמ"י).

Input : data/raw/rmi_planning_inventory_2018.xls
Output: data/processed/plans_clean.csv

Targets produced:
    stage        - 3-class: threshold / deposit / approved (תנאי סף / הפקדה / תוקף)
    is_approved  - binary: 1 if the plan is in force (תוקף)

NOTE ON LEAKAGE: the three date columns almost fully determine the stage
(an approval date exists <=> stage == approved). They are kept in the output
for EDA only and must NOT be used as model features.
The same holds for has_rmi_link: all 108 plans without an RMI link are
non-approved, so the link is a by-product of the stage. See LEAKY_COLS.
"""

### CODE BY CLAUDE ###
from pathlib import Path

import numpy as np
import pandas as pd
import xlrd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "rmi_planning_inventory_2018.xls"
OUT = ROOT / "data" / "processed" / "plans_clean.csv"

# Hebrew column names -> English
COLS = {
    "מפתח לפוליגון תכנית": "polygon_id",
    "מספר תוכנית": "plan_number",
    "שם תוכנית": "plan_name",
    "שלב תכנוני": "stage_he",
    "יזם תכנון": "developer_he",
    "סמל יישוב": "settlement_code",
    "יישוב": "settlement_name",
    "תאריך קיום תנאי סף": "date_threshold",
    "תאריך פרסום להפקדה ברשומות": "date_deposit",
    "תאריך פרסום לאישור ברשומות": "date_approval",
    "קישור לאתר רשות מקרקעי ישראל": "url_rmi",
    "קישור לאתר מנהל תכנון": "url_mavat",
    "יחד פוטנציאל לשיווק": "housing_units",
}

# Columns that reveal the target - never use as model features
LEAKY_COLS = ["date_threshold", "date_deposit", "date_approval", "url_rmi", "url_mavat", "has_rmi_link"]

STAGE_MAP = {"תנאי סף": "threshold", "הפקדה": "deposit", "תוקף": "approved"}

DEVELOPER_MAP = {
    'רמ"י': "rmi",
    "משרד הבינוי והשיכון": "housing_ministry",
    "רשות מקומית": "local_authority",
    "לא נרשם": "unknown",
    "דירה להשכיר": "dira_lehaskir",
    "מושב/קבוץ": "moshav_kibbutz",
    "פרטי": "private",
}

# Keywords in the plan name that hint at the plan's nature
NAME_KEYWORDS = {
    "kw_expansion": "הרחב",     # הרחבה - moshav/kibbutz expansion (agricultural land)
    "kw_neighborhood": "שכונ",  # שכונה
    "kw_compound": "מתחם",
    "kw_residential": "מגורים",
    "kw_addition": "תוספת",
    "kw_change": "שינוי",
}


def load_raw(path: Path) -> pd.DataFrame:
    # The old .xls has no code page set, so Hebrew must be decoded as cp1255
    wb = xlrd.open_workbook(path, encoding_override="cp1255")
    return pd.read_excel(wb, engine="xlrd")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=COLS)

    # Dates: "-" means missing
    for c in ["date_threshold", "date_deposit", "date_approval"]:
        df[c] = pd.to_datetime(df[c].replace("-", np.nan), format="%d/%m/%Y", errors="coerce")

    # Targets
    df["stage"] = df["stage_he"].map(STAGE_MAP)
    df["is_approved"] = (df["stage"] == "approved").astype(int)

    # Categorical features
    df["developer"] = df["developer_he"].map(DEVELOPER_MAP)
    df["plan_prefix"] = (
        df["plan_number"].astype(str).str.extract(r"^([^/\d]+)")[0].str.strip().fillna("none")
    )
    df["is_tamal"] = (df["plan_prefix"] == "תמל").astype(int)  # national housing committee (ותמ"ל)
    df["is_regional_council"] = df["settlement_name"].str.startswith("מ.א.").astype(int)
    df["has_plan_number"] = df["plan_number"].notna().astype(int)
    df["has_rmi_link"] = df["url_rmi"].notna().astype(int)

    # Numeric features
    df["log_units"] = np.log1p(df["housing_units"])
    df["name_len"] = df["plan_name"].fillna("").str.len()
    for col, kw in NAME_KEYWORDS.items():
        df[col] = df["plan_name"].fillna("").str.contains(kw).astype(int)

    return df.drop(columns=["stage_he", "developer_he"])


def main():
    df = clean(load_raw(RAW))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")  # utf-8-sig so Excel shows Hebrew

    print(f"Saved {len(df)} rows x {df.shape[1]} cols -> {OUT.relative_to(ROOT)}")
    print("\nTarget distribution:\n", df["stage"].value_counts().to_string())
    print("\nLeakage check - share with approval date, by stage:")
    print(df.groupby("stage")["date_approval"].apply(lambda s: s.notna().mean()).round(3).to_string())
    print("\nApproval rate by binary feature:")
    for c in ["is_tamal", "is_regional_council", "has_rmi_link"] + list(NAME_KEYWORDS):
        print(f"  {c:22s}", df.groupby(c)["is_approved"].agg(["mean", "size"]).round(2).values.tolist())


if __name__ == "__main__":
    main()
####
