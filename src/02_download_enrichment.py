"""
Step 2 - Download the enrichment datasets from data.gov.il (CKAN datastore API).

Output (data/raw/):
    cbs_localities_2018.csv        - CBS localities file 2018 (קובץ היישובים)
    construction_progress.csv      - Housing Ministry construction progress (התקדמות הבניה)
    socioeconomic_cluster_2019.csv - CBS socio-economic cluster 2019 (localities in regional councils)
    welfare_by_authority.csv       - Welfare ministry: socio-economic cluster per local authority
"""

### CODE BY CLAUDE ###
import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
API = "https://data.gov.il/api/3/action/datastore_search"
PAGE = 1000

RESOURCES = {
    # file name                          : data.gov.il resource id
    "cbs_localities_2018.csv": "9d4fa9d4-b20b-4182-a14d-22785d610135",
    "construction_progress.csv": "1ec45809-5927-430a-9b30-77f77f528ce3",
    "socioeconomic_cluster_2019.csv": "7c860e04-9f8d-41c2-9f24-6249958d2081",
    # Welfare ministry: socio-economic cluster + welfare recipients per local authority, by year
    "welfare_by_authority.csv": "b6dcbb4c-4102-43d2-a5a1-8e049457fe7a",
}


def fetch_resource(resource_id: str) -> pd.DataFrame:
    """Page through the datastore API and return all records."""
    records, offset = [], 0
    while True:
        url = API + "?" + urllib.parse.urlencode(
            {"resource_id": resource_id, "limit": PAGE, "offset": offset}
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        result = json.load(urllib.request.urlopen(req, timeout=60))["result"]
        records += result["records"]
        offset += PAGE
        if offset >= result["total"]:
            break
    return pd.DataFrame(records).drop(columns="_id")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for fname, rid in RESOURCES.items():
        df = fetch_resource(rid)
        df.to_csv(RAW / fname, index=False, encoding="utf-8-sig")
        print(f"{fname:32s} {df.shape}")


if __name__ == "__main__":
    main()
####
