from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "country_gun_profile.csv"
PROCESSED = ROOT / "data" / "processed.csv"

META_COLS = ["iso3", "country", "region", "income_group"]
GEO_COLS = ["latitude", "longitude"]

BASE_FEATURES = [
    "firearms_per_100_people",
    "gdp_per_capita_usd_2017",
    "urban_population_pct_2017",
]

CANDIDATES = [
    "latest_homicide_rate",
    "avg_2013_2022_homicide_rate",
    "latest_firearm_homicide_rate",
    "avg_2013_2022_firearm_homicide_rate",
    "avg_2013_2022_firearm_share_of_homicides_pct",
]

FEATURE_VARIANTS = {
    "V1_latest_no_share": BASE_FEATURES + [
        "latest_homicide_rate",
        "latest_firearm_homicide_rate",
    ],
    "V2_avg_no_share": BASE_FEATURES + [
        "avg_2013_2022_homicide_rate",
        "avg_2013_2022_firearm_homicide_rate",
    ],
    "V3_avg_with_share": BASE_FEATURES + [
        "avg_2013_2022_homicide_rate",
        "avg_2013_2022_firearm_homicide_rate",
        "avg_2013_2022_firearm_share_of_homicides_pct",
    ]
}

FEATURE_COLS = BASE_FEATURES + [
    "avg_2013_2022_homicide_rate",
    "avg_2013_2022_firearm_homicide_rate",
    "avg_2013_2022_firearm_share_of_homicides_pct",
]

SKEWED_COLS = [
    "firearms_per_100_people",
    "gdp_per_capita_usd_2017",
    "avg_2013_2022_homicide_rate",
    "avg_2013_2022_firearm_homicide_rate",
]

SHORT_NAMES = {
    "firearms_per_100_people": "broń / 100 os.",
    "gdp_per_capita_usd_2017": "PKB per capita",
    "urban_population_pct_2017": "urbanizacja",
    "avg_2013_2022_homicide_rate": "zabójstwa",
    "avg_2013_2022_firearm_homicide_rate": "zabójstwa z broni",
    "avg_2013_2022_firearm_share_of_homicides_pct": "udział broni w zab.",
}