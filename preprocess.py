"""Preprocess raw Steam JSONL data into a modeling-friendly CSV.

Example:
    python preprocess.py --input data/raw/steam_raw.jsonl --min-total-reviews 20
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from dateutil import parser as date_parser

from config import (
    DEFAULT_MIN_TOTAL_REVIEWS,
    PROCESSED_DIR,
    ensure_directories,
)

# Regular expressions for pulling simple numeric signals out of requirement text.
# These are intentionally conservative: if a requirement is too messy to parse,
# we would rather leave it missing than guess badly.
RAM_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*(gb|gib|mb|mib)\s*ram", re.IGNORECASE)
STORAGE_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(gb|gib|mb|mib|tb|tib)\s*(?:available\s*)?(?:storage|space)",
    re.IGNORECASE,
)
CPU_GHZ_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*ghz", re.IGNORECASE)

# These are classic leakage-style fields that should never be model inputs.
LEAKAGE_FIELDS = {
    "recommendations",
    "reviews",
    "review_score",
    "review_score_desc",
    "review_percent",
    "metacritic",
}

# These columns are useful while building the target and filtering rows, but they
# would leak review outcomes if left in the final training table.
LEAKAGE_FEATURE_COLUMNS = {
    "total_positive_reviews",
    "total_negative_reviews",
    "total_reviews",
}

# These columns are not wrong, but they are not useful model features here.
# - appid is just a row identifier
# - name is mainly for human inspection
# - type is constant after filtering to games only
# - release_date is redundant once year and month are extracted
# - price_currency is effectively constant in this dataset
NON_USEFUL_COLUMNS = {
    "appid",
    "name",
    "type",
    "release_date",
    "price_currency",
}


def parse_args() -> argparse.Namespace:
    """Read command-line options for the preprocessing step."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input raw JSONL file from collect_data.py")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROCESSED_DIR / "model_input.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--metadata-output",
        type=Path,
        default=PROCESSED_DIR / "preprocess_metadata.json",
        help="Where to store preprocessing metadata.",
    )
    parser.add_argument(
        "--min-total-reviews",
        type=int,
        default=DEFAULT_MIN_TOTAL_REVIEWS,
        help="Keep only games with at least this many total reviews.",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Load the raw collector output into memory.

    The raw file is JSONL rather than one big JSON object, so we read it line by line.
    """
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def html_to_text(value: Any) -> str:
    """Convert Steam HTML snippets into plain text.

    Steam often stores system requirements as HTML fragments. Converting them here
    keeps the later parsing logic simple and consistent.
    """
    if value is None:
        return ""
    if isinstance(value, list):
        value = " ".join(map(str, value))
    if isinstance(value, dict):
        # If a requirements payload is a dict, prefer the minimum field first.
        value = value.get("minimum") or value.get("recommended") or ""
    text = BeautifulSoup(str(value), "html.parser").get_text(separator=" ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_size_to_gb(value: float, unit: str) -> float:
    """Convert MB/TB style sizes into GB so storage and RAM use one scale."""
    unit = unit.lower()
    if unit in {"gb", "gib"}:
        return float(value)
    if unit in {"mb", "mib"}:
        return float(value) / 1024.0
    if unit in {"tb", "tib"}:
        return float(value) * 1024.0
    return float(value)


def extract_numeric_requirement(text: str, pattern: re.Pattern[str]) -> Optional[float]:
    """Extract one numeric hardware value from requirement text.

    This is deliberately lightweight feature engineering: we only keep values we can
    parse with high confidence.
    """
    if not text:
        return None
    match = pattern.search(text)
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2)
    if pattern is RAM_PATTERN or pattern is STORAGE_PATTERN:
        return round(normalize_size_to_gb(value, unit), 3)
    return round(value, 3)


def extract_cpu_ghz(text: str) -> Optional[float]:
    """Pull a CPU clock speed out of requirement text when one is explicitly stated."""
    if not text:
        return None
    match = CPU_GHZ_PATTERN.search(text)
    if not match:
        return None
    return float(match.group(1))


def safe_list_of_descriptions(value: Any) -> List[str]:
    """Normalize Steam list-style fields into clean text labels.

    Steam sometimes stores categories and genres as lists of dicts with a
    description field, and sometimes in simpler forms.
    """
    if not value:
        return []
    if isinstance(value, list):
        output = []
        for item in value:
            if isinstance(item, dict):
                description = item.get("description") or item.get("name")
            else:
                description = item
            if description:
                output.append(str(description).strip())
        return sorted(set(output))
    return [str(value).strip()]


def safe_string_list(value: Any) -> List[str]:
    """Normalize developer/publisher fields into a list of non-empty strings."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    return []


def parse_release_date(
    release_date_payload: Dict[str, Any],
) -> Tuple[Optional[pd.Timestamp], Optional[int], Optional[int]]:
    """Parse Steam release date data into raw date + useful calendar parts.

    We keep year and month for modeling, but the raw date itself is dropped later.
    """
    if not isinstance(release_date_payload, dict):
        return None, None, None
    if release_date_payload.get("coming_soon"):
        return None, None, None
    raw_date = release_date_payload.get("date")
    if not raw_date:
        return None, None, None
    try:
        parsed = date_parser.parse(str(raw_date), fuzzy=True)
    except (ValueError, TypeError, OverflowError):
        return None, None, None
    timestamp = pd.Timestamp(parsed.date())
    return timestamp, int(timestamp.year), int(timestamp.month)


def parse_review_target(
    review_summary: Optional[Dict[str, Any]],
) -> Tuple[Optional[int], Optional[int], Optional[int], Optional[float]]:
    """Build the regression target from review summary counts.

    The target is positive review percentage, but we also return the raw counts so
    preprocessing can filter out very low-review games before dropping them.
    """
    if not isinstance(review_summary, dict):
        return None, None, None, None
    total_positive = review_summary.get("total_positive")
    total_negative = review_summary.get("total_negative")
    if total_positive is None or total_negative is None:
        return None, None, None, None
    total_positive = int(total_positive)
    total_negative = int(total_negative)
    total_reviews = total_positive + total_negative
    if total_reviews <= 0:
        return total_positive, total_negative, total_reviews, None
    positive_pct = 100.0 * total_positive / total_reviews
    return total_positive, total_negative, total_reviews, positive_pct


def flatten_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Convert one raw Steam JSON record into one flat feature row.

    This is the core translation step from nested Steam API data to a tabular row.
    """
    details = record.get("details") or {}
    if not isinstance(details, dict):
        return None

    app_type = details.get("type")
    if app_type != "game":
        # The project is about predicting game reception, so non-game apps are out of scope.
        return None

    release_ts, release_year, release_month = parse_release_date(details.get("release_date", {}))
    total_positive, total_negative, total_reviews, positive_pct = parse_review_target(
        record.get("review_summary")
    )

    pc_requirements = details.get("pc_requirements")
    req_min_text = html_to_text(
        pc_requirements.get("minimum") if isinstance(pc_requirements, dict) else pc_requirements
    )
    req_rec_text = html_to_text(
        pc_requirements.get("recommended") if isinstance(pc_requirements, dict) else ""
    )
    req_text_combined = " ".join(part for part in [req_min_text, req_rec_text] if part).strip()

    genres = safe_list_of_descriptions(details.get("genres"))
    categories = safe_list_of_descriptions(details.get("categories"))
    developers = safe_string_list(details.get("developers"))
    publishers = safe_string_list(details.get("publishers"))
    platforms = details.get("platforms") or {}
    price_overview = details.get("price_overview") or {}

    output = {
        "appid": int(record.get("appid")),
        "name": details.get("name"),
        "type": app_type,
        "is_free": bool(details.get("is_free", False)),
        "release_date": release_ts,
        "release_year": release_year,
        "release_month": release_month,
        "windows": bool(platforms.get("windows", False)),
        "mac": bool(platforms.get("mac", False)),
        "linux": bool(platforms.get("linux", False)),
        "price_final": np.nan,
        "price_currency": price_overview.get("currency"),
        "genres_text": ";".join(genres),
        "categories_text": ";".join(categories),
        "developers_text": ";".join(developers),
        "publishers_text": ";".join(publishers),
        "primary_developer": developers[0] if developers else None,
        "primary_publisher": publishers[0] if publishers else None,
        "pc_requirements_min_text": req_min_text,
        "pc_requirements_rec_text": req_rec_text,
        "has_pc_requirements": bool(req_text_combined),
        "has_recommended_requirements": bool(req_rec_text),
        "min_ram_gb": extract_numeric_requirement(req_text_combined, RAM_PATTERN),
        "min_storage_gb": extract_numeric_requirement(req_text_combined, STORAGE_PATTERN),
        "min_cpu_ghz": extract_cpu_ghz(req_text_combined),
        "total_positive_reviews": total_positive,
        "total_negative_reviews": total_negative,
        "total_reviews": total_reviews,
        "positive_review_percentage": positive_pct,
    }

    if isinstance(price_overview, dict) and price_overview.get("final") is not None:
        output["price_final"] = float(price_overview["final"]) / 100.0
    elif output["is_free"]:
        # Steam sometimes omits a price block for free games, so set it manually.
        output["price_final"] = 0.0

    return output


def preprocess_records(records: Iterable[Dict[str, Any]], min_total_reviews: int) -> pd.DataFrame:
    """Turn raw records into the final modeling dataframe.

    This step filters noisy rows, removes leakage, drops redundant columns, and
    standardizes types so training code stays simpler.
    """
    rows: List[Dict[str, Any]] = []
    for record in records:
        row = flatten_record(record)
        if row is None:
            continue
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No valid game records were produced during preprocessing.")

    # Keep only rows with a usable target and a parseable release year.
    df = df.dropna(subset=["positive_review_percentage", "release_year"])

    # Require a minimum number of reviews so the target is not dominated by tiny sample sizes.
    df = df[df["total_reviews"].fillna(0) >= min_total_reviews].copy()

    # A repeated appid would mean the same game appears more than once in the modeling data.
    df = df.drop_duplicates(subset=["appid"]).reset_index(drop=True)

    # Remove obvious leakage fields if they ever show up in the flattened dataframe.
    for field in LEAKAGE_FIELDS:
        if field in df.columns:
            df = df.drop(columns=[field])

    # These review counts were needed above for filtering and target creation, but must
    # not survive as model inputs.
    leakage_columns_to_drop = [field for field in LEAKAGE_FEATURE_COLUMNS if field in df.columns]
    if leakage_columns_to_drop:
        df = df.drop(columns=leakage_columns_to_drop)

    # Drop bookkeeping or redundant columns that do not help the model learn.
    non_useful_columns_to_drop = [field for field in NON_USEFUL_COLUMNS if field in df.columns]
    if non_useful_columns_to_drop:
        df = df.drop(columns=non_useful_columns_to_drop)

    # Convert booleans to 0/1 so every downstream model sees a simple numeric representation.
    bool_columns = [
        "is_free",
        "windows",
        "mac",
        "linux",
        "has_pc_requirements",
        "has_recommended_requirements",
    ]
    for col in bool_columns:
        df[col] = df[col].astype(int)

    # Force numeric columns into a clean numeric dtype, leaving invalid values as NaN.
    for col in [
        "price_final",
        "release_year",
        "release_month",
        "min_ram_gb",
        "min_storage_gb",
        "min_cpu_ghz",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def build_metadata(df: pd.DataFrame) -> Dict[str, Any]:
    """Summarize the processed dataset for debugging and reproducibility.

    The metadata file acts as a quick snapshot of what features survived preprocessing.
    """
    metadata = {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "target": "positive_review_percentage",
        "candidate_numeric_features": [
            "price_final",
            "release_year",
            "release_month",
            "min_ram_gb",
            "min_storage_gb",
            "min_cpu_ghz",
        ],
        "candidate_boolean_features": [
            "is_free",
            "windows",
            "mac",
            "linux",
            "has_pc_requirements",
            "has_recommended_requirements",
        ],
        "candidate_categorical_features": ["primary_developer", "primary_publisher"],
        "candidate_multilabel_features": [
            "genres_text",
            "categories_text",
            "developers_text",
            "publishers_text",
        ],
        "dropped_leakage_feature_columns": sorted(LEAKAGE_FEATURE_COLUMNS),
        "dropped_non_useful_columns": sorted(NON_USEFUL_COLUMNS),
    }
    return metadata


def main() -> None:
    """Run the full preprocessing pipeline and save both data and metadata."""
    ensure_directories()
    args = parse_args()

    raw_records = load_jsonl(args.input)
    df = preprocess_records(raw_records, min_total_reviews=args.min_total_reviews)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    metadata = build_metadata(df)
    args.metadata_output.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_output.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved processed dataset with {len(df)} rows to {args.output}")
    print(f"Saved metadata to {args.metadata_output}")


if __name__ == "__main__":
    main()
