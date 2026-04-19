"""Collect raw Steam store data for the user rating predictor project.

This version:
- uses the non-deprecated Steam app list endpoint ( theres a deprecated version thats bad to use)
- resumes from existing steam_raw.jsonl if present
- skips appids already collected
- writes failed appids to failed_appids.json ( for future reruns)
-  aims to collect 20,000 appids
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import requests
from tqdm import tqdm

from config import (
    DEFAULT_LANGUAGE,
    DEFAULT_RANDOM_SEED,
    DEFAULT_REQUEST_TIMEOUT,
    DEFAULT_REVIEW_LANGUAGE,
    DEFAULT_SLEEP_SECONDS,
    RAW_DIR,
    REVIEWS_URL_TEMPLATE,
    STORE_DETAILS_URL,
    ensure_directories,
)

# Steam now documents IStoreService/GetAppList as the replacement for the old app-list route.
STORE_APP_LIST_URL = "https://api.steampowered.com/IStoreService/GetAppList/v1/"


def redact_url_key(url: str) -> str:
    """Hide the API key before printing request URLs for debugging.

    This keeps the debug output useful without exposing the user's key in logs.
    """
    parts = urlsplit(url)
    query_pairs = parse_qsl(parts.query, keep_blank_values=True)
    redacted_pairs = []
    for k, v in query_pairs:
        if k.lower() == "key":
            redacted_pairs.append((k, "REDACTED"))
        else:
            redacted_pairs.append((k, v))
    redacted_query = urlencode(redacted_pairs)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, redacted_query, parts.fragment))


def build_session() -> requests.Session:
    """Create one reusable HTTP session for all Steam requests.

    Reusing a session keeps the code simpler and avoids reconnecting for every request.
    The user-agent also makes the requests look less like an anonymous script.
    """
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (compatible; SteamRatingPredictor/1.0; "
                "+https://colab.research.google.com/)"
            )
        }
    )
    return session


def get_json(
    session: requests.Session,
    url: str,
    params: Optional[Dict[str, Any]] = None,
    timeout: int = DEFAULT_REQUEST_TIMEOUT,
    debug: bool = False,
) -> Optional[Dict[str, Any]]:
    """Call a JSON endpoint and return parsed data when the request succeeds.

    Returning None on failure keeps the calling code simple: it can decide whether to
    skip a game, stop, or raise a clearer project-specific error.
    """
    try:
        response = session.get(url, params=params, timeout=timeout)

        if debug:
            safe_url = redact_url_key(response.url)
            print("\n===== HTTP DEBUG =====")
            print("REQUEST URL:", safe_url)
            print("STATUS CODE:", response.status_code)
            print("RESPONSE HEAD:", response.text[:500])
            print("======================\n")

        response.raise_for_status()
        return response.json()

    except requests.RequestException as exc:
        # Print enough detail to debug endpoint or rate-limit problems without leaking secrets.
        print("\n===== REQUEST ERROR =====")
        print("URL:", url)
        if params is not None:
            safe_params = dict(params)
            if "key" in safe_params:
                safe_params["key"] = "REDACTED"
            print("PARAMS:", safe_params)
        print("ERROR:", repr(exc))
        if "response" in locals():
            safe_url = redact_url_key(response.url)
            print("REQUEST URL:", safe_url)
            print("STATUS CODE:", response.status_code)
            print("RESPONSE HEAD:", response.text[:500])
        print("=========================\n")
        return None

    except json.JSONDecodeError as exc:
        # This helps distinguish "bad JSON" from ordinary HTTP failures.
        print("\n===== JSON DECODE ERROR =====")
        print("URL:", url)
        if params is not None:
            safe_params = dict(params)
            if "key" in safe_params:
                safe_params["key"] = "REDACTED"
            print("PARAMS:", safe_params)
        print("ERROR:", repr(exc))
        if "response" in locals():
            safe_url = redact_url_key(response.url)
            print("REQUEST URL:", safe_url)
            print("STATUS CODE:", response.status_code)
            print("RESPONSE HEAD:", response.text[:500])
        print("=============================\n")
        return None


def fetch_app_list(
    session: requests.Session,
    api_key: str,
    max_apps: Optional[int] = None,
    have_description_language: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Fetch app metadata from Steam's paged app-list endpoint.

    Steam returns the catalog in chunks, so we keep advancing with last_appid until:
    - we have enough apps for this project, or
    - Steam indicates there are no more pages.
    """
    collected: List[Dict[str, Any]] = []
    last_appid: Optional[int] = None
    page_size = 50_000
    page_num = 0

    while True:
        page_num += 1

        input_json: Dict[str, Any] = {
            "include_games": True,
            "include_dlc": False,
            "include_software": False,
            "include_videos": False,
            "include_hardware": False,
            "max_results": page_size,
        }

        if last_appid is not None:
            input_json["last_appid"] = last_appid

        if have_description_language:
            # Asking for the target language up front keeps later store-detail parsing more consistent.
            input_json["have_description_language"] = have_description_language

        print(f"Fetching app list page {page_num}...")
        payload = get_json(
            session,
            STORE_APP_LIST_URL,
            params={
                "key": api_key,
                "input_json": json.dumps(input_json),
            },
            debug=True,
        )

        if not payload:
            raise RuntimeError("Could not fetch Steam app list from IStoreService.")

        response_obj = payload.get("response", payload)
        apps = response_obj.get("apps", [])

        if not isinstance(apps, list):
            print("FULL PAYLOAD:", json.dumps(payload)[:2000])
            raise RuntimeError("Unexpected IStoreService app list payload format.")

        print(f"Page {page_num}: received {len(apps)} apps")

        if not apps:
            break

        collected.extend(apps)

        if max_apps is not None and len(collected) >= max_apps:
            return collected[:max_apps]

        next_last_appid = apps[-1].get("appid")
        if not isinstance(next_last_appid, int):
            print("LAST APP RECORD:", apps[-1] if apps else None)
            raise RuntimeError("Missing or invalid appid in IStoreService response.")

        if last_appid is not None and next_last_appid == last_appid:
            # Protect against a broken page loop if Steam ever returns the same tail twice.
            print("Stopping because last_appid did not advance.")
            break

        last_appid = next_last_appid

        if len(apps) < page_size:
            # A short page usually means we reached the end of the catalog.
            print("Stopping because the last page was shorter than page_size.")
            break

    return collected


def choose_appids(
    app_records: Iterable[Dict[str, Any]],
    max_apps: Optional[int],
    sample_size: Optional[int],
    seed: int,
) -> List[int]:
    """Turn raw app-list records into the exact appids this run should target.

    This keeps the selection logic in one place, which makes it easy to switch
    between "take the first N" and "sample a smaller subset" for experiments.
    """
    appids = [
        int(record["appid"])
        for record in app_records
        if str(record.get("appid", "")).isdigit()
    ]

    if max_apps is not None:
        appids = appids[:max_apps]

    if sample_size is not None and sample_size < len(appids):
        rng = random.Random(seed)
        appids = rng.sample(appids, sample_size)

    return appids


def fetch_app_details(
    session: requests.Session,
    appid: int,
    language: str,
) -> Optional[Dict[str, Any]]:
    """Fetch store-page metadata for one app.

    This is the main source of features such as price, platforms, genres,
    developers, publishers, and system requirements.
    """
    payload = get_json(
        session,
        STORE_DETAILS_URL,
        params={"appids": appid, "cc": "CA", "l": language},
        debug=False,
    )
    if not payload:
        return None

    item = payload.get(str(appid), {})
    if not item.get("success"):
        return None

    data = item.get("data")
    return data if isinstance(data, dict) else None


def fetch_review_summary(
    session: requests.Session,
    appid: int,
    language: str,
) -> Optional[Dict[str, Any]]:
    """Fetch aggregated review stats for one app.

    We only need the summary numbers here, not the full review text, because the
    project target is built from positive vs. negative review counts.
    """
    payload = get_json(
        session,
        REVIEWS_URL_TEMPLATE.format(appid=appid),
        params={
            "json": 1,
            "language": language,
            "purchase_type": "all",
            "filter": "all",
            "num_per_page": 0,
        },
        debug=False,
    )
    if not payload:
        return None

    query_summary = payload.get("query_summary")
    return query_summary if isinstance(query_summary, dict) else None


def load_existing_appids(output_path: Path) -> Set[int]:
    """Read the existing JSONL file and collect appids already saved.

    This is what lets the collector resume later without starting over.
    """
    existing: Set[int] = set()

    if not output_path.exists():
        return existing

    with output_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # Skip broken lines instead of crashing the whole resume step.
                continue

            appid = record.get("appid")
            if isinstance(appid, int):
                existing.add(appid)

    return existing


def append_jsonl(records: Iterable[Dict[str, Any]], output_path: Path) -> None:
    """Append newly collected records to the raw JSONL file.

    Appending in chunks is safer than holding everything in memory until the end
    of a long run that might be interrupted.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(records: Any, output_path: Path) -> None:
    """Write ordinary JSON output such as the failed-appid list."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=2)


def collect_records(
    appids: Iterable[int],
    sleep_seconds: float,
    language: str,
    review_language: str,
    output_path: Path,
    flush_every: int = 25,
) -> List[int]:
    """Collect raw store details and review summaries for many app IDs.

    Design choice for this version:
    - try each app once
    - if appdetails fails, skip it for this run
    - save successes in chunks so partial progress is not lost
    """
    session = build_session()
    pending_records: List[Dict[str, Any]] = []
    failed_appids: List[int] = []

    appid_list = list(appids)
    progress = tqdm(total=len(appid_list), desc="Collecting Steam data")

    for appid in appid_list:
        details = fetch_app_details(session, appid, language=language)

        if details is None:
            # Skipping immediately avoids getting stuck in retry loops once Steam rate-limits the crawl.
            print(f"Skipping appid {appid} because appdetails failed.")
            failed_appids.append(appid)
            progress.update(1)
            time.sleep(sleep_seconds)
            continue

        review_summary = fetch_review_summary(session, appid, language=review_language)

        pending_records.append(
            {
                "appid": appid,
                "details": details,
                "review_summary": review_summary,
                "collected_at_unix": int(time.time()),
            }
        )

        if len(pending_records) >= flush_every:
            append_jsonl(pending_records, output_path)
            print(f"Flushed {len(pending_records)} new records to {output_path.name}.")
            pending_records = []

        progress.update(1)
        time.sleep(sleep_seconds)

    progress.close()

    if pending_records:
        append_jsonl(pending_records, output_path)
        print(f"Flushed {len(pending_records)} final records to {output_path.name}.")

    return failed_appids


def parse_manual_appids(raw_value: Optional[str]) -> Optional[List[int]]:
    """Parse a comma-separated testing list like '570,730,440'.

    This makes it easy to run a small smoke test without touching the full 20k target.
    """
    if not raw_value:
        return None

    appids: List[int] = []
    for token in raw_value.split(","):
        token = token.strip()
        if not token:
            continue
        if not token.isdigit():
            raise ValueError(f"Invalid appid in --manual-appids: {token}")
        appids.append(int(token))

    return appids if appids else None


def parse_args() -> argparse.Namespace:
    """Define command-line arguments for collection runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-apps",
        type=int,
        default=20000,
        help="Take the first N apps from the Steam app list.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Uniformly sample this many app IDs after applying --max-apps.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help="Random seed used for sampling.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=DEFAULT_SLEEP_SECONDS,
        help="Delay between API calls to reduce rate-limit issues.",
    )
    parser.add_argument(
        "--language",
        default=DEFAULT_LANGUAGE,
        help="Store details language.",
    )
    parser.add_argument(
        "--review-language",
        default=DEFAULT_REVIEW_LANGUAGE,
        help="Language filter for reviews.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RAW_DIR / "steam_raw.jsonl",
        help="Path to the output JSONL file.",
    )
    parser.add_argument(
        "--failed-output",
        type=Path,
        default=RAW_DIR / "failed_appids.json",
        help="Path to save failed appids.",
    )
    parser.add_argument(
        "--flush-every",
        type=int,
        default=25,
        help="Append to the JSONL file every N successful records.",
    )
    parser.add_argument(
        "--manual-appids",
        type=str,
        default=None,
        help="Optional comma-separated appids for smoke testing, e.g. 570,730,440",
    )
    return parser.parse_args()


def main() -> None:
    """Run one full collection pass.

    The workflow is:
    1. decide which appids we want
    2. remove ones already collected
    3. fetch the missing ones
    4. save failed appids for later inspection
    """
    ensure_directories()
    args = parse_args()

    manual_appids = parse_manual_appids(args.manual_appids)

    if manual_appids is not None:
        selected_appids = manual_appids
        print(f"Using manual appids: {selected_appids}")
    else:
        api_key = os.environ.get("STEAM_API_KEY")
        if not api_key:
            raise RuntimeError(
                "STEAM_API_KEY is not set. "
                "Set it in your environment or use --manual-appids for testing."
            )

        session = build_session()
        app_list = fetch_app_list(
            session=session,
            api_key=api_key,
            max_apps=args.max_apps,
            have_description_language=args.language,
        )
        selected_appids = choose_appids(
            app_records=app_list,
            max_apps=args.max_apps,
            sample_size=args.sample_size,
            seed=args.seed,
        )
        print(f"Selected {len(selected_appids)} appids from IStoreService.")

    existing_appids = load_existing_appids(args.output)
    print(f"Already have {len(existing_appids)} appids in {args.output.name}.")

    # Resume behavior happens here: only request games we do not already have on disk.
    appids_to_fetch = [appid for appid in selected_appids if appid not in existing_appids]
    print(f"Need to fetch {len(appids_to_fetch)} new appids this run.")

    failed_appids = collect_records(
        appids=appids_to_fetch,
        sleep_seconds=args.sleep_seconds,
        language=args.language,
        review_language=args.review_language,
        output_path=args.output,
        flush_every=args.flush_every,
    )

    write_json(failed_appids, args.failed_output)

    total_records_now = len(load_existing_appids(args.output))
    print(f"Total records now present in {args.output.resolve()}: {total_records_now}")
    print(f"Failed appids saved to {args.failed_output.resolve()}: {len(failed_appids)}")


if __name__ == "__main__":
    main()
