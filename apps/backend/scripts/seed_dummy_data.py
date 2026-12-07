#!/usr/bin/env python3
"""Fast deterministic dummy data seeder for PRSI / Doom Index.

Populates data/raw/, data/processed/, and data/exports/ using
data/processed_sample.csv plus synthetic outrage/neutral examples so
local training, evaluation, dashboards, and pipelines work out of the box
without downloading external datasets or models.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "data"
SAMPLE_CSV = DATA_DIR / "processed_sample.csv"

OUTRAGE_TEMPLATES = [
    "Unacceptable corporate greed. #Boycott{brand} starts today! Cancel {brand} now!",
    "Sick of the lies from {brand}. Massive backlash incoming over this scandal.",
    "Petition to hold {brand} accountable for this outrage. Share everywhere!",
    "Everyone is cancelling {brand} after what leaked this morning. Total disaster.",
    "How dare {brand} ignore customers like this? Disgusting behavior #Cancelled",
    "This controversy is blowing up fast — people are furious at {brand}!",
]

NEUTRAL_TEMPLATES = [
    "Tried the new {brand} update this morning and it works smoothly so far.",
    "Quarterly product notes from {brand} look fairly standard for this release.",
    "Comparing {brand} with two alternatives for our team workflow this week.",
    "Had a helpful support call with {brand} earlier today, issue resolved quickly.",
    "Interesting design choices in the latest {brand} release notes.",
    "Just picking up groceries and checking out the new {brand} packaging.",
]

BRANDS = ["MegaCorp", "CloudWave", "ApexRetail", "NovaTech", "PulseMedia", "VeloBank"]


def _derive_label(row: pd.Series) -> int:
    flag_cols = [
        "is_toxic",
        "has_cancel",
        "has_cancelled",
        "has_backlash",
        "has_controversy",
        "has_boycott",
        "has_outrage",
        "has_petition",
    ]
    score = sum(int(bool(row.get(c, 0))) for c in flag_cols)
    return 1 if score >= 1 else 0


def _build_synthetic_rows(count: int, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    base_time = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    rows: list[dict] = []

    for i in range(count):
        is_outrage = i % 2 == 0
        brand = rng.choice(BRANDS)
        if is_outrage:
            text = rng.choice(OUTRAGE_TEMPLATES).format(brand=brand)
            doom_score = round(rng.uniform(62.0, 97.5), 2)
            polarity = round(rng.uniform(-0.92, -0.35), 3)
            intensity = round(rng.uniform(0.65, 0.98), 3)
            keyword = rng.choice(["boycott", "backlash", "outrage", "cancel"])
        else:
            text = rng.choice(NEUTRAL_TEMPLATES).format(brand=brand)
            doom_score = round(rng.uniform(4.0, 38.0), 2)
            polarity = round(rng.uniform(0.05, 0.78), 3)
            intensity = round(rng.uniform(0.05, 0.35), 3)
            keyword = "timeline"

        ts = base_time + timedelta(minutes=17 * i)
        rows.append(
            {
                "tweet_id": f"seed_{i:05d}",
                "keyword": keyword,
                "text": text,
                "created_at": ts.isoformat(),
                "user_id": f"u_{10000 + (i % 120)}",
                "username": f"user_{i % 120}",
                "name": f"User {i % 120}",
                "followers": rng.randint(50, 250000),
                "verified": bool(rng.random() < 0.15),
                "likes": rng.randint(5, 12000) if is_outrage else rng.randint(0, 400),
                "retweets": rng.randint(2, 4500) if is_outrage else rng.randint(0, 60),
                "replies": rng.randint(1, 900) if is_outrage else rng.randint(0, 25),
                "hashtags": f"#Boycott{brand}" if is_outrage else "",
                "media_count": 0.0,
                "media_info": "[]",
                "is_reply": False,
                "is_retweet": False,
                "sentiment_vader": polarity,
                "sentiment_transformer": polarity,
                "sentiment_text_length": len(text),
                "sentiment_overall_sentiment": "negative" if is_outrage else "positive",
                "text_length": len(text),
                "word_count": len(text.split()),
                "hashtag_count": 1 if is_outrage else 0,
                "sentiment_polarity": polarity,
                "sentiment_intensity": intensity,
                "is_toxic": int(is_outrage and rng.random() < 0.75),
                "hour": float(ts.hour),
                "day_of_week": float(ts.weekday()),
                "has_cancel": int("cancel" in text.lower()),
                "has_cancelled": int("cancelled" in text.lower()),
                "has_backlash": int("backlash" in text.lower()),
                "has_controversy": int("controversy" in text.lower()),
                "has_boycott": int("boycott" in text.lower()),
                "has_outrage": int("outrage" in text.lower()),
                "has_petition": int("petition" in text.lower()),
                "doom_score": doom_score,
                "label": int(is_outrage),
                "weak_label": int(is_outrage),
                "platform": rng.choice(["twitter", "reddit"]),
            }
        )
    return rows


def main() -> None:
    raw_dir = DATA_DIR / "raw"
    proc_dir = DATA_DIR / "processed"
    exp_dir = DATA_DIR / "exports"
    for d in (raw_dir, proc_dir, exp_dir, DATA_DIR / "models"):
        d.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    if SAMPLE_CSV.exists():
        base_df = pd.read_csv(SAMPLE_CSV)
        base_df["label"] = base_df.apply(_derive_label, axis=1)
        base_df["weak_label"] = base_df["label"]
        base_df["doom_score"] = base_df["label"].map(lambda x: 78.5 if x == 1 else 21.0)
        base_df["platform"] = "twitter"
        frames.append(base_df)

    synth_df = pd.DataFrame(_build_synthetic_rows(count=304, seed=42))
    frames.append(synth_df)

    full_df = pd.concat(frames, ignore_index=True)
    full_df["text"] = full_df["text"].fillna("").astype(str)
    full_df["label"] = full_df["label"].fillna(0).astype(int)
    full_df["weak_label"] = full_df["weak_label"].fillna(full_df["label"]).astype(int)
    full_df = full_df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    n = len(full_df)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)

    train_df = full_df.iloc[:n_train].reset_index(drop=True)
    val_df = full_df.iloc[n_train : n_train + n_val].reset_index(drop=True)
    test_df = full_df.iloc[n_train + n_val :].reset_index(drop=True)

    train_df.to_csv(proc_dir / "train.csv", index=False)
    val_df.to_csv(proc_dir / "val.csv", index=False)
    test_df.to_csv(proc_dir / "test.csv", index=False)
    full_df.to_csv(proc_dir / "weak_labeled.csv", index=False)

    parquet_written: list[str] = []
    for name in ("unified_train.parquet", "weak_labels.parquet", "labeled_doom.parquet"):
        try:
            full_df.to_parquet(proc_dir / name, index=False)
            parquet_written.append(name)
        except Exception:
            pass

    raw_cols = ["tweet_id", "text", "platform", "created_at", "likes", "retweets", "label"]
    raw_subset = full_df.iloc[:200][raw_cols]
    raw_subset.to_csv(raw_dir / "sample_posts.csv", index=False)
    with open(raw_dir / "sample_posts.json", "w", encoding="utf-8") as f:
        json.dump(raw_subset.to_dict(orient="records"), f, indent=2)

    summary = {
        "seeded_at": datetime.now(timezone.utc).isoformat(),
        "total_rows": n,
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "positive_ratio": round(float(full_df["label"].mean()), 4),
        "parquet_files": parquet_written,
    }
    with open(exp_dir / "seed_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
