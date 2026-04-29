# create_pseudo_labels.py

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
import polars as pl

from features_multilingual import prepare_features, NUM_COLS


def read_data(data_path, sample_size, seed):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Veri dosyası bulunamadı: {data_path}")

    print("Parquet okunuyor...")

    df = pl.scan_parquet(data_path).head(sample_size).collect().to_pandas()

    if len(df) <= sample_size:
        return df.reset_index(drop=True)

    return df.sample(n=sample_size, random_state=seed).reset_index(drop=True)


def safe_quantile(series, value, fallback):
    try:
        x = float(np.nanquantile(series.astype(float), value))
        if np.isfinite(x):
            return x
    except Exception:
        pass
    return fallback


def build_thresholds(df):
    return {
        "dup_q95": max(safe_quantile(df["text_duplicate_count"], 0.95, 2.0), 2.0),
        "dup_q99": max(safe_quantile(df["text_duplicate_count"], 0.99, 5.0), 5.0),
        "author_q90": max(safe_quantile(df["author_post_frequency"], 0.90, 5.0), 5.0),
        "author_q97": max(safe_quantile(df["author_post_frequency"], 0.97, 15.0), 15.0),
        "link_density_q97": max(safe_quantile(df["link_density"], 0.97, 0.08), 0.08),
        "mention_density_q97": max(safe_quantile(df["mention_density"], 0.97, 0.12), 0.12),
        "hashtag_q97": max(safe_quantile(df["hashtag_count"], 0.97, 4.0), 4.0),
        "rapid_ratio_q95": max(safe_quantile(df["author_rapid_post_ratio"], 0.95, 0.15), 0.15),
        "punctuation_q97": max(safe_quantile(df["punctuation_intensity"], 0.97, 0.50), 0.50),
        "short_word_limit": 5.0,
    }


def make_weak_labels(df, t):
    risk = np.zeros(len(df), dtype=np.float32)
    reasons = [[] for _ in range(len(df))]

    def add(mask, weight, reason):
        idx = np.where(mask)[0]
        risk[idx] += weight
        for i in idx:
            reasons[i].append(reason)

    add(df["text_duplicate_count"].values >= t["dup_q99"], 0.35, "very_high_duplicate_text")
    add(
        (df["text_duplicate_count"].values >= t["dup_q95"])
        & (df["text_duplicate_count"].values >= 3),
        0.18,
        "high_duplicate_text",
    )
    add(df["author_post_frequency"].values >= t["author_q97"], 0.25, "very_high_author_frequency")
    add(
        (df["author_post_frequency"].values >= t["author_q90"])
        & (df["author_post_frequency"].values >= 5),
        0.12,
        "high_author_frequency",
    )
    add(df["is_rapid_repeat_post"].values == 1, 0.20, "rapid_repeat_post")
    add(df["author_rapid_post_ratio"].values >= t["rapid_ratio_q95"], 0.15, "rapid_author_pattern")
    add(
        (df["link_count"].values >= 2)
        | (df["link_density"].values >= t["link_density_q97"]),
        0.15,
        "link_heavy_content",
    )
    add(
        (df["mention_count"].values >= 3)
        | (df["mention_density"].values >= t["mention_density_q97"]),
        0.12,
        "mention_heavy_content",
    )
    add(df["hashtag_count"].values >= t["hashtag_q97"], 0.10, "hashtag_heavy_content")
    add(
        (df["word_count"].values <= t["short_word_limit"])
        & (df["link_count"].values >= 1),
        0.10,
        "short_link_post",
    )
    add(
        (df["uppercase_ratio"].values >= 0.50)
        & (df["punctuation_intensity"].values >= t["punctuation_q97"]),
        0.08,
        "shouty_punctuation",
    )

    risk = np.clip(risk, 0.0, 1.0)

    label = np.full(len(df), -1, dtype=np.int8)

    manipulative = risk >= 0.55

    organic = (
        (risk <= 0.08)
        & (df["text_duplicate_count"].values <= 1)
        & (df["author_post_frequency"].values <= t["author_q90"])
        & (df["link_count"].values == 0)
        & (df["mention_count"].values <= 1)
        & (df["hashtag_count"].values <= 2)
        & (df["is_rapid_repeat_post"].values == 0)
        & (df["word_count"].values >= 5)
        & (df["word_count"].values <= 120)
    )

    label[manipulative] = 1
    label[organic] = 0

    reason_text = [";".join(x) if x else "clean_low_risk" for x in reasons]
    return label, risk, reason_text


def balance_labels(df, max_per_class, seed):
    parts = []

    for label in [0, 1]:
        part = df[df["weak_label"] == label]
        if len(part) == 0:
            continue

        take = min(len(part), max_per_class)
        parts.append(part.sample(n=take, random_state=seed))

    if not parts:
        return df.iloc[0:0].copy()

    return (
        pd.concat(parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="datathonFINAL.parquet")
    parser.add_argument("--output", default="pseudo_train.parquet")
    parser.add_argument("--feature_stats", default="weak_feature_stats.pkl")
    parser.add_argument("--report", default="pseudo_label_report.json")
    parser.add_argument("--sample_size", type=int, default=600000)
    parser.add_argument("--max_per_class", type=int, default=250000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw = read_data(args.data_path, args.sample_size, args.seed)
    print(f"Okunan satır: {len(raw):,}")

    print("Feature çıkarılıyor...")
    featured, feature_stats = prepare_features(raw, fit=True)

    print("Weak label üretiliyor...")
    thresholds = build_thresholds(featured)
    labels, weak_risk, weak_reasons = make_weak_labels(featured, thresholds)

    featured["weak_label"] = labels
    featured["weak_risk_score"] = weak_risk
    featured["weak_label_reasons"] = weak_reasons

    usable = featured[featured["weak_label"].isin([0, 1])].copy()
    balanced = balance_labels(usable, args.max_per_class, args.seed)

    keep_cols = [
        "original_text",
        "english_keywords",
        "combined_text",
        "language",
        "url",
        "main_emotion",
        "primary_theme",
        "author_hash",
        "date",
        "weak_label",
        "weak_risk_score",
        "weak_label_reasons",
    ] + NUM_COLS

    keep_cols = [c for c in keep_cols if c in balanced.columns]
    balanced = balanced[keep_cols]

    balanced.to_parquet(args.output, index=False)
    joblib.dump(feature_stats, args.feature_stats)

    report = {
        "raw_rows": int(len(raw)),
        "usable_rows_before_balance": int(len(usable)),
        "output_rows": int(len(balanced)),
        "label_counts": {
            str(k): int(v)
            for k, v in balanced["weak_label"].value_counts().sort_index().items()
        },
        "thresholds": thresholds,
        "num_cols": NUM_COLS,
    }

    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Yazıldı: {args.output}")
    print(f"Yazıldı: {args.feature_stats}")
    print(f"Yazıldı: {args.report}")


if __name__ == "__main__":
    main()