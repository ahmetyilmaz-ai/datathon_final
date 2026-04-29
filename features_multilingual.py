import re
import numpy as np
import pandas as pd

CAT_COLS = [
    "language",
    "url",
    "primary_theme",
    "main_emotion",
]

NUM_COLS = [
    "sentiment",
    "sentiment_abs",

    "hashtag_count",
    "link_count",
    "mention_count",

    "text_len",
    "word_count",
    "unique_word_ratio",
    "uppercase_ratio",
    "digit_ratio",
    "non_alpha_ratio",

    "hashtag_density",
    "link_density",
    "mention_density",

    "exclamation_count",
    "question_count",
    "punctuation_intensity",

    "is_night_post",
    "time_since_last_post_log",
    "is_rapid_repeat_post",
    "author_median_gap_log",
    "author_gap_cv",
    "author_rapid_post_ratio",

    "text_duplicate_log",
    "author_post_frequency_log",
    "platform_frequency",
    "language_frequency",
    "theme_frequency",
    "hour_frequency",
]

def normalize_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"@\w+", " USER ", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def safe_word_count(text):
    text = str(text)
    if not text.strip():
        return 0
    return len(text.split())

def unique_word_ratio(text):
    words = str(text).lower().split()
    if not words:
        return 0.0
    return len(set(words)) / len(words)

def uppercase_ratio(text):
    chars = [c for c in str(text) if c.isalpha()]
    if not chars:
        return 0.0
    return sum(c.isupper() for c in chars) / len(chars)

def digit_ratio(text):
    text = str(text)
    if not text:
        return 0.0
    return sum(c.isdigit() for c in text) / len(text)

def non_alpha_ratio(text):
    text = str(text)
    if not text:
        return 0.0
    return sum((not c.isalpha()) and (not c.isspace()) for c in text) / len(text)

def count_urls(text):
    text = str(text).lower()
    pattern = r"(https?://\S+|www\.\S+|\b\S+\.(com|net|org|io|co|ly|me|app|dev|ai)\b)"
    return len(re.findall(pattern, text))

def count_mentions(text):
    return len(re.findall(r"@\w+", str(text)))

def build_frequency_map(series, normalize=False):
    counts = series.fillna("UNKNOWN").astype(str).value_counts(dropna=False)
    if normalize:
        total = max(float(counts.sum()), 1.0)
        return (counts / total).to_dict()
    return counts.to_dict()

def add_author_timing_features(df, feature_stats=None, fit=False):
    parsed_date = pd.to_datetime(df["date"], errors="coerce", utc=True)
    df["post_hour"] = parsed_date.dt.hour.fillna(-1).astype(int)
    df["is_night_post"] = df["post_hour"].apply(lambda h: 1 if h in [0, 1, 2, 3, 4, 5] else 0)

    timing = pd.DataFrame(
        {
            "row_index": np.arange(len(df)),
            "author_hash": df["author_hash"].astype(str).values,
            "parsed_date": parsed_date,
        }
    )
    timing = timing.sort_values(
        ["author_hash", "parsed_date", "row_index"],
        na_position="last",
    )
    timing["time_since_last_post_sec"] = (
        timing.groupby("author_hash")["parsed_date"].diff().dt.total_seconds()
    )
    timing["time_since_last_post_sec"] = timing["time_since_last_post_sec"].where(
        timing["time_since_last_post_sec"] >= 0
    )

    valid_gaps = timing.dropna(subset=["time_since_last_post_sec"]).copy()
    
    if fit:
        default_gap_sec = (
            float(valid_gaps["time_since_last_post_sec"].median())
            if len(valid_gaps) > 0
            else 86400.0
        )
    else:
        default_gap_sec = feature_stats.get("default_time_since_last_post_sec", 86400.0)

    row_gap = timing.set_index("row_index")["time_since_last_post_sec"].reindex(
        np.arange(len(df))
    )
    df["time_since_last_post_sec"] = row_gap.fillna(default_gap_sec).astype(float)
    df["time_since_last_post_log"] = np.log1p(
        df["time_since_last_post_sec"].clip(lower=0)
    )
    df["is_rapid_repeat_post"] = (row_gap.fillna(np.inf) <= 120).astype(int)

    timing_stats = {}
    if fit:
        if len(valid_gaps) == 0:
            timing_stats = {
                "author_median_gap_sec_map": {},
                "author_gap_cv_map": {},
                "author_rapid_post_ratio_map": {},
                "default_time_since_last_post_sec": default_gap_sec,
                "default_author_median_gap_sec": default_gap_sec,
                "default_author_gap_cv": 1.0,
                "default_author_rapid_post_ratio": 0.0,
            }
        else:
            gap_summary = (
                valid_gaps.groupby("author_hash")["time_since_last_post_sec"]
                .agg(["median", "mean", "std", "count"])
                .fillna(0.0)
            )
            rapid_ratio = (
                valid_gaps.assign(
                    rapid_gap=(valid_gaps["time_since_last_post_sec"] <= 120).astype(float)
                )
                .groupby("author_hash")["rapid_gap"]
                .mean()
            )

            raw_cv = gap_summary["std"] / gap_summary["mean"].clip(lower=1.0)
            stable_cv = raw_cv[gap_summary["count"] >= 3]
            default_author_gap_cv = float(stable_cv.median()) if len(stable_cv) > 0 else 1.0

            gap_summary["author_gap_cv"] = raw_cv.where(
                gap_summary["count"] >= 3,
                default_author_gap_cv,
            )
            gap_summary["author_rapid_post_ratio"] = rapid_ratio.reindex(
                gap_summary.index
            ).fillna(0.0)

            timing_stats = {
                "author_median_gap_sec_map": gap_summary["median"].to_dict(),
                "author_gap_cv_map": gap_summary["author_gap_cv"].to_dict(),
                "author_rapid_post_ratio_map": gap_summary["author_rapid_post_ratio"].to_dict(),
                "default_time_since_last_post_sec": default_gap_sec,
                "default_author_median_gap_sec": float(gap_summary["median"].median()),
                "default_author_gap_cv": default_author_gap_cv,
                "default_author_rapid_post_ratio": 0.0,
            }
    else:
        timing_stats = feature_stats

    df["author_median_gap_sec"] = df["author_hash"].map(
        timing_stats.get("author_median_gap_sec_map", {})
    ).fillna(timing_stats.get("default_author_median_gap_sec", default_gap_sec))
    df["author_median_gap_log"] = np.log1p(df["author_median_gap_sec"].clip(lower=0))
    df["author_gap_cv"] = df["author_hash"].map(
        timing_stats.get("author_gap_cv_map", {})
    ).fillna(timing_stats.get("default_author_gap_cv", 1.0))
    df["author_rapid_post_ratio"] = df["author_hash"].map(
        timing_stats.get("author_rapid_post_ratio_map", {})
    ).fillna(timing_stats.get("default_author_rapid_post_ratio", 0.0))

    return timing_stats


def prepare_features(df, feature_stats=None, fit=False):
    df = df.copy()

    required_defaults = {
        "original_text": "",
        "english_keywords": "",
        "sentiment": 0.0,
        "language": "UNKNOWN",
        "url": "UNKNOWN",
        "main_emotion": "UNKNOWN",
        "primary_theme": "UNKNOWN",
        "date": "1970-01-01 12:00:00",
        "author_hash": "UNKNOWN",
    }

    for col, default in required_defaults.items():
        if col not in df.columns:
            df[col] = default
        df[col] = df[col].fillna(default)

    df["original_text"] = df["original_text"].astype(str)
    df["english_keywords"] = df["english_keywords"].astype(str)

    for col in CAT_COLS:
        df[col] = df[col].fillna("UNKNOWN").astype(str)

    df["author_hash"] = df["author_hash"].fillna("UNKNOWN").astype(str)

    df["sentiment"] = pd.to_numeric(df["sentiment"], errors="coerce").fillna(0.0)
    df["sentiment_abs"] = df["sentiment"].abs()

    df["normalized_text"] = df["original_text"].apply(normalize_text)

    df["text_len"] = df["original_text"].apply(len)
    df["word_count"] = df["original_text"].apply(safe_word_count)
    df["unique_word_ratio"] = df["original_text"].apply(unique_word_ratio)
    df["uppercase_ratio"] = df["original_text"].apply(uppercase_ratio)
    df["digit_ratio"] = df["original_text"].apply(digit_ratio)
    df["non_alpha_ratio"] = df["original_text"].apply(non_alpha_ratio)

    df["hashtag_count"] = df["original_text"].apply(lambda x: str(x).count("#"))
    df["link_count"] = df["original_text"].apply(count_urls)
    df["mention_count"] = df["original_text"].apply(count_mentions)

    df["hashtag_density"] = df["hashtag_count"] / df["word_count"].clip(lower=1)
    df["link_density"] = df["link_count"] / df["word_count"].clip(lower=1)
    df["mention_density"] = df["mention_count"] / df["word_count"].clip(lower=1)

    df["exclamation_count"] = df["original_text"].apply(lambda x: str(x).count("!"))
    df["question_count"] = df["original_text"].apply(lambda x: str(x).count("?"))
    df["punctuation_intensity"] = (
        df["exclamation_count"] + df["question_count"]
    ) / df["word_count"].clip(lower=1)

    timing_stats = add_author_timing_features(df, feature_stats=feature_stats, fit=fit)

    if fit:
        text_count_map = build_frequency_map(df["normalized_text"], normalize=False)
        author_count_map = build_frequency_map(df["author_hash"], normalize=False)

        platform_frequency_map = build_frequency_map(df["url"], normalize=True)
        language_frequency_map = build_frequency_map(df["language"], normalize=True)
        theme_frequency_map = build_frequency_map(df["primary_theme"], normalize=True)
        hour_frequency_map = build_frequency_map(df["post_hour"].astype(str), normalize=True)
    else:
        text_count_map = feature_stats.get("text_count_map", {})
        author_count_map = feature_stats.get("author_count_map", {})

        platform_frequency_map = feature_stats.get("platform_frequency_map", {})
        language_frequency_map = feature_stats.get("language_frequency_map", {})
        theme_frequency_map = feature_stats.get("theme_frequency_map", {})
        hour_frequency_map = feature_stats.get("hour_frequency_map", {})

    df["text_duplicate_count"] = df["normalized_text"].map(text_count_map).fillna(feature_stats.get("default_text_duplicate_count", 1.0) if not fit else 1.0)
    df["author_post_frequency"] = df["author_hash"].map(author_count_map).fillna(feature_stats.get("default_author_post_frequency", 1.0) if not fit else 1.0)

    df["platform_frequency"] = df["url"].map(platform_frequency_map).fillna(feature_stats.get("default_frequency", 0.0) if not fit else 0.0)
    df["language_frequency"] = df["language"].map(language_frequency_map).fillna(feature_stats.get("default_frequency", 0.0) if not fit else 0.0)
    df["theme_frequency"] = df["primary_theme"].map(theme_frequency_map).fillna(feature_stats.get("default_frequency", 0.0) if not fit else 0.0)
    df["hour_frequency"] = df["post_hour"].astype(str).map(hour_frequency_map).fillna(feature_stats.get("default_frequency", 0.0) if not fit else 0.0)

    df["text_duplicate_log"] = np.log1p(df["text_duplicate_count"])
    df["author_post_frequency_log"] = np.log1p(df["author_post_frequency"])

    df["combined_text"] = (
        df["original_text"].fillna("").astype(str)
        + " "
        + df["english_keywords"].fillna("").astype(str)
    )

    for col in NUM_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    if fit:
        feature_stats = {
            "text_count_map": text_count_map,
            "author_count_map": author_count_map,
            "platform_frequency_map": platform_frequency_map,
            "language_frequency_map": language_frequency_map,
            "theme_frequency_map": theme_frequency_map,
            "hour_frequency_map": hour_frequency_map,
            "default_text_duplicate_count": 1.0,
            "default_author_post_frequency": float(np.median(list(author_count_map.values()))) if author_count_map else 1.0,
            "default_frequency": 0.0,
        }
        feature_stats.update(timing_stats)
        return df, feature_stats
    else:
        return df, feature_stats
