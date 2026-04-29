# inference.py
# -*- coding: utf-8 -*-

import os
import re
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer


MODEL_PATH = "multilingual_autoencoder.pth"
COUNT_ENCODER_PATH = "multilingual_count_encoder.pkl"
NUM_SCALER_PATH = "multilingual_num_scaler.pkl"
CALIBRATION_PATH = "multilingual_score_calibration.json"
MODEL_CONFIG_PATH = "multilingual_model_config.json"
FEATURE_STATS_PATH = "multilingual_feature_stats.pkl"
LATENT_ISOLATION_FOREST_PATH = "multilingual_latent_isolation_forest.pkl"
LATENT_SCALER_PATH = "multilingual_latent_scaler.pkl"
LATENT_CALIBRATION_PATH = "multilingual_latent_calibration.json"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

embedding_model = None
autoencoder = None
count_encoder = None
num_scaler = None
calibration = None
model_config = None
feature_stats = None
latent_isolation_forest = None
latent_scaler = None
latent_calibration = None


class AnomalyAutoencoder(nn.Module):
    def __init__(self, input_dim):
        super(AnomalyAutoencoder, self).__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.15),

            nn.Linear(128, 48),
            nn.ReLU(),

            nn.Linear(48, 20),
        )

        self.decoder = nn.Sequential(
            nn.Linear(20, 48),
            nn.ReLU(),

            nn.Linear(48, 128),
            nn.ReLU(),
            nn.Dropout(0.15),

            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(256, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out


def load_artifacts():
    global embedding_model
    global autoencoder
    global count_encoder
    global num_scaler
    global calibration
    global model_config
    global feature_stats
    global latent_isolation_forest
    global latent_scaler
    global latent_calibration

    required_files = [
        MODEL_PATH,
        COUNT_ENCODER_PATH,
        NUM_SCALER_PATH,
        CALIBRATION_PATH,
        MODEL_CONFIG_PATH,
        FEATURE_STATS_PATH,
    ]

    missing = [path for path in required_files if not os.path.exists(path)]

    if missing:
        raise FileNotFoundError(
            "Eksik dosyalar: "
            + ", ".join(missing)
            + ". Önce python train_multilingual_anomaly.py çalıştır."
        )

    if model_config is None:
        with open(MODEL_CONFIG_PATH, "r", encoding="utf-8") as f:
            model_config = json.load(f)

    if calibration is None:
        with open(CALIBRATION_PATH, "r", encoding="utf-8") as f:
            calibration = json.load(f)

    if feature_stats is None:
        feature_stats = joblib.load(FEATURE_STATS_PATH)

    latent_files = [
        LATENT_ISOLATION_FOREST_PATH,
        LATENT_SCALER_PATH,
        LATENT_CALIBRATION_PATH,
    ]
    latent_available = all(os.path.exists(path) for path in latent_files)

    if latent_available and latent_isolation_forest is None:
        latent_isolation_forest = joblib.load(LATENT_ISOLATION_FOREST_PATH)

    if latent_available and latent_scaler is None:
        latent_scaler = joblib.load(LATENT_SCALER_PATH)

    if latent_available and latent_calibration is None:
        with open(LATENT_CALIBRATION_PATH, "r", encoding="utf-8") as f:
            latent_calibration = json.load(f)

    if embedding_model is None:
        embedding_model = SentenceTransformer(
            model_config["embedding_model_name"],
            device=device,
        )

    if count_encoder is None:
        count_encoder = joblib.load(COUNT_ENCODER_PATH)

    if num_scaler is None:
        num_scaler = joblib.load(NUM_SCALER_PATH)

    if autoencoder is None:
        input_dim = int(model_config["input_dim"])
        autoencoder = AnomalyAutoencoder(input_dim).to(device)
        state_dict = torch.load(MODEL_PATH, map_location=device)
        autoencoder.load_state_dict(state_dict)
        autoencoder.eval()


def build_input_dataframe(content_dict):
    data = {
        "original_text": content_dict.get("original_text", "") or "",
        "english_keywords": content_dict.get("english_keywords", "") or "",
        "sentiment": float(content_dict.get("sentiment", 0.0) or 0.0),
        "language": content_dict.get("language", "UNKNOWN") or "UNKNOWN",
        "url": content_dict.get("url", "UNKNOWN") or "UNKNOWN",
        "main_emotion": content_dict.get("main_emotion", "UNKNOWN") or "UNKNOWN",
        "primary_theme": content_dict.get("primary_theme", "UNKNOWN") or "UNKNOWN",
        "date": content_dict.get("date") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "author_hash": content_dict.get("author_hash", "JURI_TEST_USER") or "JURI_TEST_USER",
    }

    return pd.DataFrame([data])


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


def map_with_default(series, mapping, default_value):
    return series.map(mapping).fillna(default_value)


def add_author_timing_features(df):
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

    row_gap = timing.set_index("row_index")["time_since_last_post_sec"].reindex(
        np.arange(len(df))
    )
    default_gap_sec = feature_stats.get("default_time_since_last_post_sec", 86400.0)

    author_median_gap_sec = map_with_default(
        df["author_hash"],
        feature_stats.get("author_median_gap_sec_map", {}),
        feature_stats.get("default_author_median_gap_sec", default_gap_sec),
    )

    df["time_since_last_post_sec"] = row_gap.fillna(author_median_gap_sec).fillna(
        default_gap_sec
    )
    df["time_since_last_post_log"] = np.log1p(
        pd.to_numeric(df["time_since_last_post_sec"], errors="coerce")
        .fillna(default_gap_sec)
        .clip(lower=0)
    )
    df["is_rapid_repeat_post"] = (row_gap.fillna(np.inf) <= 120).astype(int)

    df["author_median_gap_sec"] = author_median_gap_sec
    df["author_median_gap_log"] = np.log1p(
        pd.to_numeric(df["author_median_gap_sec"], errors="coerce")
        .fillna(default_gap_sec)
        .clip(lower=0)
    )
    df["author_gap_cv"] = map_with_default(
        df["author_hash"],
        feature_stats.get("author_gap_cv_map", {}),
        feature_stats.get("default_author_gap_cv", 1.0),
    )
    df["author_rapid_post_ratio"] = map_with_default(
        df["author_hash"],
        feature_stats.get("author_rapid_post_ratio_map", {}),
        feature_stats.get("default_author_rapid_post_ratio", 0.0),
    )


def prepare_features(df):
    df = df.copy()

    cat_cols = model_config["cat_cols"]
    num_cols = model_config["num_cols"]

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

    for col in cat_cols:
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

    add_author_timing_features(df)

    text_count_map = feature_stats.get("text_count_map", {})
    author_count_map = feature_stats.get("author_count_map", {})
    platform_frequency_map = feature_stats.get("platform_frequency_map", {})
    language_frequency_map = feature_stats.get("language_frequency_map", {})
    theme_frequency_map = feature_stats.get("theme_frequency_map", {})
    hour_frequency_map = feature_stats.get("hour_frequency_map", {})

    df["text_duplicate_count"] = map_with_default(
        df["normalized_text"],
        text_count_map,
        feature_stats.get("default_text_duplicate_count", 1.0),
    )

    df["author_post_frequency"] = map_with_default(
        df["author_hash"],
        author_count_map,
        feature_stats.get("default_author_post_frequency", 1.0),
    )

    df["platform_frequency"] = map_with_default(
        df["url"],
        platform_frequency_map,
        feature_stats.get("default_frequency", 0.0),
    )

    df["language_frequency"] = map_with_default(
        df["language"],
        language_frequency_map,
        feature_stats.get("default_frequency", 0.0),
    )

    df["theme_frequency"] = map_with_default(
        df["primary_theme"],
        theme_frequency_map,
        feature_stats.get("default_frequency", 0.0),
    )

    df["hour_frequency"] = map_with_default(
        df["post_hour"].astype(str),
        hour_frequency_map,
        feature_stats.get("default_frequency", 0.0),
    )

    df["text_duplicate_log"] = np.log1p(pd.to_numeric(df["text_duplicate_count"], errors="coerce").fillna(1.0))
    df["author_post_frequency_log"] = np.log1p(pd.to_numeric(df["author_post_frequency"], errors="coerce").fillna(1.0))

    df["combined_text"] = (
        df["original_text"].fillna("").astype(str)
        + " "
        + df["english_keywords"].fillna("").astype(str)
    )

    for col in num_cols:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    return df


def build_matrix(df, embedding_batch_size=64):
    cat_cols = model_config["cat_cols"]
    num_cols = model_config["num_cols"]

    texts = df["combined_text"].tolist()

    embeddings = embedding_model.encode(
        texts,
        batch_size=embedding_batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    encoded_cats = count_encoder.transform(df[cat_cols]).fillna(0.0)
    scaled_nums = num_scaler.transform(df[num_cols].values)

    X = np.hstack(
        [
            embeddings,
            encoded_cats.values,
            scaled_nums,
        ]
    ).astype(np.float32)

    return X


def reconstruction_error_to_anomaly_score(error):
    q50 = calibration["q50"]
    q75 = calibration["q75"]
    q90 = calibration["q90"]
    q95 = calibration["q95"]
    q99 = calibration["q99"]
    error_min = calibration["error_min"]

    if error <= q50:
        score = 0.05 + 0.20 * ((error - error_min) / max(q50 - error_min, 1e-9))
        bucket = "q00-q50 / normal bölge"
    elif error <= q75:
        score = 0.25 + 0.15 * ((error - q50) / max(q75 - q50, 1e-9))
        bucket = "q50-q75 / düşük sıra dışılık"
    elif error <= q90:
        score = 0.40 + 0.25 * ((error - q75) / max(q90 - q75, 1e-9))
        bucket = "q75-q90 / orta sıra dışılık"
    elif error <= q95:
        score = 0.65 + 0.15 * ((error - q90) / max(q95 - q90, 1e-9))
        bucket = "q90-q95 / yüksek sıra dışılık"
    elif error <= q99:
        score = 0.80 + 0.15 * ((error - q95) / max(q99 - q95, 1e-9))
        bucket = "q95-q99 / çok yüksek sıra dışılık"
    else:
        score = 0.97
        bucket = "q99+ / ekstrem anomali"

    return float(np.clip(score, 0.0, 1.0)), bucket


def latent_raw_score_to_anomaly_score(raw_score):
    q50 = latent_calibration["q50"]
    q75 = latent_calibration["q75"]
    q90 = latent_calibration["q90"]
    q95 = latent_calibration["q95"]
    q99 = latent_calibration["q99"]
    score_min = latent_calibration["raw_score_min"]

    if raw_score <= q50:
        score = 0.05 + 0.20 * ((raw_score - score_min) / max(q50 - score_min, 1e-9))
        bucket = "latent q00-q50 / normal latent bolge"
    elif raw_score <= q75:
        score = 0.25 + 0.15 * ((raw_score - q50) / max(q75 - q50, 1e-9))
        bucket = "latent q50-q75 / dusuk latent sira disilik"
    elif raw_score <= q90:
        score = 0.40 + 0.25 * ((raw_score - q75) / max(q90 - q75, 1e-9))
        bucket = "latent q75-q90 / orta latent sira disilik"
    elif raw_score <= q95:
        score = 0.65 + 0.15 * ((raw_score - q90) / max(q95 - q90, 1e-9))
        bucket = "latent q90-q95 / yuksek latent sira disilik"
    elif raw_score <= q99:
        score = 0.80 + 0.15 * ((raw_score - q95) / max(q99 - q95, 1e-9))
        bucket = "latent q95-q99 / cok yuksek latent sira disilik"
    else:
        score = 0.97
        bucket = "latent q99+ / ekstrem latent anomali"

    return float(np.clip(score, 0.0, 1.0)), bucket


def has_latent_isolation_forest():
    return (
        latent_isolation_forest is not None
        and latent_scaler is not None
        and latent_calibration is not None
    )


def combine_model_scores(reconstruction_anomaly_score, latent_if_anomaly_score):
    if latent_if_anomaly_score is None or not np.isfinite(latent_if_anomaly_score):
        return float(reconstruction_anomaly_score)

    blended = 0.65 * reconstruction_anomaly_score + 0.35 * latent_if_anomaly_score
    latent_floor = latent_if_anomaly_score * 0.80
    return float(np.clip(max(blended, latent_floor), 0.0, 1.0))


def calculate_structural_risk(row):
    """
    Dil bağımlı keyword listesine yaslanmadan, yapısal manipülasyon sinyali üretir.
    AI-yazımı tespit etmez; link, mention, yüzde/sayı, sembol, yoğunluk ve tekrar gibi
    sosyal medya manipülasyonu sinyallerine bakar.
    """
    text = str(row.get("original_text", "") or "")

    word_count = float(row.get("word_count", 0) or 0)
    link_count = float(row.get("link_count", 0) or 0)
    mention_count = float(row.get("mention_count", 0) or 0)
    hashtag_count = float(row.get("hashtag_count", 0) or 0)
    hashtag_density = float(row.get("hashtag_density", 0) or 0)
    link_density = float(row.get("link_density", 0) or 0)
    mention_density = float(row.get("mention_density", 0) or 0)
    digit_ratio_value = float(row.get("digit_ratio", 0) or 0)
    uppercase_ratio_value = float(row.get("uppercase_ratio", 0) or 0)
    non_alpha_ratio_value = float(row.get("non_alpha_ratio", 0) or 0)
    punctuation_intensity = float(row.get("punctuation_intensity", 0) or 0)
    text_duplicate_count = float(row.get("text_duplicate_count", 1) or 1)
    author_post_frequency = float(row.get("author_post_frequency", 1) or 1)
    time_since_value = row.get("time_since_last_post_sec", np.inf)
    time_since_last_post_sec = (
        float(time_since_value)
        if pd.notna(time_since_value)
        else np.inf
    )
    is_rapid_repeat_post = float(row.get("is_rapid_repeat_post", 0) or 0)
    author_median_gap_sec = float(row.get("author_median_gap_sec", np.inf) or np.inf)
    author_gap_cv = float(row.get("author_gap_cv", 1.0) or 1.0)
    author_rapid_post_ratio = float(row.get("author_rapid_post_ratio", 0.0) or 0.0)

    risk = 0.0
    reasons = []

    if link_count >= 1:
        add = min(0.22, 0.12 + 0.05 * link_count)
        risk += add
        reasons.append(f"Link/URL yönlendirme sinyali var: {int(link_count)} adet.")

    if mention_count >= 1:
        add = min(0.20, 0.10 + 0.04 * mention_count)
        risk += add
        reasons.append(f"Başka hesaba yönlendirme/mention var: {int(mention_count)} adet.")

    if hashtag_count >= 5 or hashtag_density >= 0.30:
        risk += 0.18
        reasons.append("Hashtag yoğunluğu normalden yüksek.")

    percent_patterns = [
        r"%\s*\d+",
        r"\d+\s*%",
        r"\d+[.,]?\d*\s*x\b",
    ]

    if any(re.search(pattern, text.lower()) for pattern in percent_patterns):
        risk += 0.28
        reasons.append("Yüzde/oran/katlama benzeri sayısal vaat yapısı var.")

    money_symbols = ["💸", "💰", "🤑", "$", "₺", "€", "£", "¥"]
    if any(symbol in text for symbol in money_symbols):
        risk += 0.10
        reasons.append("Para/kazanç çağrışımlı sembol veya emoji var.")

    if word_count <= 35 and digit_ratio_value >= 0.04:
        risk += 0.10
        reasons.append("Kısa metin içinde yoğun sayısal ifade var.")

    if punctuation_intensity >= 0.25:
        risk += 0.08
        reasons.append("Noktalama yoğunluğu yüksek.")

    if uppercase_ratio_value >= 0.45 and word_count >= 5:
        risk += 0.10
        reasons.append("Büyük harf oranı yüksek.")

    if non_alpha_ratio_value >= 0.22 and word_count >= 5:
        risk += 0.08
        reasons.append("Sembol/alfabe dışı karakter oranı yüksek.")

    if text_duplicate_count >= 3:
        risk += min(0.22, 0.08 + np.log1p(text_duplicate_count) / 20)
        reasons.append(f"Aynı/benzer metin eğitim verisinde {int(text_duplicate_count)} kez görülmüş.")

    if author_post_frequency >= 20:
        risk += min(0.18, 0.06 + np.log1p(author_post_frequency) / 30)
        reasons.append(f"Author paylaşım frekansı yüksek: {int(author_post_frequency)}.")

    if is_rapid_repeat_post >= 1:
        risk += 0.16
        reasons.append(
            f"Author zamanlama sinyali hizli: onceki gonderiden {int(time_since_last_post_sec)} sn sonra."
        )

    if author_rapid_post_ratio >= 0.25 and author_post_frequency >= 5:
        risk += 0.12
        reasons.append(
            f"Author gecmisinde hizli paylasim orani yuksek: %{author_rapid_post_ratio * 100:.1f}."
        )

    if (
        author_gap_cv <= 0.08
        and author_post_frequency >= 10
        and np.isfinite(author_median_gap_sec)
        and author_median_gap_sec <= 600
    ):
        risk += 0.10
        reasons.append("Author paylasim araliklari fazla duzenli gorunuyor.")

    if link_density >= 0.10 or mention_density >= 0.15:
        risk += 0.10
        reasons.append("Metin kısa olmasına rağmen yönlendirme yoğunluğu yüksek.")

    risk = float(np.clip(risk, 0.0, 1.0))
    return risk, reasons


def combine_scores(model_anomaly_score, structural_risk_score):
    blended = 0.75 * model_anomaly_score + 0.25 * structural_risk_score
    structural_floor = structural_risk_score * 0.85
    final_score = max(blended, structural_floor)
    return float(np.clip(final_score, 0.0, 1.0))


def calculate_reconstruction_errors(X, batch_size=512):
    errors = []

    autoencoder.eval()

    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.from_numpy(X[start:start + batch_size]).float().to(device)
            reconstructed = autoencoder(batch)
            mse = torch.mean((reconstructed - batch) ** 2, dim=1)
            errors.extend(mse.detach().cpu().numpy().tolist())

    return np.array(errors, dtype=np.float32)


def extract_latent_vectors(X, batch_size=512):
    latents = []

    autoencoder.eval()

    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.from_numpy(X[start:start + batch_size]).float().to(device)
            z = autoencoder.encoder(batch)
            latents.append(z.detach().cpu().numpy())

    return np.vstack(latents).astype(np.float32)


def calculate_latent_if_scores(X):
    if not has_latent_isolation_forest():
        raw_scores = np.full(len(X), np.nan, dtype=np.float32)
        anomaly_scores = np.full(len(X), np.nan, dtype=np.float32)
        buckets = ["latent-if unavailable"] * len(X)
        return raw_scores, anomaly_scores, buckets

    try:
        latents = extract_latent_vectors(X)
        scaled_latents = latent_scaler.transform(latents)
        raw_scores = -latent_isolation_forest.score_samples(scaled_latents)
    except Exception as exc:
        raw_scores = np.full(len(X), np.nan, dtype=np.float32)
        anomaly_scores = np.full(len(X), np.nan, dtype=np.float32)
        buckets = [f"latent-if unavailable: {exc}"] * len(X)
        return raw_scores, anomaly_scores, buckets

    anomaly_scores = []
    buckets = []
    for raw_score in raw_scores:
        score, bucket = latent_raw_score_to_anomaly_score(float(raw_score))
        anomaly_scores.append(score)
        buckets.append(bucket)

    return (
        np.array(raw_scores, dtype=np.float32),
        np.array(anomaly_scores, dtype=np.float32),
        buckets,
    )


def decision_from_risk(risk_pct):
    if risk_pct >= 70:
        return "Yüksek Risk", "[ UYARI ] MANIPULATIF / ANOMALI ICERIK"
    if risk_pct >= 45:
        return "Orta Risk", "[ DIKKAT ] SUPHELI ICERIK"
    return "Düşük Risk", "[ GUVENLI ] ORGANIK ICERIK"


def explain_content(
    row,
    reconstruction_error,
    model_anomaly_score,
    structural_risk_score,
    final_anomaly_score,
    calibration_bucket,
    reconstruction_anomaly_score=None,
    latent_if_anomaly_score=None,
    latent_if_bucket=None,
):
    reasons = []

    if len(str(row.get("original_text", "") or "").strip()) < 5:
        reasons.append("Metin çok kısa veya boş.")

    structural_risk, structural_reasons = calculate_structural_risk(row)

    signal_summary = []
    if reconstruction_anomaly_score is not None:
        signal_summary.append(f"autoencoder={float(reconstruction_anomaly_score):.3f}")
    if latent_if_anomaly_score is not None and np.isfinite(latent_if_anomaly_score):
        signal_summary.append(f"latent_if={float(latent_if_anomaly_score):.3f}")
    signal_summary.append(f"structural={float(structural_risk_score):.3f}")
    reasons.append("Ana skor bilesenleri: " + ", ".join(signal_summary) + ".")

    reasons.extend(structural_reasons)

    if final_anomaly_score >= 0.80:
        reasons.append("Final risk skoru bu içeriği yüksek anomalili bölgede konumlandırdı.")
    elif final_anomaly_score >= 0.55:
        reasons.append("Final risk skoru bu içeriği orta düzeyde sıra dışı buldu.")
    else:
        reasons.append("Final risk skoru bu içeriği eğitim dağılımına yakın buldu.")

    reasons.append(f"Model anomaly score: {model_anomaly_score:.4f}")
    if reconstruction_anomaly_score is not None:
        reasons.append(f"Reconstruction anomaly score: {float(reconstruction_anomaly_score):.4f}")
    if latent_if_anomaly_score is not None and np.isfinite(latent_if_anomaly_score):
        reasons.append(f"Latent Isolation Forest score: {float(latent_if_anomaly_score):.4f}")
        reasons.append(f"Latent bucket: {latent_if_bucket}")
    reasons.append(f"Structural risk score: {structural_risk_score:.4f}")
    reasons.append(f"Calibration bucket: {calibration_bucket}")
    reasons.append(f"Reconstruction error: {reconstruction_error:.8f}")

    if not reasons:
        reasons.append("Belirgin risk sinyali bulunamadı.")

    return reasons


def score_dataframe(df, include_reasons=False, embedding_batch_size=64):
    """
    Dashboard ve toplu değerlendirme için batch skor fonksiyonu.
    """
    load_artifacts()

    featured = prepare_features(df)
    X = build_matrix(featured, embedding_batch_size=embedding_batch_size)
    reconstruction_errors = calculate_reconstruction_errors(X)
    latent_raw_scores, latent_if_scores, latent_if_buckets = calculate_latent_if_scores(X)

    reconstruction_scores = []
    buckets = []

    for err in reconstruction_errors:
        score, bucket = reconstruction_error_to_anomaly_score(float(err))
        reconstruction_scores.append(score)
        buckets.append(bucket)

    model_scores = [
        combine_model_scores(reconstruction_score, latent_if_score)
        for reconstruction_score, latent_if_score in zip(reconstruction_scores, latent_if_scores)
    ]

    structural_scores = []
    structural_reasons_all = []

    for _, row in featured.iterrows():
        srisk, sreasons = calculate_structural_risk(row)
        structural_scores.append(srisk)
        structural_reasons_all.append(sreasons)

    final_scores = [
        combine_scores(model_score, structural_score)
        for model_score, structural_score in zip(model_scores, structural_scores)
    ]

    result = df.copy()

    result["reconstruction_error"] = reconstruction_errors
    result["reconstruction_anomaly_score"] = np.array(reconstruction_scores)
    result["latent_if_raw_score"] = latent_raw_scores
    result["latent_if_anomaly_score"] = latent_if_scores
    result["latent_if_bucket"] = latent_if_buckets
    result["model_anomaly_score"] = np.array(model_scores)
    result["structural_risk_score"] = np.array(structural_scores)
    result["final_anomaly_score"] = np.array(final_scores)
    result["calibration_bucket"] = buckets

    result["risk_score_pct"] = np.round(result["final_anomaly_score"] * 100, 2)
    result["organic_score_pct"] = np.round(100 - result["risk_score_pct"], 2)

    labels = []
    decisions = []

    for risk_pct in result["risk_score_pct"]:
        risk_level, decision = decision_from_risk(float(risk_pct))
        labels.append(risk_level)
        decisions.append(decision)

    result["risk_level"] = labels
    result["decision"] = decisions
    result["is_manipulative"] = result["risk_score_pct"] >= 70

    feature_cols = [
        "hashtag_count",
        "link_count",
        "mention_count",
        "word_count",
        "unique_word_ratio",
        "uppercase_ratio",
        "digit_ratio",
        "non_alpha_ratio",
        "text_duplicate_count",
        "author_post_frequency",
        "time_since_last_post_sec",
        "is_rapid_repeat_post",
        "author_median_gap_sec",
        "author_gap_cv",
        "author_rapid_post_ratio",
    ]

    for col in feature_cols:
        if col in featured.columns:
            result[col] = featured[col].values

    if include_reasons:
        all_reasons = []
        for i, (_, row) in enumerate(featured.iterrows()):
            reasons = explain_content(
                row,
                reconstruction_error=float(reconstruction_errors[i]),
                model_anomaly_score=float(model_scores[i]),
                structural_risk_score=float(structural_scores[i]),
                final_anomaly_score=float(final_scores[i]),
                calibration_bucket=buckets[i],
                reconstruction_anomaly_score=float(reconstruction_scores[i]),
                latent_if_anomaly_score=float(latent_if_scores[i]),
                latent_if_bucket=latent_if_buckets[i],
            )
            all_reasons.append(" | ".join(reasons))

        result["risk_reasons"] = all_reasons

    return result


def evaluate_content(content_dict):
    try:
        df = build_input_dataframe(content_dict)
        scored = score_dataframe(df, include_reasons=True, embedding_batch_size=32)

        row = scored.iloc[0]

        return {
            "orjinal_metin": content_dict.get("original_text", "Verilmedi"),
            "organiklik_puani": round(float(row["organic_score_pct"]), 2),
            "risk_puani": round(float(row["risk_score_pct"]), 2),
            "risk_seviyesi": row["risk_level"],
            "karar_sonucu": row["decision"],
            "nedenler": str(row.get("risk_reasons", "")).split(" | "),
            "teknik_ozet": {
                "device": str(device),
                "model_type": (
                    "Multilingual SentenceTransformer + Autoencoder + Latent IF + Structural Risk"
                    if has_latent_isolation_forest()
                    else "Multilingual SentenceTransformer + Autoencoder + Structural Risk"
                ),
                "embedding_model": model_config["embedding_model_name"],
                "reconstruction_error": round(float(row["reconstruction_error"]), 8),
                "calibration_bucket": row["calibration_bucket"],
                "reconstruction_anomaly_score": round(float(row["reconstruction_anomaly_score"]), 4),
                "latent_if_enabled": bool(has_latent_isolation_forest()),
                "latent_if_anomaly_score": (
                    round(float(row["latent_if_anomaly_score"]), 4)
                    if np.isfinite(float(row["latent_if_anomaly_score"]))
                    else None
                ),
                "latent_if_bucket": row.get("latent_if_bucket"),
                "model_anomaly_score": round(float(row["model_anomaly_score"]), 4),
                "structural_risk_score": round(float(row["structural_risk_score"]), 4),
                "final_anomaly_score": round(float(row["final_anomaly_score"]), 4),
                "organic_score": round(float(row["organic_score_pct"]) / 100, 4),
                "hashtag_count": int(row.get("hashtag_count", 0)),
                "link_count": int(row.get("link_count", 0)),
                "mention_count": int(row.get("mention_count", 0)),
                "word_count": int(row.get("word_count", 0)),
                "unique_word_ratio": round(float(row.get("unique_word_ratio", 0)), 4),
                "text_duplicate_count": int(row.get("text_duplicate_count", 1)),
                "author_post_frequency": int(row.get("author_post_frequency", 1)),
                "time_since_last_post_sec": round(float(row.get("time_since_last_post_sec", 0)), 2),
                "is_rapid_repeat_post": int(row.get("is_rapid_repeat_post", 0)),
                "author_rapid_post_ratio": round(float(row.get("author_rapid_post_ratio", 0)), 4),
            },
        }

    except Exception as e:
        return f"Inference hatası: {e}"


if __name__ == "__main__":
    examples = [
        {
            "original_text": "Son zamanlarda her şeyin ne kadar hızlı aktığını fark ettiniz mi? Bazen sadece durup bir nefes almak gerekiyor. İyi akşamlar herkese! ✨",
            "english_keywords": "",
            "sentiment": 0.5,
            "language": "tr",
            "url": "x.com",
            "main_emotion": "Neutral",
            "primary_theme": "Personal Life",
        },
        {
            "original_text": "Harika paylaşım dostum! 💸 Finansal özgürlüğümü @kripto_kralicesi_ayse sayesinde kazandım. Sadece 3 günde yatırımıma %500 kar sağladı. Sende kazanmak istersen profiline bak!",
            "english_keywords": "",
            "sentiment": 0.9,
            "language": "tr",
            "url": "x.com",
            "main_emotion": "Joy",
            "primary_theme": "Personal Life",
        },
        {
            "original_text": "BREAKING!!! Visit https://example.com now!!! #win #free #bonus #gift #cash",
            "english_keywords": "",
            "sentiment": 0.8,
            "language": "en",
            "url": "x.com",
            "main_emotion": "Joy",
            "primary_theme": "News",
        },
    ]

    for i, item in enumerate(examples, 1):
        print(f"\n--- Test {i} ---")
        print(evaluate_content(item))
