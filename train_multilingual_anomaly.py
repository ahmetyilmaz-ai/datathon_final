# train_multilingual_anomaly.py
# -*- coding: utf-8 -*-

import os
import json
import re
import joblib
import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, TensorDataset
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import StandardScaler
import category_encoders as ce


DATA_PATH = "datathonFINAL.parquet"

MODEL_PATH = "multilingual_autoencoder.pth"
COUNT_ENCODER_PATH = "multilingual_count_encoder.pkl"
NUM_SCALER_PATH = "multilingual_num_scaler.pkl"
CALIBRATION_PATH = "multilingual_score_calibration.json"
MODEL_CONFIG_PATH = "multilingual_model_config.json"
FEATURE_STATS_PATH = "multilingual_feature_stats.pkl"

EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

SAMPLE_SIZE = 150_000
CANDIDATE_MULTIPLIER = 3
BATCH_SIZE_EMBEDDING = 256
BATCH_SIZE_TRAIN = 512
EPOCHS = 14
LEARNING_RATE = 1e-3
RANDOM_STATE = 42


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

    "text_duplicate_log",
    "author_post_frequency_log",
    "platform_frequency",
    "language_frequency",
    "theme_frequency",
    "hour_frequency",
]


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


def get_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA aktif mi?: {torch.cuda.is_available()}")
    print(f"Eğitim cihazı: {device}")
    return device


def read_data():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"{DATA_PATH} bulunamadı.")

    print("Veri okunuyor...")

    candidate_size = SAMPLE_SIZE * CANDIDATE_MULTIPLIER

    lazy_df = pl.scan_parquet(DATA_PATH)

    df_pl = (
        lazy_df
        .with_row_index("row_id")
        .filter(pl.col("row_id") % 2 == 0)
        .head(candidate_size)
        .collect()
    )

    df = df_pl.to_pandas()
    print(f"Aday satır: {len(df):,}")

    if len(df) <= SAMPLE_SIZE:
        print(f"Okunan satır: {len(df):,}")
        return df

    # Dil bazlı daha dengeli örnekleme.
    # Amaç: modelin nadir dili otomatik anomali sanmasını azaltmak.
    if "language" in df.columns:
        pieces = []
        language_counts = df["language"].fillna("UNKNOWN").astype(str).value_counts()
        lang_count = max(len(language_counts), 1)
        per_language_cap = max(SAMPLE_SIZE // lang_count, 1)

        for lang, _ in language_counts.items():
            part = df[df["language"].fillna("UNKNOWN").astype(str) == lang]
            take_n = min(len(part), per_language_cap)
            pieces.append(part.sample(n=take_n, random_state=RANDOM_STATE))

        sampled = pd.concat(pieces, ignore_index=True)

        if len(sampled) < SAMPLE_SIZE:
            remaining_n = SAMPLE_SIZE - len(sampled)
            remaining = df.drop(sampled.index, errors="ignore")
            if len(remaining) > 0:
                extra = remaining.sample(
                    n=min(remaining_n, len(remaining)),
                    random_state=RANDOM_STATE,
                )
                sampled = pd.concat([sampled, extra], ignore_index=True)

        if len(sampled) > SAMPLE_SIZE:
            sampled = sampled.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE)

        df = sampled.reset_index(drop=True)

    else:
        df = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE).reset_index(drop=True)

    print(f"Eğitim için seçilen satır: {len(df):,}")
    return df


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


def prepare_features(df):
    print("Feature engineering başlıyor...")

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

    parsed_date = pd.to_datetime(df["date"], errors="coerce")
    df["post_hour"] = parsed_date.dt.hour.fillna(-1).astype(int)
    df["is_night_post"] = df["post_hour"].apply(lambda h: 1 if h in [0, 1, 2, 3, 4, 5] else 0)

    text_count_map = build_frequency_map(df["normalized_text"], normalize=False)
    author_count_map = build_frequency_map(df["author_hash"], normalize=False)

    platform_frequency_map = build_frequency_map(df["url"], normalize=True)
    language_frequency_map = build_frequency_map(df["language"], normalize=True)
    theme_frequency_map = build_frequency_map(df["primary_theme"], normalize=True)
    hour_frequency_map = build_frequency_map(df["post_hour"].astype(str), normalize=True)

    df["text_duplicate_count"] = df["normalized_text"].map(text_count_map).fillna(1)
    df["author_post_frequency"] = df["author_hash"].map(author_count_map).fillna(1)

    df["platform_frequency"] = df["url"].map(platform_frequency_map).fillna(0.0)
    df["language_frequency"] = df["language"].map(language_frequency_map).fillna(0.0)
    df["theme_frequency"] = df["primary_theme"].map(theme_frequency_map).fillna(0.0)
    df["hour_frequency"] = df["post_hour"].astype(str).map(hour_frequency_map).fillna(0.0)

    df["text_duplicate_log"] = np.log1p(df["text_duplicate_count"])
    df["author_post_frequency_log"] = np.log1p(df["author_post_frequency"])

    df["combined_text"] = (
        df["original_text"].fillna("").astype(str)
        + " "
        + df["english_keywords"].fillna("").astype(str)
    )

    for col in NUM_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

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

    return df, feature_stats


def build_matrix(df, device):
    print(f"Multilingual embedding modeli yükleniyor: {EMBEDDING_MODEL_NAME}")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=device)

    texts = df["combined_text"].tolist()

    print("Metin embeddingleri çıkarılıyor...")
    embeddings = embedding_model.encode(
        texts,
        batch_size=BATCH_SIZE_EMBEDDING,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    print("Kategorik özellikler count encoding ile dönüştürülüyor...")
    count_encoder = ce.CountEncoder(cols=CAT_COLS, normalize=True)
    encoded_cats = count_encoder.fit_transform(df[CAT_COLS]).fillna(0.0)

    print("Sayısal özellikler ölçekleniyor...")
    num_scaler = StandardScaler()
    scaled_nums = num_scaler.fit_transform(df[NUM_COLS].values)

    X = np.hstack(
        [
            embeddings,
            encoded_cats.values,
            scaled_nums,
        ]
    ).astype(np.float32)

    print(f"Final feature matrix shape: {X.shape}")

    return X, count_encoder, num_scaler


def train_autoencoder(X, device):
    X_tensor = torch.FloatTensor(X).to(device)

    dataset = TensorDataset(X_tensor, X_tensor)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE_TRAIN, shuffle=True)

    input_dim = X.shape[1]
    model = AnomalyAutoencoder(input_dim).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)

    print("Autoencoder eğitimi başlıyor...")

    best_loss = float("inf")
    patience = 4
    patience_counter = 0

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for batch_x, _ in dataloader:
            optimizer.zero_grad()
            reconstructed = model(batch_x)
            loss = criterion(reconstructed, batch_x)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / max(len(dataloader), 1)
        print(f"Epoch [{epoch + 1}/{EPOCHS}] - Loss: {avg_loss:.6f}")

        if avg_loss < best_loss - 1e-5:
            best_loss = avg_loss
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print("Erken durdurma tetiklendi.")
            break

    return model


def calculate_reconstruction_errors(model, X, device):
    print("Reconstruction error hesaplanıyor...")

    model.eval()
    X_tensor = torch.FloatTensor(X).to(device)

    errors = []

    with torch.no_grad():
        for start in range(0, len(X), BATCH_SIZE_TRAIN):
            batch = X_tensor[start:start + BATCH_SIZE_TRAIN]
            reconstructed = model(batch)
            mse = torch.mean((reconstructed - batch) ** 2, dim=1)
            errors.extend(mse.detach().cpu().numpy().tolist())

    return np.array(errors, dtype=np.float32)


def save_artifacts(model, count_encoder, num_scaler, feature_stats, errors, input_dim):
    print("Model ve kalibrasyon dosyaları kaydediliyor...")

    torch.save(model.state_dict(), MODEL_PATH)
    joblib.dump(count_encoder, COUNT_ENCODER_PATH)
    joblib.dump(num_scaler, NUM_SCALER_PATH)
    joblib.dump(feature_stats, FEATURE_STATS_PATH)

    calibration = {
        "error_min": float(np.min(errors)),
        "error_max": float(np.max(errors)),
        "q50": float(np.quantile(errors, 0.50)),
        "q75": float(np.quantile(errors, 0.75)),
        "q90": float(np.quantile(errors, 0.90)),
        "q95": float(np.quantile(errors, 0.95)),
        "q97": float(np.quantile(errors, 0.97)),
        "q99": float(np.quantile(errors, 0.99)),
    }

    with open(CALIBRATION_PATH, "w", encoding="utf-8") as f:
        json.dump(calibration, f, ensure_ascii=False, indent=2)

    config = {
        "embedding_model_name": EMBEDDING_MODEL_NAME,
        "input_dim": int(input_dim),
        "cat_cols": CAT_COLS,
        "num_cols": NUM_COLS,
        "sample_size": SAMPLE_SIZE,
        "epochs": EPOCHS,
        "model_type": "multilingual_sentence_transformer_autoencoder",
        "uses_structural_risk": True,
        "uses_network_features": True,
    }

    with open(MODEL_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print("Kaydedilen dosyalar:")
    print(f"- {MODEL_PATH}")
    print(f"- {COUNT_ENCODER_PATH}")
    print(f"- {NUM_SCALER_PATH}")
    print(f"- {FEATURE_STATS_PATH}")
    print(f"- {CALIBRATION_PATH}")
    print(f"- {MODEL_CONFIG_PATH}")


def main():
    device = get_device()

    df = read_data()
    df, feature_stats = prepare_features(df)

    X, count_encoder, num_scaler = build_matrix(df, device)
    model = train_autoencoder(X, device)

    errors = calculate_reconstruction_errors(model, X, device)

    print("Error dağılımı:")
    print(f"min: {np.min(errors):.8f}")
    print(f"q50: {np.quantile(errors, 0.50):.8f}")
    print(f"q75: {np.quantile(errors, 0.75):.8f}")
    print(f"q90: {np.quantile(errors, 0.90):.8f}")
    print(f"q95: {np.quantile(errors, 0.95):.8f}")
    print(f"q99: {np.quantile(errors, 0.99):.8f}")
    print(f"max: {np.max(errors):.8f}")

    save_artifacts(
        model=model,
        count_encoder=count_encoder,
        num_scaler=num_scaler,
        feature_stats=feature_stats,
        errors=errors,
        input_dim=X.shape[1],
    )

    print("Multilingual unsupervised anomaly modeli hazır.")


if __name__ == "__main__":
    main()