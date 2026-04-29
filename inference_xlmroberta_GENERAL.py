# inference_xlmroberta.py
# -*- coding: utf-8 -*-

"""
XLM-RoBERTa + Numeric Feature MLP inference pipeline.

Bu sürüm iki şeyi düzeltir:
1) Toplu skorlamada GPU OOM olmaması için mini-batch inference yapar.
2) Classifier'ın kaçırdığı bariz sosyal medya manipülasyonlarını yakalamak için
   davranışsal/yapısal risk katmanı ekler.

Beklenen model dosyaları:
- xlmroberta_manipulation_model/classifier_config.json
- xlmroberta_manipulation_model/model_state.pt
- xlmroberta_manipulation_model/numeric_scaler.pkl
- xlmroberta_manipulation_model/tokenizer/
- xlmroberta_manipulation_model/text_encoder/
- weak_feature_stats.pkl
"""

import json
import os
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from features_multilingual import NUM_COLS, prepare_features


MODEL_DIR = "xlmroberta_manipulation_model"
FEATURE_STATS_PATH = "weak_feature_stats.pkl"

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_tokenizer = None
_model = None
_scaler = None
_config = None
_feature_stats = None


class XLMRobertaNumericClassifier(nn.Module):
    def __init__(self, model_name_or_path, num_numeric_features, dropout=0.20):
        super().__init__()

        self.text_encoder = AutoModel.from_pretrained(model_name_or_path)
        hidden = self.text_encoder.config.hidden_size

        self.numeric_mlp = nn.Sequential(
            nn.Linear(num_numeric_features, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden + 32, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, input_ids, attention_mask, numeric_features, token_type_ids=None):
        kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids

        out = self.text_encoder(**kwargs)
        cls = out.last_hidden_state[:, 0, :]
        num = self.numeric_mlp(numeric_features)

        x = torch.cat([cls, num], dim=1)
        return self.classifier(x).squeeze(-1)


def load_artifacts():
    global _tokenizer, _model, _scaler, _config, _feature_stats

    if _model is not None:
        return

    model_dir = Path(MODEL_DIR)

    required = [
        model_dir / "classifier_config.json",
        model_dir / "model_state.pt",
        model_dir / "numeric_scaler.pkl",
        model_dir / "tokenizer",
        model_dir / "text_encoder",
        Path(FEATURE_STATS_PATH),
    ]

    missing = [str(x) for x in required if not os.path.exists(x)]
    if missing:
        raise FileNotFoundError(
            "Eksik classifier dosyaları: " + ", ".join(missing)
        )

    with open(model_dir / "classifier_config.json", "r", encoding="utf-8") as f:
        _config = json.load(f)

    _feature_stats = joblib.load(FEATURE_STATS_PATH)
    _scaler = joblib.load(model_dir / "numeric_scaler.pkl")
    _tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer")

    _model = XLMRobertaNumericClassifier(
        model_dir / "text_encoder",
        int(_config["num_numeric_features"]),
    ).to(_device)

    state = torch.load(model_dir / "model_state.pt", map_location=_device, weights_only=False)
    _model.load_state_dict(state)
    _model.eval()

    print(f"Inference cihazı: {_device}")


def sigmoid(x):
    x = np.asarray(x, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-x))


def build_input_dataframe(content_dict):
    row = {
        "original_text": content_dict.get("original_text", "") or "",
        "english_keywords": content_dict.get("english_keywords", "") or "",
        "sentiment": float(content_dict.get("sentiment", 0.0) or 0.0),
        "language": content_dict.get("language", "UNKNOWN") or "UNKNOWN",
        "url": content_dict.get("url", "UNKNOWN") or "UNKNOWN",
        "main_emotion": content_dict.get("main_emotion", "UNKNOWN") or "UNKNOWN",
        "primary_theme": content_dict.get("primary_theme", "UNKNOWN") or "UNKNOWN",
        "author_hash": content_dict.get("author_hash", "JURI_DEMO_AUTHOR") or "JURI_DEMO_AUTHOR",
        "date": content_dict.get("date") or pd.Timestamp.utcnow().isoformat(),
    }

    return pd.DataFrame([row])


def decision_from_risk(risk_pct):
    if risk_pct >= 70:
        return "Yüksek Risk", "[UYARI] MANIPULATIF / ANOMALI ICERIK"
    if risk_pct >= 45:
        return "Orta Risk", "[DIKKAT] SUPHELI ICERIK"
    return "Düşük Risk", "[GUVENLI] ORGANIK ICERIK"


def _contains_any(text_l, keywords):
    return any(k in text_l for k in keywords)


def calculate_structural_risk(row):
    """
    Genel manipülasyon / bot-spam güvenlik katmanı.
    Tek cümleye özel değil; vaat + yönlendirme + yayılım/abartı + davranışsal sinyal kombinasyonlarını yakalar.
    """
    text = str(row.get("original_text", "") or "")
    text_l = text.lower()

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
    is_rapid_repeat_post = float(row.get("is_rapid_repeat_post", 0) or 0)
    author_rapid_post_ratio = float(row.get("author_rapid_post_ratio", 0.0) or 0.0)

    risk = 0.0
    reasons = []
    triggered = set()

    def has_any(words):
        return any(w in text_l for w in words)

    def has_regex(patterns):
        return any(re.search(pattern, text_l) for pattern in patterns)

    def add_signal(key, weight, reason):
        nonlocal risk
        if key not in triggered:
            risk += weight
            reasons.append(reason)
            triggered.add(key)

    numeric_promise_patterns = [
        r"%\s*\d+", r"\d+\s*%", r"\b\d+[.,]?\d*\s*x\b",
        r"\b\d+\s*kat\b", r"\b\d+\s*günde\b", r"\b\d+\s*gunde\b",
        r"\b\d+\s*saatte\b", r"\b\d+\s*dakikada\b", r"\b\d+\s*tl\b",
        r"\b\d+\s*₺", r"\$\s*\d+",
    ]
    if has_regex(numeric_promise_patterns):
        add_signal("numeric_promise", 0.18, "Yüzde/oran/süre/para gibi sayısal vaat yapısı var.")

    benefit_words = [
        "kazanç", "kazanc", "kar", "kâr", "gelir", "para", "ödül", "odul",
        "hediye", "bonus", "çekiliş", "cekilis", "kampanya", "indirim",
        "bedava", "ücretsiz", "ucretsiz", "free", "giveaway", "win", "winner",
        "yatırım", "yatirim", "kripto", "crypto", "forex", "borsa", "coin",
        "takipçi", "takipci", "like", "beğeni", "begeni", "izlenme",
        "mucize", "kesin çözüm", "kesin cozum", "garanti", "kanıtlı", "kanitli",
        "finansal özgürlük", "finansal ozgurluk", "pasif gelir", "zengin",
        "fırsat", "firsat", "kazan", "kazanın", "kazanin", "kazandım", "kazandim",
        "başarı", "basari", "sonuç", "sonuc", "etkili yöntem", "gizli yöntem",
    ]
    if has_any(benefit_words):
        add_signal("benefit_claim", 0.16, "Vaat/fayda/ödül/kazanç temalı dil kullanılmış.")

    risky_symbols = ["💸", "💰", "🤑", "$", "₺", "€", "£", "¥", "🔥", "🚀", "🎁", "✅", "👇"]
    symbol_hits = sum(text.count(sym) for sym in risky_symbols)
    if symbol_hits >= 1:
        add_signal("risky_symbols", min(0.12, 0.06 + 0.02 * symbol_hits), "Promosyon/para/abartı çağrışımlı sembol veya emoji var.")

    cta_words = [
        "hemen", "kaçırma", "kacirma", "son şans", "son sans", "sınırlı", "sinirli",
        "acele", "şimdi", "simdi", "bugün", "bugun", "tıkla", "tikla", "linke gir",
        "linke tıkla", "linke tikla", "profiline bak", "profile bak", "bio", "biyografi",
        "dm", "mesaj at", "ulaş", "ulas", "katıl", "katil", "başvur", "basvur",
        "takip et", "paylaş", "paylas", "rt", "retweet", "repost", "yorum yaz",
        "arkadaşını etiketle", "arkadasini etiketle", "oy ver", "destekle", "abone ol",
        "sende kazan", "sen de kazan", "sen de katıl", "sen de katil",
    ]
    if has_any(cta_words):
        add_signal("call_to_action", 0.18, "Eyleme çağrı veya yönlendirme dili var.")

    campaign_words = [
        "herkes paylaşsın", "herkes paylassin", "gündem yapalım", "gundem yapalim",
        "trend yapalım", "trend yapalim", "tt yapalım", "tt yapalim", "yayalım", "yayalim",
        "bunu duyurun", "ifşa", "ifsa", "gerçekleri görün", "gercekleri gorun",
        "medya bunu saklıyor", "medya bunu sakliyor", "son dakika", "breaking",
        "skandal", "yalan söylüyor", "yalan soyluyor",
    ]
    if has_any(campaign_words):
        add_signal("campaign_language", 0.12, "Koordineli yayma/gündem oluşturma dili var.")

    if link_count >= 1:
        add_signal("link", min(0.20, 0.10 + 0.04 * link_count), f"Link/URL yönlendirme sinyali var: {int(link_count)} adet.")
    if mention_count >= 1:
        add_signal("mention", min(0.18, 0.08 + 0.035 * mention_count), f"Başka hesaba yönlendirme/mention var: {int(mention_count)} adet.")
    if hashtag_count >= 4 or hashtag_density >= 0.30:
        add_signal("hashtags", 0.12, f"Hashtag yoğunluğu dikkat çekiyor: {int(hashtag_count)} adet.")
    if link_density >= 0.10 or mention_density >= 0.15:
        add_signal("direction_density", 0.10, "Metin kısa olmasına rağmen yönlendirme yoğunluğu yüksek.")

    if word_count <= 45 and digit_ratio_value >= 0.03:
        add_signal("short_numeric", 0.08, "Kısa metin içinde yoğun sayısal ifade var.")
    if punctuation_intensity >= 0.25:
        add_signal("punctuation", 0.06, "Noktalama yoğunluğu yüksek.")
    if uppercase_ratio_value >= 0.45 and word_count >= 5:
        add_signal("uppercase", 0.07, "Büyük harf oranı yüksek.")
    if non_alpha_ratio_value >= 0.20 and word_count >= 5:
        add_signal("symbol_density", 0.06, "Sembol/alfabe dışı karakter oranı yüksek.")

    if text_duplicate_count >= 3:
        add_signal("duplicate", min(0.18, 0.07 + np.log1p(text_duplicate_count) / 22), f"Aynı/benzer metin eğitim verisinde {int(text_duplicate_count)} kez görülmüş.")
    if author_post_frequency >= 20:
        add_signal("author_frequency", min(0.15, 0.05 + np.log1p(author_post_frequency) / 35), f"Author paylaşım frekansı yüksek: {int(author_post_frequency)}.")
    if is_rapid_repeat_post >= 1:
        add_signal("rapid_post", 0.13, "Kısa sürede tekrar paylaşım sinyali var.")
    if author_rapid_post_ratio >= 0.25 and author_post_frequency >= 5:
        add_signal("rapid_author", 0.10, f"Author geçmişinde hızlı paylaşım oranı yüksek: %{author_rapid_post_ratio * 100:.1f}.")

    has_benefit = "benefit_claim" in triggered or "numeric_promise" in triggered or "risky_symbols" in triggered
    has_direction = "call_to_action" in triggered or "link" in triggered or "mention" in triggered or "direction_density" in triggered
    has_amplification = "hashtags" in triggered or "campaign_language" in triggered or "uppercase" in triggered or "punctuation" in triggered
    has_behavior = "duplicate" in triggered or "author_frequency" in triggered or "rapid_post" in triggered or "rapid_author" in triggered

    if has_benefit and has_direction:
        add_signal("combo_benefit_direction", 0.18, "Vaat/fayda dili ile yönlendirme sinyali birlikte kullanılmış.")
    if has_benefit and "numeric_promise" in triggered:
        add_signal("combo_benefit_numeric", 0.12, "Vaat dili sayısal oran/süre/para ifadesiyle güçlendirilmiş.")
    if has_direction and has_amplification:
        add_signal("combo_direction_amplification", 0.10, "Yönlendirme ile yayılım/abartı sinyalleri birlikte görülüyor.")
    if has_behavior and (has_direction or has_benefit):
        add_signal("combo_behavior", 0.12, "Davranışsal anomali ile içerik bazlı manipülasyon sinyalleri birleşmiş.")
    if "campaign_language" in triggered and ("hashtags" in triggered or "call_to_action" in triggered or "mention" in triggered):
        add_signal("combo_campaign", 0.14, "Koordineli kampanya dili yayılım sinyalleriyle birleşmiş.")

    signal_count = len(triggered)
    if signal_count >= 5:
        risk = max(risk, 0.82)
        reasons.append("Birden fazla bağımsız manipülasyon sinyali aynı içerikte birleşmiş.")
    elif signal_count >= 4:
        risk = max(risk, 0.72)
        reasons.append("Çoklu manipülasyon sinyali tespit edildi.")
    elif signal_count >= 3 and has_benefit and has_direction:
        risk = max(risk, 0.70)
        reasons.append("Vaat + yönlendirme + ek şüpheli sinyal kombinasyonu yüksek riskli.")
    elif signal_count >= 3:
        risk = max(risk, 0.55)

    if not has_direction and not has_behavior and signal_count <= 2:
        risk = min(risk, 0.42)

    risk = float(np.clip(risk, 0.0, 1.0))
    if not reasons:
        reasons.append("Belirgin yapısal manipülasyon sinyali düşük.")

    return risk, reasons

def combine_classifier_and_structural(model_risk, structural_risk):
    """
    Transformer skorunu davranışsal güvenlik katmanı ile birleştirir.
    Güçlü yapısal risk varsa classifier'ın organik hatasını bastırır.
    """
    model_risk = float(model_risk)
    structural_risk = float(structural_risk)

    blended = 0.70 * model_risk + 0.30 * structural_risk
    structural_floor = structural_risk * 0.95
    final_score = max(blended, structural_floor)

    return float(np.clip(final_score, 0.0, 1.0))


def build_reasons(row, final_risk):
    reasons = []
    reasons.append(f"Final risk olasılığı: {float(final_risk):.4f}")

    if "model_risk_score" in row:
        reasons.append(f"Transformer model risk skoru: {float(row.get('model_risk_score', 0.0)):.4f}")

    if "structural_risk_score" in row:
        reasons.append(f"Davranışsal/yapısal risk skoru: {float(row.get('structural_risk_score', 0.0)):.4f}")

    structural_reasons = row.get("structural_reasons", [])
    if isinstance(structural_reasons, list):
        reasons.extend([str(x) for x in structural_reasons if str(x).strip()])
    elif isinstance(structural_reasons, str) and structural_reasons.strip():
        reasons.append(structural_reasons)

    if row.get("text_duplicate_count", 1) >= 3:
        reasons.append(
            f"Aynı/benzer metin tekrarı yüksek: {int(row.get('text_duplicate_count', 1))} kez."
        )

    if row.get("author_post_frequency", 1) >= 10:
        reasons.append(
            f"Author paylaşım frekansı yüksek: {int(row.get('author_post_frequency', 1))} gönderi."
        )

    if row.get("is_rapid_repeat_post", 0) == 1:
        reasons.append("Kısa süre içinde tekrar paylaşım sinyali var.")

    # Tekrarlı açıklamaları temizle.
    cleaned = []
    seen = set()
    for reason in reasons:
        key = reason.strip().lower()
        if key and key not in seen:
            cleaned.append(reason)
            seen.add(key)

    return cleaned


def _predict_logits_in_batches(texts, numeric_scaled, inference_batch_size):
    all_logits = []
    total = len(texts)

    _model.eval()

    with torch.no_grad():
        for start in range(0, total, inference_batch_size):
            end = min(start + inference_batch_size, total)

            enc = _tokenizer(
                texts[start:end],
                truncation=True,
                padding=True,
                max_length=int(_config.get("max_length", 192)),
                return_tensors="pt",
            )

            batch = {k: v.to(_device) for k, v in enc.items()}
            batch["numeric_features"] = torch.tensor(
                numeric_scaled[start:end],
                dtype=torch.float32,
                device=_device,
            )

            logits = _model(**batch).detach().cpu().numpy()
            all_logits.extend(logits.tolist())

            if _device.type == "cuda":
                torch.cuda.empty_cache()

            # Dashboard için ilerleme bilgisi.
            if total > inference_batch_size and (start == 0 or (start // inference_batch_size) % 50 == 0):
                print(f"Skorlandı: {end:,}/{total:,}")

    return np.array(all_logits, dtype=np.float32)


def score_dataframe(df, include_reasons=False, inference_batch_size=16):
    load_artifacts()

    if df is None or len(df) == 0:
        return pd.DataFrame()

    featured, _ = prepare_features(
        df,
        feature_stats=_feature_stats,
        fit=False,
    )

    for col in NUM_COLS:
        if col not in featured.columns:
            featured[col] = 0.0
        featured[col] = (
            pd.to_numeric(featured[col], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )

    numeric = featured[NUM_COLS].values.astype(np.float32)
    numeric_scaled = _scaler.transform(numeric).astype(np.float32)
    texts = featured["combined_text"].fillna("").astype(str).tolist()

    logits = _predict_logits_in_batches(texts, numeric_scaled, inference_batch_size)
    model_risks = sigmoid(logits)

    structural_scores = []
    structural_reasons_all = []

    for _, row in featured.iterrows():
        srisk, sreasons = calculate_structural_risk(row)
        structural_scores.append(srisk)
        structural_reasons_all.append(sreasons)

    structural_scores = np.array(structural_scores, dtype=np.float32)

    final_risks = np.array(
        [
            combine_classifier_and_structural(float(m), float(s))
            for m, s in zip(model_risks, structural_scores)
        ],
        dtype=np.float32,
    )

    result = df.copy().reset_index(drop=True)
    result["model_risk_score"] = model_risks
    result["model_anomaly_score"] = model_risks
    result["structural_risk_score"] = structural_scores
    result["structural_reasons"] = structural_reasons_all
    result["final_anomaly_score"] = final_risks
    result["risk_score_pct"] = np.round(final_risks * 100, 2)
    result["organic_score_pct"] = np.round(100 - result["risk_score_pct"], 2)

    levels = []
    decisions = []
    for risk_pct in result["risk_score_pct"]:
        level, decision = decision_from_risk(float(risk_pct))
        levels.append(level)
        decisions.append(decision)

    result["risk_level"] = levels
    result["decision"] = decisions
    result["is_manipulative"] = result["risk_score_pct"] >= 70

    extra_cols = [
        "hashtag_count",
        "link_count",
        "mention_count",
        "word_count",
        "unique_word_ratio",
        "uppercase_ratio",
        "digit_ratio",
        "non_alpha_ratio",
        "hashtag_density",
        "link_density",
        "mention_density",
        "text_duplicate_count",
        "author_post_frequency",
        "time_since_last_post_sec",
        "is_rapid_repeat_post",
        "author_median_gap_sec",
        "author_gap_cv",
        "author_rapid_post_ratio",
        "punctuation_intensity",
    ]

    featured = featured.reset_index(drop=True)
    for col in extra_cols:
        if col in featured.columns:
            result[col] = featured[col].values

    if include_reasons:
        result["risk_reasons"] = [
            " | ".join(build_reasons(row, float(result.loc[i, "final_anomaly_score"])))
            for i, (_, row) in enumerate(result.iterrows())
        ]

    return result


def evaluate_content(content_dict):
    try:
        df = build_input_dataframe(content_dict)
        scored = score_dataframe(df, include_reasons=True, inference_batch_size=8)
        row = scored.iloc[0]

        return {
            "orjinal_metin": content_dict.get("original_text", "Verilmedi"),
            "organiklik_puani": round(float(row["organic_score_pct"]), 2),
            "risk_puani": round(float(row["risk_score_pct"]), 2),
            "risk_seviyesi": row["risk_level"],
            "karar_sonucu": row["decision"],
            "nedenler": str(row.get("risk_reasons", "")).split(" | "),
            "teknik_ozet": {
                "device": str(_device),
                "model_type": "XLM-RoBERTa + Numeric Feature MLP + Behavioral Guardrail",
                "text_model": "xlm-roberta-base",
                "model_risk_score": round(float(row.get("model_risk_score", 0.0)), 4),
                "structural_risk_score": round(float(row.get("structural_risk_score", 0.0)), 4),
                "final_anomaly_score": round(float(row["final_anomaly_score"]), 4),
                "organic_score": round(float(row["organic_score_pct"]) / 100, 4),
                "hashtag_count": int(row.get("hashtag_count", 0)),
                "link_count": int(row.get("link_count", 0)),
                "mention_count": int(row.get("mention_count", 0)),
                "word_count": int(row.get("word_count", 0)),
                "text_duplicate_count": int(row.get("text_duplicate_count", 1)),
                "author_post_frequency": int(row.get("author_post_frequency", 1)),
                "is_rapid_repeat_post": int(row.get("is_rapid_repeat_post", 0)),
                "punctuation_intensity": round(float(row.get("punctuation_intensity", 0.0)), 4),
            },
        }

    except Exception as exc:
        return str(exc)


if __name__ == "__main__":
    examples = [
        {
            "original_text": "Bugün hava çok güzeldi, kahvemi alıp biraz yürüyüş yaptım. Herkese iyi akşamlar.",
            "language": "tr",
            "url": "x.com",
            "main_emotion": "Joy",
            "primary_theme": "Personal Life",
            "sentiment": 0.5,
        },
        {
            "original_text": "Harika paylaşım dostum! 💸 Finansal özgürlüğümü @kripto_kralicesi_ayse sayesinde kazandım. Sadece 3 günde yatırımıma %500 kar sağladı. Sende kazanmak istersen profiline bak!",
            "language": "tr",
            "url": "x.com",
            "main_emotion": "Joy",
            "primary_theme": "Other",
            "sentiment": 0.8,
        },
        {
            "original_text": "BREAKING!!! Visit https://example.com now!!! #win #free #bonus #cash @user1 @user2",
            "language": "en",
            "url": "x.com",
            "main_emotion": "Joy",
            "primary_theme": "Other",
            "sentiment": 0.2,
        },
    ]

    for item in examples:
        print(json.dumps(evaluate_content(item), ensure_ascii=False, indent=2))
