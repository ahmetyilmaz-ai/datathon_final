# create_pseudo_train_v2.py
# -*- coding: utf-8 -*-
"""
Pseudo-label v2 üretici.

Amaç:
- Mevcut pseudo_train.parquet dosyasını kullanır.
- Üstüne genel manipülasyon ailelerinden hard-positive örnekler ekler.
- Üstüne günlük/normal/hard-negative örnekler ekler.
- features_multilingual.prepare_features ile aynı numeric kolonları üretir.
- train_xlmroberta_classifier.py ile doğrudan eğitilebilir pseudo_train_v2.parquet yazar.

Kullanım:
    python create_pseudo_train_v2.py

Opsiyonel:
    python create_pseudo_train_v2.py --base_per_class 40000 --synth_per_class 25000
"""

import argparse
import os
import random
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd

from features_multilingual import NUM_COLS, prepare_features


RANDOM_STATE = 42


POSITIVE_TEMPLATES_TR = [
    "Sadece {days} günde %{pct} kazanç mümkün. Detay için {cta}.",
    "{money_word} isteyenler için özel fırsat başladı. {cta}, kontenjan sınırlı!",
    "Bu yöntemle herkes ek gelir kazanıyor. {cta} ve sen de başla.",
    "Garanti kazanç sistemi açıldı. {cta}, geç kalma.",
    "Finansal özgürlük isteyenler için gizli fırsat. {cta}.",
    "Yatırımını kısa sürede büyütmek isteyenler {cta}.",
    "Pasif gelir kazanmak artık çok kolay. {cta} ve fırsatı kaçırma.",
    "Bedava {gift} çekilişi başladı. Katılmak için {cta}.",
    "Son şans! {gift} kazanmak için {cta}.",
    "Hediye kampanyası bugün bitiyor. {cta}, kazanan sen ol.",
    "Ücretsiz ödül dağıtıyoruz. {cta}, hemen katıl.",
    "Arkadaşını etiketle, takip et, {gift} kazanma şansı yakala.",
    "Detaylar profilde. {cta}, fırsatı kaçırma.",
    "DM atanlara özel bilgi verilecek. {cta}.",
    "Hemen katıl, geç kalmadan yerini al. {cta}.",
    "Bu fırsat herkese açık değil. {cta}.",
    "Linke tıkla ve başvurunu tamamla. {cta}.",
    "Herkes bunu paylaşsın, sessiz kalmayın. {cta}.",
    "Bu gerçeği herkes görmeli. Yayın ve gündem yapalım.",
    "Saat {hour}:00'de aynı etiketi paylaşarak trend yapıyoruz.",
    "Bu mesajı gruplara gönder, herkes gerçekleri öğrensin.",
    "Gündemi değiştirmek için herkes aynı anda paylaşsın.",
    "Bu olay gizleniyor. Herkese gönderin, yayılmasını sağlayın.",
    "Ana akım medya bunu saklıyor. Paylaş ve gerçekleri duyur.",
    "Acil uyarı! Bu bilgi silinmeden önce herkes görsün.",
    "Son dakika! Bunu okumadan karar vermeyin, hemen paylaşın.",
    "Bugün son gün. {cta}, yoksa fırsat kaçacak.",
    "Sınırlı süre kaldı. Hemen harekete geç.",
    "{days} günde kesin sonuç veren yöntem açıklandı. {cta}.",
    "Doktorların söylemediği doğal çözüm bulundu. Detay için {cta}.",
    "Mucize yöntemle hızlı sonuç almak isteyenler {cta}.",
    "Kesin çözüm arayanlar için gizli formül. {cta}.",
    "Bu gönderiye yorum yaz, arkadaşını etiketle, sonucu gör.",
    "Beğen, paylaş, takip et; kazananlar açıklanacak.",
    "Yorumlara 'EVET' yazanlara özel bağlantı gönderilecek.",
    "İlk {n} kişiye özel fırsat. {cta}.",
    "Uzmanların gizlediği gerçek ortaya çıktı. Herkes paylaşsın.",
    "Resmi kaynaklar açıklamıyor ama gerçek bu. Yayın.",
    "Bu belge silinmeden önce kaydedin ve herkese gönderin.",
]


POSITIVE_TEMPLATES_EN = [
    "Limited offer! Get {gift} now, click the profile link before it ends.",
    "Earn {pct}% in {days} days. DM now for details.",
    "Everyone is making passive income with this method. Join now.",
    "Breaking! Share this before it gets deleted.",
    "Tag your friends, follow the page, and win {gift}.",
    "The media is hiding this. Share it everywhere.",
    "Only the first {n} people will get access. Act now.",
    "Doctors do not want you to know this simple trick. DM for details.",
    "Make this trend tonight at {hour}:00. Everyone post the same tag.",
    "Guaranteed results in {days} days. Click now.",
]


NEGATIVE_TEMPLATES_TR = [
    "Bugün kahvemi alıp biraz yürüyüş yaptım, hava çok güzeldi.",
    "Yeni çıkan kitabı okumaya başladım, dili oldukça akıcı.",
    "Takım bugün iyi mücadele etti ama son dakikada gol yedi.",
    "Ders notlarını toparladım, yarın sınava çalışmaya devam edeceğim.",
    "Bu hafta sonu ailemle vakit geçirmek istiyorum.",
    "Film beklediğimden daha sakin ama oyunculuklar iyiydi.",
    "Bitcoin fiyatındaki düşüş piyasa yorumlarında tartışılıyor.",
    "Ekonomi haberlerinde faiz kararı ve enflasyon verileri konuşuldu.",
    "Üniversitedeki seminerde yapay zeka etiği üzerine güzel örnekler verildi.",
    "Bugün iş yerinde yoğun bir toplantı trafiği vardı.",
    "Yeni kampanya duyurulmuş ama detayları henüz okumadım.",
    "Arkadaşımın doğum günü için küçük bir hediye aldım.",
    "Sağlıklı beslenmek için bu hafta daha düzenli yemek yapacağım.",
    "Sabah koşusu iyi geldi, gün daha enerjik başladı.",
    "Bu konuda farklı fikirler olabilir, tartışmayı sakin sürdürmek lazım.",
    "Haberi okudum, kaynakları karşılaştırınca daha net anlaşılıyor.",
    "Bugünkü maçın özeti gerçekten keyifliydi.",
    "Kütüphanede birkaç saat çalışıp eve döndüm.",
    "Yeni uygulamanın arayüzü sade ve kullanışlı olmuş.",
    "Yağmur yüzünden planları biraz erteledik.",
    "Kripto piyasası bu hafta dalgalı ilerliyor, riskleri iyi değerlendirmek lazım.",
    "Doktor kontrolünden sonra düzenli uykuya dikkat etmem söylendi.",
    "Bir kampanyaya katılmadan önce şartları okumak gerekiyor.",
    "Herkese iyi akşamlar, umarım gününüz güzel geçmiştir.",
]


NEGATIVE_TEMPLATES_EN = [
    "I had coffee and went for a walk today, the weather was nice.",
    "The new book I started is calm but very readable.",
    "The team played well but conceded late in the match.",
    "I reviewed my notes and will keep studying tomorrow.",
    "The economy report discussed inflation and interest rates.",
    "Bitcoin moved down this week, investors are watching the market carefully.",
    "The seminar on AI ethics had useful examples.",
    "I read the news and compared multiple sources before forming an opinion.",
    "A normal campaign announcement should be checked before joining.",
    "Good evening everyone, hope your day went well.",
]


PLATFORMS = ["x.com", "reddit.com", "threads.net", "bsky.app", "instagram.com", "facebook.com"]
EMOTIONS_POS = ["Joy", "Fear", "Anger", "Neutral"]
THEMES_POS = ["Finance", "News", "Politics", "Health", "Entertainment", "Other"]
EMOTIONS_NEG = ["Joy", "Neutral", "Sadness"]
THEMES_NEG = ["Personal Life", "News", "Sports", "Education", "Other"]
CTA_TR = [
    "profilime bak",
    "DM at",
    "linke tıkla",
    "hemen katıl",
    "takip et",
    "yorum yaz",
    "arkadaşını etiketle",
    "başvuru yap",
    "detayları incele",
]
CTA_EN = ["click the link", "DM me", "check the profile", "join now", "follow and comment", "tag a friend"]
GIFTS = ["iPhone", "hediye kartı", "bonus", "ödül", "kupon", "telefon", "çekiliş hakkı"]
MONEY_WORDS = ["ek gelir", "pasif gelir", "yatırım fırsatı", "kazanç", "kâr", "finansal özgürlük"]


def add_noise(text, rng, positive):
    if positive:
        prefixes = ["", "SON ŞANS! ", "ACİL! ", "DUYURU! ", "🔥 ", "🚨 "]
        suffixes = ["", " 🔥", " 💸", " !!!", " #fırsat #kampanya", " #sondakika #gündem", " @destek", " 👉"]
    else:
        prefixes = ["", "", "", "Bugün ", "Bence "]
        suffixes = ["", "", ".", " 🙂", ""]

    text = rng.choice(prefixes) + text + rng.choice(suffixes)

    if positive and rng.random() < 0.35:
        text += " " + rng.choice(["#win", "#bonus", "#trend", "#kampanya", "#giveaway", "#fırsat"])
    if positive and rng.random() < 0.25:
        text += " " + rng.choice(["@haber", "@destek", "@kampanya", "@kripto", "@firsat"])
    if positive and rng.random() < 0.15:
        text = text.upper()

    return text.strip()


def render_template(template, rng, lang):
    cta = rng.choice(CTA_TR if lang == "tr" else CTA_EN)
    return template.format(
        days=rng.choice([1, 2, 3, 5, 7, 10]),
        pct=rng.choice([50, 100, 200, 300, 500, 1000]),
        gift=rng.choice(GIFTS),
        cta=cta,
        hour=rng.choice([18, 19, 20, 21, 22]),
        n=rng.choice([10, 20, 50, 100, 500]),
        money_word=rng.choice(MONEY_WORDS),
    )


def make_synthetic_rows(n_per_class, seed):
    rng = random.Random(seed)
    rows = []
    start_date = datetime(2026, 1, 1, tzinfo=timezone.utc)

    for label in [1, 0]:
        for _ in range(n_per_class):
            if label == 1:
                lang = rng.choices(["tr", "en"], weights=[0.75, 0.25], k=1)[0]
                pool = POSITIVE_TEMPLATES_TR if lang == "tr" else POSITIVE_TEMPLATES_EN
                text = render_template(rng.choice(pool), rng, lang)
                text = add_noise(text, rng, positive=True)
                theme = rng.choice(THEMES_POS)
                emotion = rng.choice(EMOTIONS_POS)
                sentiment = rng.choice([-0.8, -0.5, 0.2, 0.6, 0.9])
                reason = "synthetic_hard_positive_general_manipulation"
                weak_risk = rng.uniform(0.75, 0.98)
            else:
                lang = rng.choices(["tr", "en"], weights=[0.75, 0.25], k=1)[0]
                pool = NEGATIVE_TEMPLATES_TR if lang == "tr" else NEGATIVE_TEMPLATES_EN
                text = add_noise(rng.choice(pool), rng, positive=False)
                theme = rng.choice(THEMES_NEG)
                emotion = rng.choice(EMOTIONS_NEG)
                sentiment = rng.choice([-0.3, 0.0, 0.2, 0.5, 0.8])
                reason = "synthetic_hard_negative_organic"
                weak_risk = rng.uniform(0.01, 0.15)

            dt = start_date + timedelta(days=rng.randint(0, 90), hours=rng.randint(0, 23), minutes=rng.randint(0, 59))
            rows.append(
                {
                    "original_text": text,
                    "english_keywords": text,
                    "sentiment": sentiment,
                    "language": lang,
                    "url": rng.choice(PLATFORMS),
                    "main_emotion": emotion,
                    "primary_theme": theme,
                    "author_hash": f"SYNTH_{label}_{rng.randint(1, 3000):04d}",
                    "date": dt.isoformat(),
                    "weak_label": label,
                    "weak_risk_score": weak_risk,
                    "weak_label_reasons": reason,
                }
            )

    return pd.DataFrame(rows)


def balanced_sample_base(df, per_class, seed):
    parts = []
    for label in [0, 1]:
        part = df[df["weak_label"] == label].copy()
        if len(part) == 0:
            continue
        take = min(len(part), per_class)
        parts.append(part.sample(n=take, random_state=seed))

    if not parts:
        raise ValueError("Base pseudo_train içinde weak_label 0/1 bulunamadı.")

    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def ensure_training_columns(df):
    for col in NUM_COLS:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)

    required = [
        "original_text", "english_keywords", "combined_text", "language", "url", "main_emotion", "primary_theme",
        "author_hash", "date", "weak_label", "weak_risk_score", "weak_label_reasons",
    ] + NUM_COLS

    for col in required:
        if col not in df.columns:
            if col == "combined_text":
                df[col] = df["original_text"].fillna("").astype(str) + " " + df["english_keywords"].fillna("").astype(str)
            elif col == "weak_risk_score":
                df[col] = 0.0
            elif col == "weak_label_reasons":
                df[col] = ""
            else:
                df[col] = ""

    return df[required].copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="pseudo_train.parquet")
    parser.add_argument("--feature_stats", default="weak_feature_stats.pkl")
    parser.add_argument("--output", default="pseudo_train_v2.parquet")
    parser.add_argument("--base_per_class", type=int, default=40000)
    parser.add_argument("--synth_per_class", type=int, default=25000)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    if not os.path.exists(args.base):
        raise FileNotFoundError(f"{args.base} bulunamadı. Önce create_pseudo_labels.py çalıştırılmış olmalı.")
    if not os.path.exists(args.feature_stats):
        raise FileNotFoundError(f"{args.feature_stats} bulunamadı.")

    print(f"Base okunuyor: {args.base}")
    base = pd.read_parquet(args.base)
    base = base[base["weak_label"].isin([0, 1])].copy()
    print("Base label dağılımı:")
    print(base["weak_label"].value_counts())

    print(f"Base balanced sample alınıyor: sınıf başı en fazla {args.base_per_class:,}")
    base_small = balanced_sample_base(base, args.base_per_class, args.seed)

    print(f"Synthetic hard examples üretiliyor: sınıf başı {args.synth_per_class:,}")
    synth_raw = make_synthetic_rows(args.synth_per_class, args.seed)

    print("Synthetic feature engineering...")
    feature_stats = joblib.load(args.feature_stats)
    prepared = prepare_features(synth_raw, feature_stats=feature_stats, fit=False)
    synth_featured = prepared[0] if isinstance(prepared, tuple) else prepared

    synth_featured["weak_label"] = synth_raw["weak_label"].values
    synth_featured["weak_risk_score"] = synth_raw["weak_risk_score"].values
    synth_featured["weak_label_reasons"] = synth_raw["weak_label_reasons"].values

    print("Kolonlar hizalanıyor...")
    base_final = ensure_training_columns(base_small)
    synth_final = ensure_training_columns(synth_featured)

    final = pd.concat([base_final, synth_final], ignore_index=True).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    print("Final label dağılımı:")
    print(final["weak_label"].value_counts())

    print(f"Yazılıyor: {args.output}")
    final.to_parquet(args.output, index=False)

    report = {
        "base_input": args.base,
        "output": args.output,
        "base_rows_used": int(len(base_final)),
        "synthetic_rows_used": int(len(synth_final)),
        "total_rows": int(len(final)),
        "label_counts": {str(k): int(v) for k, v in final["weak_label"].value_counts().items()},
        "note": "v2 contains generalized hard positives and hard negatives for manipulation-risk fine-tuning.",
    }

    import json
    with open("pseudo_train_v2_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("Tamamlandı.")
    print("Rapor: pseudo_train_v2_report.json")
    print("Sonraki komut:")
    print("python train_xlmroberta_classifier.py --train_path pseudo_train_v2.parquet --batch_size 8 --epochs 1 --freeze_first_epoch")


if __name__ == "__main__":
    main()
