# dashboard_generator.py
# -*- coding: utf-8 -*-

"""
Dashboard üretici.

Bu sürüm XLM-RoBERTa inference pipeline'ını kullanır ve eski autoencoder
kolonlarına zorunlu bağımlı değildir. Grafikler + CSV + opsiyonel rapor üretir.
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq
import seaborn as sns

from inference_xlmroberta import score_dataframe


DATA_PATH = "datathonFINAL.parquet"
SAMPLE_SIZE = 50_000
INFERENCE_BATCH_SIZE = 16

OUTPUT_PLATFORM = "manipulasyon_platformlari.png"
OUTPUT_LANGUAGE = "manipulasyon_diller.png"
OUTPUT_SCORE_DIST = "guvenilirlik_dagilimi.png"
OUTPUT_AUTHOR = "author_risk_kumeleri.png"
OUTPUT_REPORT = "model_report.txt"
OUTPUT_CSV = "model_results_sample.csv"


def read_sample(path, sample_size):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} bulunamadı.")

    parquet_file = pq.ParquetFile(path)
    batch = next(parquet_file.iter_batches(batch_size=sample_size))
    return batch.to_pandas()


def save_platform_chart(scored):
    risky = scored[scored["risk_score_pct"] >= 70].copy()

    plt.figure(figsize=(10, 6))
    if len(risky) == 0 or "url" not in risky.columns:
        plt.text(0.5, 0.5, "Yüksek riskli içerik bulunamadı.", ha="center", va="center")
        plt.axis("off")
    else:
        order = risky["url"].fillna("UNKNOWN").value_counts().head(10).index
        sns.countplot(
            data=risky,
            y="url",
            order=order,
            hue="url",
            legend=False,
            palette="Reds_r",
        )
        plt.title("Yüksek Riskli İçeriklerin Platform Dağılımı", fontsize=14)
        plt.xlabel("İçerik Sayısı")
        plt.ylabel("Platform")

    plt.tight_layout()
    plt.savefig(OUTPUT_PLATFORM, dpi=300)
    plt.close()
    print(f"> Grafik oluşturuldu: {OUTPUT_PLATFORM}")


def save_language_chart(scored):
    risky = scored[scored["risk_score_pct"] >= 70].copy()

    plt.figure(figsize=(10, 6))
    if len(risky) == 0 or "language" not in risky.columns:
        plt.text(0.5, 0.5, "Yüksek riskli içerik bulunamadı.", ha="center", va="center")
        plt.axis("off")
    else:
        order = risky["language"].fillna("UNKNOWN").value_counts().head(10).index
        sns.countplot(
            data=risky,
            x="language",
            order=order,
            hue="language",
            legend=False,
            palette="Oranges_r",
        )
        plt.title("Yüksek Riskli İçeriklerin Dil Dağılımı", fontsize=14)
        plt.xlabel("Dil")
        plt.ylabel("İçerik Sayısı")

    plt.tight_layout()
    plt.savefig(OUTPUT_LANGUAGE, dpi=300)
    plt.close()
    print(f"> Grafik oluşturuldu: {OUTPUT_LANGUAGE}")


def save_score_distribution(scored):
    plt.figure(figsize=(10, 6))
    sns.histplot(scored["organic_score_pct"], bins=50, kde=True, color="teal")
    plt.title("Organiklik Skoru Dağılımı", fontsize=14)
    plt.xlabel("Organiklik Skoru")
    plt.ylabel("İçerik Sayısı")
    plt.axvline(x=55, color="orange", linestyle="--", label="Orta Risk Eşiği")
    plt.axvline(x=30, color="red", linestyle="--", label="Yüksek Risk Eşiği")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_SCORE_DIST, dpi=300)
    plt.close()
    print(f"> Grafik oluşturuldu: {OUTPUT_SCORE_DIST}")


def save_author_chart(scored):
    plt.figure(figsize=(10, 6))

    if "author_hash" not in scored.columns:
        plt.text(0.5, 0.5, "author_hash kolonu bulunamadı.", ha="center", va="center")
        plt.axis("off")
    else:
        author_summary = (
            scored.groupby("author_hash")
            .agg(
                post_count=("author_hash", "count"),
                avg_risk=("risk_score_pct", "mean"),
                max_risk=("risk_score_pct", "max"),
                high_risk_count=("risk_score_pct", lambda x: int((x >= 70).sum())),
            )
            .reset_index()
        )

        author_summary = author_summary[author_summary["post_count"] >= 2].copy()

        if len(author_summary) == 0:
            plt.text(0.5, 0.5, "Yeterli author kümesi bulunamadı.", ha="center", va="center")
            plt.axis("off")
        else:
            author_summary["risk_ratio"] = (
                author_summary["high_risk_count"] / author_summary["post_count"].clip(lower=1)
            )

            top_authors = author_summary.sort_values(
                ["risk_ratio", "avg_risk", "post_count"],
                ascending=[False, False, False],
            ).head(10)

            sns.barplot(
                data=top_authors,
                y="author_hash",
                x="avg_risk",
                hue="author_hash",
                legend=False,
                palette="Purples_r",
            )

            plt.title("Şüpheli Author Kümeleri - Ortalama Risk", fontsize=14)
            plt.xlabel("Ortalama Risk Skoru")
            plt.ylabel("Author Hash")

    plt.tight_layout()
    plt.savefig(OUTPUT_AUTHOR, dpi=300)
    plt.close()
    print(f"> Grafik oluşturuldu: {OUTPUT_AUTHOR}")


def build_report(scored):
    total = len(scored)
    high_risk = int((scored["risk_score_pct"] >= 70).sum())
    mid_risk = int(((scored["risk_score_pct"] >= 45) & (scored["risk_score_pct"] < 70)).sum())
    low_risk = total - high_risk - mid_risk

    quantiles = scored["organic_score_pct"].quantile(
        [0, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0]
    )

    lines = [
        "MULTILINGUAL MANIPÜLASYON / ANOMALİ MODEL RAPORU",
        "=" * 55,
        "",
        "Not: Veri setinde gerçek bot/insan etiketi olmadığı için klasik accuracy iddiası yapılmaz.",
        "Bu rapor XLM-RoBERTa classifier + davranışsal/yapısal risk katmanının skor dağılımını gösterir.",
        "",
        f"Okunan satır: {total:,}",
        f"Yüksek riskli içerik: {high_risk:,} ({high_risk / max(total, 1) * 100:.2f}%)",
        f"Orta riskli içerik: {mid_risk:,} ({mid_risk / max(total, 1) * 100:.2f}%)",
        f"Düşük riskli içerik: {low_risk:,} ({low_risk / max(total, 1) * 100:.2f}%)",
        "",
        "Organiklik skoru yüzdelikleri:",
    ]

    for q, value in quantiles.items():
        lines.append(f"- q{int(q * 100):02d}: {value:.2f}")

    lines.extend(["", "Risk seviyesi dağılımı:"])
    if "risk_level" in scored.columns:
        for level, count in scored["risk_level"].value_counts().items():
            lines.append(f"- {level}: {count:,}")

    risky = scored[scored["risk_score_pct"] >= 70].copy()

    lines.extend(["", "Yüksek riskli içeriklerde ilk platformlar:"])
    if len(risky) > 0 and "url" in risky.columns:
        for platform, count in risky["url"].fillna("UNKNOWN").value_counts().head(10).items():
            lines.append(f"- {platform}: {count:,}")
    else:
        lines.append("- Yüksek riskli veri bulunamadı.")

    lines.extend(["", "Yüksek riskli içeriklerde ilk diller:"])
    if len(risky) > 0 and "language" in risky.columns:
        for language, count in risky["language"].fillna("UNKNOWN").value_counts().head(10).items():
            lines.append(f"- {language}: {count:,}")
    else:
        lines.append("- Yüksek riskli veri bulunamadı.")

    lines.extend(["", "Yüksek riskli içeriklerde ilk temalar:"])
    if len(risky) > 0 and "primary_theme" in risky.columns:
        for theme, count in risky["primary_theme"].fillna("UNKNOWN").value_counts().head(10).items():
            lines.append(f"- {theme}: {count:,}")
    else:
        lines.append("- Yüksek riskli veri bulunamadı.")

    lines.extend(["", "Classifier / yapısal skor özeti:"])
    if "model_risk_score" in scored.columns:
        lines.append(f"- Ortalama transformer risk: {scored['model_risk_score'].mean() * 100:.2f}")
    if "structural_risk_score" in scored.columns:
        lines.append(f"- Ortalama yapısal risk: {scored['structural_risk_score'].mean() * 100:.2f}")
    lines.append(f"- Ortalama final risk: {scored['risk_score_pct'].mean():.2f}")
    lines.append(f"- Medyan final risk: {scored['risk_score_pct'].median():.2f}")
    lines.append(f"- Maksimum final risk: {scored['risk_score_pct'].max():.2f}")

    lines.extend(["", "En riskli 10 örnek:"])
    top_risky = scored.sort_values("risk_score_pct", ascending=False).head(10)

    for _, row in top_risky.iterrows():
        text = str(row.get("original_text", "") or "").replace("\n", " ")[:180]
        lines.append(
            f"- risk={row.get('risk_score_pct', 0):.2f} "
            f"org={row.get('organic_score_pct', 0):.2f} "
            f"| platform={row.get('url')} lang={row.get('language')} theme={row.get('primary_theme')} "
            f"| model={row.get('model_risk_score', row.get('model_anomaly_score', 0)):.4f} "
            f"structural={row.get('structural_risk_score', 0):.4f} "
            f"| metin={text}"
        )

    return "\n".join(lines) + "\n"


def save_outputs(scored):
    selected_cols = [
        "risk_level",
        "decision",
        "organic_score_pct",
        "risk_score_pct",
        "model_risk_score",
        "model_anomaly_score",
        "structural_risk_score",
        "final_anomaly_score",
        "structural_reasons",
        "url",
        "language",
        "primary_theme",
        "main_emotion",
        "sentiment",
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
        "author_rapid_post_ratio",
        "author_hash",
        "date",
        "original_text",
        "english_keywords",
    ]

    existing_cols = [col for col in selected_cols if col in scored.columns]
    scored[existing_cols].to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"> CSV oluşturuldu: {OUTPUT_CSV}")

    try:
        report = build_report(scored)
        Path(OUTPUT_REPORT).write_text(report, encoding="utf-8")
        print(f"> Rapor oluşturuldu: {OUTPUT_REPORT}")
    except Exception as exc:
        print(f"> Rapor oluşturulamadı ama grafikler/CSV hazır. Hata: {exc}")


def main():
    try:
        sns.set_theme(style="whitegrid")
    except Exception:
        pass

    print(f"Veri kümesi yükleniyor: ilk {SAMPLE_SIZE:,} satır...")
    df = read_sample(DATA_PATH, SAMPLE_SIZE)

    print("Yeni multilingual model ile skorlanıyor...")
    scored = score_dataframe(
        df,
        include_reasons=False,
        inference_batch_size=INFERENCE_BATCH_SIZE,
    )

    print("Grafikler oluşturuluyor...")
    save_platform_chart(scored)
    save_language_chart(scored)
    save_score_distribution(scored)
    save_author_chart(scored)
    save_outputs(scored)

    print("Tüm dashboard çıktıları hazır.")


if __name__ == "__main__":
    main()
