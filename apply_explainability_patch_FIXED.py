# apply_explainability_patch_FIXED.py
# -*- coding: utf-8 -*-

from pathlib import Path
from datetime import datetime

TARGET = Path("inference_xlmroberta.py")

if not TARGET.exists():
    raise FileNotFoundError("inference_xlmroberta.py bulunamadı. Bu scripti proje klasöründe çalıştır.")

text = TARGET.read_text(encoding="utf-8")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
backup = Path(f"inference_xlmroberta_before_explainability_{timestamp}.py")
backup.write_text(text, encoding="utf-8")
print(f"Yedek alındı: {backup}")


def ensure_import_re(src):
    if "\nimport re\n" in src or src.startswith("import re\n"):
        return src

    if "import os\n" in src:
        return src.replace("import os\n", "import os\nimport re\n", 1)

    return "import re\n" + src


def replace_top_level_function(src, func_name, new_func_code):
    lines = src.splitlines(keepends=True)

    start = None
    for i, line in enumerate(lines):
        if line.startswith(f"def {func_name}("):
            start = i
            break

    if start is None:
        raise RuntimeError(f"{func_name} fonksiyonu bulunamadı.")

    end = len(lines)
    for j in range(start + 1, len(lines)):
        if lines[j].startswith("def ") or lines[j].startswith("class "):
            end = j
            break

    replacement = new_func_code.rstrip() + "\n\n"
    return "".join(lines[:start] + [replacement] + lines[end:])


NEW_DECISION_FROM_RISK = """def decision_from_risk(risk_pct):
    # Risk skorunu jüri demosunda okunabilir karara çevirir.
    # Bu skor gerçek bot olasılığı değil, manipülasyon/anomali risk skorudur.
    if risk_pct >= 50:
        return "Yüksek Risk", "[UYARI] MANIPULATIF / ANOMALI ICERIK"

    if risk_pct >= 30:
        return "Orta Risk", "[DIKKAT] SUPHELI ICERIK"

    return "Düşük Risk", "[GUVENLI] ORGANIK ICERIK"
"""


NEW_BUILD_REASONS = """def build_reasons(row, risk):
    # Model kararını insan tarafından okunabilir gerekçelere çevirir.
    reasons = []

    text = str(row.get("original_text", "") or "")
    text_l = text.lower()

    risk_pct = float(risk) * 100.0

    reasons.append(f"Final model risk skoru: %{risk_pct:.2f}.")

    if risk_pct >= 50:
        reasons.append("Karar: İçerik yüksek manipülasyon/anomali risk bölgesinde.")
    elif risk_pct >= 30:
        reasons.append("Karar: İçerik orta risk bölgesinde; manuel inceleme önerilir.")
    else:
        reasons.append("Karar: İçerik eğitim dağılımına daha yakın, düşük riskli görünüyor.")

    word_count = int(float(row.get("word_count", 0) or 0))
    link_count = int(float(row.get("link_count", 0) or 0))
    mention_count = int(float(row.get("mention_count", 0) or 0))
    hashtag_count = int(float(row.get("hashtag_count", 0) or 0))
    duplicate_count = int(float(row.get("text_duplicate_count", 1) or 1))
    author_freq = int(float(row.get("author_post_frequency", 1) or 1))
    rapid_post = int(float(row.get("is_rapid_repeat_post", 0) or 0))

    uppercase_ratio = float(row.get("uppercase_ratio", 0) or 0)
    digit_ratio = float(row.get("digit_ratio", 0) or 0)
    non_alpha_ratio = float(row.get("non_alpha_ratio", 0) or 0)
    punctuation_intensity = float(row.get("punctuation_intensity", 0) or 0)
    unique_word_ratio = float(row.get("unique_word_ratio", 0) or 0)

    found = []

    if link_count >= 1:
        found.append(f"Link/URL yönlendirmesi var: {link_count} adet link.")

    if mention_count >= 1:
        found.append(f"Başka hesaba yönlendirme/mention var: {mention_count} adet.")

    if hashtag_count >= 3:
        found.append(f"Hashtag yoğunluğu dikkat çekiyor: {hashtag_count} adet.")

    if word_count <= 8 and (link_count >= 1 or mention_count >= 1):
        found.append("Kısa metin içinde link/mention kullanımı manipülasyon sinyali olabilir.")

    finance_words = [
        "kazanç", "kazan", "kar", "kâr", "gelir", "pasif gelir", "ek gelir",
        "yatırım", "kripto", "coin", "borsa", "sinyal", "finansal özgürlük",
        "para", "tl", "dolar", "bonus", "ödül", "hediye", "çekiliş",
        "kampanya", "kupon", "bedava", "ücretsiz",
        "earn", "profit", "crypto", "bonus", "free", "giveaway", "reward"
    ]

    if any(w in text_l for w in finance_words):
        found.append("Para/kazanç/ödül/kampanya temalı ifade tespit edildi.")

    percent_patterns = [
        r"%\\s*\\d+",
        r"\\d+\\s*%",
        r"\\d+[.,]?\\d*\\s*x\\b",
        r"\\b\\d+\\s*(gün|saat|dakika)\\b",
        r"\\b\\d+\\s*(day|days|hour|hours)\\b",
    ]

    if any(re.search(p, text_l) for p in percent_patterns):
        found.append("Yüzde/oran/süre içeren vaat veya performans iddiası var.")

    promise_words = [
        "garanti", "kesin", "imkansız", "imkânsız", "risksiz", "zararsız",
        "mucize", "kanıtlanmış", "kesin çözüm", "sonuç veren",
        "guaranteed", "risk free", "miracle", "proven"
    ]

    if any(w in text_l for w in promise_words):
        found.append("Garanti/kesin sonuç/mucize benzeri güçlü vaat dili var.")

    cta_words = [
        "hemen", "şimdi", "katıl", "başvur", "tıkla", "linke", "profiline bak",
        "profile bak", "dm", "mesaj at", "yorum yaz", "takip et", "etiketle",
        "paylaş", "kaydet", "formu doldur", "kaçırma", "kontenjan",
        "click", "join", "follow", "comment", "tag", "share", "dm me", "apply now"
    ]

    if any(w in text_l for w in cta_words):
        found.append("Eyleme çağrı/yönlendirme dili var.")

    urgency_words = [
        "son şans", "acil", "son gün", "bugün bitiyor", "sınırlı süre",
        "silinmeden", "kaldırılmadan", "kaçırma", "geç kalma", "hemen",
        "limited", "urgent", "last chance", "before deleted", "act now"
    ]

    if any(w in text_l for w in urgency_words):
        found.append("Aciliyet veya panik oluşturan ifade var.")

    coordination_words = [
        "herkes paylaşsın", "gündem yapalım", "trend yapalım", "yayın",
        "sessiz kalmayın", "tüm gruplara gönder", "aynı etiketi", "herkes görsün",
        "medya saklıyor", "gizleniyor", "gerçekleri duyur",
        "make it trend", "share everywhere", "everyone post", "they are hiding"
    ]

    if any(w in text_l for w in coordination_words):
        found.append("Koordineli yayılım/propaganda çağrısı sinyali var.")

    authority_words = [
        "uzmanlar açıkladı", "doktorların söylemediği", "resmi kaynaklar açıklamıyor",
        "gizli formül", "gizli bilgi", "belge silinmeden",
        "doctors do not want", "secret trick", "hidden truth"
    ]

    if any(w in text_l for w in authority_words):
        found.append("Sahte otorite/gizli bilgi/komplo dili tespit edildi.")

    if uppercase_ratio >= 0.45 and word_count >= 5:
        found.append(f"Büyük harf oranı yüksek: {uppercase_ratio:.2f}.")

    if punctuation_intensity >= 0.25:
        found.append(f"Ünlem/soru işareti yoğunluğu yüksek: {punctuation_intensity:.2f}.")

    if digit_ratio >= 0.05 and word_count <= 40:
        found.append(f"Kısa metinde yoğun sayısal ifade var: digit_ratio={digit_ratio:.2f}.")

    if non_alpha_ratio >= 0.22 and word_count >= 5:
        found.append(f"Sembol/emoji/alfabe dışı karakter oranı dikkat çekiyor: {non_alpha_ratio:.2f}.")

    if unique_word_ratio <= 0.45 and word_count >= 12:
        found.append(f"Kelime çeşitliliği düşük; tekrar kalıbı olabilir: unique_word_ratio={unique_word_ratio:.2f}.")

    if duplicate_count >= 3:
        found.append(f"Aynı/benzer metin eğitim dağılımında yüksek tekrar gösteriyor: {duplicate_count} kez.")

    if author_freq >= 10:
        found.append(f"Author paylaşım frekansı yüksek: {author_freq} gönderi.")

    if rapid_post == 1:
        found.append("Kısa süre içinde tekrar paylaşım davranışı var.")

    if risk_pct >= 50 and not found:
        found.append(
            "Açık yapısal sinyal az olsa da metin temsili, eğitimde manipülatif örneklerle benzer semantik örüntü gösterdi."
        )

    if risk_pct < 30 and not found:
        found.append(
            "Link, mention, yoğun hashtag, aciliyet, vaat veya koordineli yayılım sinyali belirgin değil."
        )

    if not found:
        found.append("Belirgin açıklanabilir risk sinyali sınırlı; karar ağırlıklı olarak model skorundan geldi.")

    reasons.extend(found)

    if risk_pct >= 50:
        reasons.append("Özet: Model bu içeriği manipülasyon/spam/koordineli yayılım örüntülerine yakın bulduğu için yüksek risk verdi.")
    elif risk_pct >= 30:
        reasons.append("Özet: Bazı sinyaller şüpheli olduğu için içerik orta riskte tutuldu.")
    else:
        reasons.append("Özet: İçerik belirgin manipülasyon sinyali taşımadığı için düşük riskte kaldı.")

    return reasons
"""

text = ensure_import_re(text)
text = replace_top_level_function(text, "decision_from_risk", NEW_DECISION_FROM_RISK)
text = replace_top_level_function(text, "build_reasons", NEW_BUILD_REASONS)

text = text.replace('result["is_manipulative"] = result["risk_score_pct"] >= 70',
                    'result["is_manipulative"] = result["risk_score_pct"] >= 50')
text = text.replace("result['is_manipulative'] = result['risk_score_pct'] >= 70",
                    "result['is_manipulative'] = result['risk_score_pct'] >= 50")

TARGET.write_text(text, encoding="utf-8")

print("Tamamlandı: inference_xlmroberta.py güncellendi.")
print("Kontrol komutları:")
print("python inference_xlmroberta.py")
print("streamlit run app.py")
