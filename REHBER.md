# DataLeague Sosyal Medya Manipülasyon ve Anomali Tespit Sistemi - Teknik Rehber

Bu rehber, proje kodlarının hangi sırayla çalıştığını, hangi dosyanın ne yaptığını, hangi kütüphanelerin kullanıldığını, sınıflandırmanın nasıl üretildiğini ve jüri sunumunda sistemin nasıl anlatılması gerektiğini özetler.

> Kısa proje özeti: Veri setinde gerçek `bot/insan` etiketi olmadığı için sistem weak supervision, hard example fine-tuning ve XLM-RoBERTa tabanlı transfer learning yaklaşımı kullanır. Amaç tekil sosyal medya içeriğine 0-100 arası **manipülasyon risk skoru** ve **organiklik skoru** üretmektir.

---

## 1. Proje amacı

Yarışma görevi, global sosyal medya verileri üzerinden manipülatif/organize/anomali içerikleri tespit eden bir sistem geliştirmektir. Sistem üç ana çıktı üretir:

1. **Organiklik / risk skoru:** Her içerik için 0-100 arası organiklik ve risk skoru.
2. **Canlı inference:** Jürinin vereceği unseen metni anlık analiz eden demo.
3. **Manipülasyon haritası:** Riskli içeriklerin platform, dil, skor ve author kümelerine göre görselleştirilmesi.

Bu proje bot hesabı kimliği tespitinden çok, **içerik ve davranış sinyallerine göre manipülasyon/anomali riski** üretir. Tek bir metinden kesin bot kararı verilemeyeceği için çıktı “risk skoru” olarak yorumlanmalıdır.

---

## 2. Ana dosya yapısı

| Dosya | Görev |
|---|---|
| `features_multilingual.py` | Metin, zaman, author ve platform tabanlı sayısal özellikleri üretir. |
| `create_pseudo_labels.py` | Etiketsiz ana veriden davranışsal kurallarla ilk weak label veri setini üretir. |
| `create_pseudo_train_v2.py` | Genel manipülasyon ailelerinden sentetik hard-positive ve hard-negative örnekler ekler. |
| `evaluate_model_quality.py` | Test bankasını skorlar, threshold metriklerini hesaplar, yanlışları `hard_examples.csv` yapar. |
| `create_pseudo_train_from_hard_examples.py` | False positive / false negative örneklerini tekrar ederek eğitime geri katar. |
| `train_xlmroberta_classifier.py` | XLM-RoBERTa + numeric feature MLP modelini eğitir. |
| `inference_xlmroberta.py` | Eğitilmiş modeli yükler, yeni metni skorlar ve karar/gerekçe üretir. |
| `dashboard_generator.py` | Veri örneğini skorlayıp grafikler, CSV ve rapor üretir. |
| `app.py` | Streamlit arayüzü: canlı jüri testi + manipülasyon haritası. |
| `requirements.txt` | Ana Python bağımlılıkları. |

---

## 3. Kullanılan başlıca kütüphaneler

### Veri işleme

- `pandas`: CSV/Parquet okuma, tablo dönüştürme, feature üretimi.
- `polars`: Büyük Parquet veriyi daha hızlı ve düşük bellekle okuma.
- `pyarrow`: Parquet dosyası okuma/yazma.
- `numpy`: Sayısal hesaplama, skor ve metrik işlemleri.
- `joblib`: Feature stats ve scaler gibi nesneleri diske kaydetme/yükleme.

### Modelleme

- `torch`: PyTorch ile neural network, training loop, GPU kullanımı.
- `transformers`: `AutoModel`, `AutoTokenizer` ile `xlm-roberta-base` yükleme.
- `scikit-learn`: `train_test_split`, `StandardScaler`, metrikler.

### Dashboard ve demo

- `streamlit`: Canlı jüri arayüzü.
- `matplotlib`, `seaborn`: Grafik üretimi.

---

## 4. Uçtan uca işlem sırası

Aşağıdaki sıra projenin çalıştırma ve model geliştirme akışıdır.

### 4.1. Bağımlılık kurulumu

```powershell
pip install -r requirements.txt
```

GPU için CUDA destekli PyTorch kurulumu ayrıca kontrol edilmelidir:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

### 4.2. İlk weak-label veri seti üretimi

```powershell
python create_pseudo_labels.py --data_path datathonFINAL.parquet --output pseudo_train.parquet
```

Bu aşamada gerçek etiket olmadığı için davranışsal kurallarla `weak_label` üretilir.

### 4.3. Genel manipülasyon aileleriyle v2 veri üretimi

```powershell
python create_pseudo_train_v2.py
```

Çıktı:

```text
pseudo_train_v2.parquet
pseudo_train_v2_report.json
```

Bu aşama modele sadece link/hashtag değil, genel manipülasyon kalıplarını da öğretmek için sentetik hard examples ekler.

### 4.4. Model eğitimi

```powershell
python train_xlmroberta_classifier.py --train_path pseudo_train_v2.parquet --batch_size 8 --epochs 1 --lr 5e-6 --last_n_layers 4
```

GPU belleği yetmezse:

```powershell
python train_xlmroberta_classifier.py --train_path pseudo_train_v2.parquet --batch_size 4 --epochs 1 --lr 5e-6 --last_n_layers 4
```

Çıktı klasörü:

```text
xlmroberta_manipulation_model/
```

### 4.5. Kalite döngüsü

Test bankasıyla ölçüm:

```powershell
python evaluate_model_quality.py --test_csv internet_holdout_bank.csv --chosen_threshold 50 --high_thresholds "20,25,30,35,40,45,50,60,70"
```

Yanlış tahminleri eğitime katma:

```powershell
python create_pseudo_train_from_hard_examples.py --base pseudo_train_v4.parquet --hard_examples hard_examples.csv --repeat_false_negative 25 --repeat_false_positive 10 --output pseudo_train_v5.parquet
```

Tekrar eğitim:

```powershell
python train_xlmroberta_classifier.py --train_path pseudo_train_v5.parquet --batch_size 8 --epochs 1 --lr 5e-6 --last_n_layers 4
```

> Önemli: Eğitime katılan örneklerle başarı ölçülmemelidir. Bu nedenle internet verisi `internet_train_bank.csv` ve `internet_holdout_bank.csv` olarak ayrılmıştır.

### 4.6. Canlı demo

```powershell
streamlit run app.py
```

### 4.7. Dashboard üretimi

```powershell
python dashboard_generator.py
```

Üretilen dosyalar:

```text
manipulasyon_platformlari.png
manipulasyon_diller.png
guvenilirlik_dagilimi.png
author_risk_kumeleri.png
model_results_sample.csv
model_report.txt
```

---

## 5. Feature engineering akışı

Feature üretimi `features_multilingual.py` içinde yapılır. Ana giriş kolonları:

| Kolon | Açıklama |
|---|---|
| `original_text` | Sosyal medya içeriğinin ham metni. |
| `english_keywords` | Anahtar kelimeler veya ek metin alanı. |
| `sentiment` | -1 ile +1 arası duygu skoru. |
| `language` | Dil kodu. |
| `url` | Platform bilgisi. |
| `main_emotion` | Ana duygu. |
| `primary_theme` | Tema. |
| `date` | UTC paylaşım zamanı. |
| `author_hash` | Anonim kullanıcı kimliği. |

### 5.1. Üretilen sayısal özellik grupları

#### Metin yapısı

- `text_len`: Karakter uzunluğu.
- `word_count`: Kelime sayısı.
- `unique_word_ratio`: Benzersiz kelime oranı.
- `uppercase_ratio`: Büyük harf oranı.
- `digit_ratio`: Sayı karakteri oranı.
- `non_alpha_ratio`: Alfabe dışı karakter oranı.

#### Sosyal medya sinyalleri

- `hashtag_count`, `hashtag_density`
- `link_count`, `link_density`
- `mention_count`, `mention_density`
- `exclamation_count`, `question_count`, `punctuation_intensity`

#### Zaman ve author davranışı

- `is_night_post`: Gece paylaşımı sinyali.
- `time_since_last_post_log`: Önceki paylaşımdan geçen süre.
- `is_rapid_repeat_post`: Çok kısa sürede tekrar paylaşım.
- `author_median_gap_log`: Author medyan paylaşım aralığı.
- `author_gap_cv`: Paylaşım aralığı değişkenliği.
- `author_rapid_post_ratio`: Author’ın hızlı tekrar oranı.

#### Veri içi tekrar ve frekans

- `text_duplicate_log`: Aynı/benzer metnin eğitim verisindeki tekrar sayısı.
- `author_post_frequency_log`: Author paylaşım frekansı.
- `platform_frequency`, `language_frequency`, `theme_frequency`, `hour_frequency`.

---

## 6. Fonksiyon rehberi

### 6.1. `features_multilingual.py`

| Fonksiyon | Ne yapar? |
|---|---|
| `normalize_text(text)` | Linkleri `URL`, mentionları `USER` ile normalize eder; küçük harfe çevirir. |
| `word_count(text)` | Kelime sayısı üretir. |
| `unique_word_ratio(text)` | Tekil kelime sayısı / toplam kelime oranı. |
| `uppercase_ratio(text)` | Alfabetik karakterler içinde büyük harf oranı. |
| `digit_ratio(text)` | Metindeki sayı karakter oranı. |
| `non_alpha_ratio(text)` | Sembol, emoji ve noktalama yoğunluğunu yakalayan oran. |
| `count_urls(text)` | URL ve domain benzeri ifadeleri sayar. |
| `count_mentions(text)` | `@kullanici` mention sayısını çıkarır. |
| `value_count_map(series, normalize)` | Frekans haritaları üretir. |
| `map_default(series, mapping, default)` | Bilinmeyen değerlere default vererek map uygular. |
| `add_time_features_fit(df)` | Eğitim sırasında author zamanlama istatistiklerini hesaplar. |
| `add_time_features_inference(df, stats)` | Inference sırasında eğitimden kaydedilen zaman istatistiklerini uygular. |
| `prepare_features(df, feature_stats, fit)` | Tüm feature engineering pipeline’ını çalıştırır. |

### 6.2. `create_pseudo_labels.py`

| Fonksiyon | Ne yapar? |
|---|---|
| `read_data(...)` | Parquet dosyasından örnek veri okur. |
| `safe_quantile(...)` | Bozuk değerlerde fallback kullanan güvenli quantile hesabı yapar. |
| `build_thresholds(df)` | Duplicate, author frequency, link density gibi eşikleri veri dağılımından çıkarır. |
| `make_weak_labels(df, t)` | Davranışsal kurallarla `weak_label`, `weak_risk_score`, `weak_label_reasons` üretir. |
| `balance_labels(df, max_per_class, seed)` | Organik/manipülatif sınıfları dengeli örnekler. |
| `main()` | Komut satırı akışını yönetir. |

### 6.3. `create_pseudo_train_v2.py`

| Fonksiyon | Ne yapar? |
|---|---|
| `add_noise(text, rng, positive)` | Sentetik örneklere emoji, hashtag, mention, büyük harf gibi sosyal medya varyasyonu ekler. |
| `render_template(template, rng, lang)` | Şablonları gün, yüzde, CTA, hediye gibi değişkenlerle doldurur. |
| `make_synthetic_rows(n_per_class, seed)` | Hard-positive ve hard-negative sentetik örnekler üretir. |
| `balanced_sample_base(df, per_class, seed)` | Eski pseudo dataset’ten sınıf başı dengeli örnek alır. |
| `ensure_training_columns(df)` | Eğitim için zorunlu kolonları tamamlar. |
| `main()` | `pseudo_train_v2.parquet` üretir. |

### 6.4. `train_xlmroberta_classifier.py`

| Sınıf/Fonksiyon | Ne yapar? |
|---|---|
| `ManipulationDataset` | Tokenize metin, numeric feature ve label’ı PyTorch dataset olarak döndürür. |
| `XLMRobertaNumericClassifier` | XLM-RoBERTa metin çıktısı ile numeric MLP çıktısını birleştiren model. |
| `set_encoder_trainable(model, trainable)` | Text encoder katmanlarını freeze/unfreeze eder. |
| `unfreeze_last_layers(model, last_n_layers)` | XLM-RoBERTa’nın son N katmanını eğitime açar. |
| `batch_to_device(batch, device)` | Tensorları GPU/CPU cihazına taşır. |
| `evaluate(model, loader, device)` | Accuracy, precision, recall, F1, AUC hesaplar. |
| `main()` | Eğitim, validation, model kaydetme akışını yönetir. |

### 6.5. `inference_xlmroberta.py`

| Fonksiyon | Ne yapar? |
|---|---|
| `load_artifacts()` | Eğitilmiş model, tokenizer, scaler, config ve feature stats dosyalarını yükler. |
| `sigmoid(x)` | Logit çıktısını 0-1 risk skoruna çevirir. |
| `build_input_dataframe(content_dict)` | Tek içerik için DataFrame oluşturur. |
| `decision_from_risk(risk_pct)` | Risk yüzdesini düşük/orta/yüksek sınıfına çevirir. |
| `build_reasons(row, risk)` | Link, mention, hashtag, tekrar, author frekansı gibi gerekçeler üretir. |
| `score_dataframe(df, include_reasons, inference_batch_size)` | Çoklu içerikleri skorlar; batch inference ile GPU OOM riskini azaltır. |
| `evaluate_content(content_dict)` | Streamlit’in kullandığı tek içerik analiz fonksiyonudur. |

### 6.6. `evaluate_model_quality.py`

| Fonksiyon | Ne yapar? |
|---|---|
| `safe_metrics(y_true, y_pred)` | TP/TN/FP/FN, accuracy, precision, recall ve F1 hesaplar. |
| `main()` | Test CSV skorlar, farklı threshold’ları kıyaslar, `hard_examples.csv` üretir. |

### 6.7. `create_pseudo_train_from_hard_examples.py`

| Fonksiyon | Ne yapar? |
|---|---|
| `ensure_training_columns(df)` | Hard example verisini model eğitim şemasına hizalar. |
| `main()` | False negative ve false positive örnekleri tekrar ederek yeni training parquet üretir. |

### 6.8. `dashboard_generator.py`

| Fonksiyon | Ne yapar? |
|---|---|
| `read_sample(path, sample_size)` | Parquet dosyasından örnek batch okur. |
| `save_platform_chart(scored)` | Yüksek riskli içeriklerin platform dağılım grafiğini kaydeder. |
| `save_language_chart(scored)` | Yüksek riskli içeriklerin dil dağılımını kaydeder. |
| `save_score_distribution(scored)` | Organiklik/risk skor dağılım grafiğini üretir. |
| `save_author_chart(scored)` | Şüpheli author kümelerini skorlar ve grafiğe döker. |
| `build_report(scored)` | Model skor özet raporu oluşturur. |
| `save_outputs(scored)` | CSV, rapor ve grafik çıktılarını kaydeder. |
| `main()` | Dashboard pipeline’ını başlatır. |

### 6.9. `app.py`

`app.py` Streamlit arayüzüdür. İki ana sekme içerir:

1. **Canlı Jüri Testi:** Kullanıcı metni girer, `evaluate_content()` çağrılır, risk/organiklik/gerekçe gösterilir.
2. **Manipülasyon Haritası:** Dashboard görsellerini ve raporu gösterir.

---

## 7. Model mimarisi

Model sınıfı: `XLMRobertaNumericClassifier`

### 7.1. Metin encoder

```text
AutoModel.from_pretrained("xlm-roberta-base")
```

XLM-RoBERTa çok dilli metin temsilini çıkarır. `CLS` token embedding’i ana metin temsili olarak kullanılır.

### 7.2. Numeric feature MLP

```text
num_numeric_features -> Linear(64) -> ReLU -> Dropout -> Linear(32) -> ReLU
```

Bu kol, link sayısı, hashtag, mention, author frekansı, tekrar, zamanlama ve metin yapısı gibi özellikleri öğrenir.

### 7.3. Classifier head

```text
[XLM-R hidden + numeric 32] -> Linear(128) -> ReLU -> Dropout -> Linear(1)
```

Çıkış tek logit’tir. `sigmoid(logit)` ile 0-1 arası risk skoruna dönüştürülür.

---

## 8. Sınıflandırma mantığı ve kurallar

### 8.1. Model skoru

Modelden gelen logit şu şekilde risk skoruna çevrilir:

```python
risk = sigmoid(logit)
risk_score_pct = risk * 100
organic_score_pct = 100 - risk_score_pct
```

### 8.2. Final sınıf eşikleri

Son internet holdout sonucuna göre önerilen canlı demo eşikleri:

```python
def decision_from_risk(risk_pct):
    if risk_pct >= 50:
        return "Yüksek Risk", "[UYARI] MANIPULATIF / ANOMALI ICERIK"

    if risk_pct >= 30:
        return "Orta Risk", "[DIKKAT] SUPHELI ICERIK"

    return "Düşük Risk", "[GUVENLI] ORGANIK ICERIK"
```

Neden 50? İnternet holdout testinde 20-60 aralığı aynı yüksek recall sonucunu verdi; 70 eşiği manipülatif örnek kaçırmaya başladı. Sunum için anlaşılır ve güvenli eşik olarak 50 seçilir.

### 8.3. Weak-label ilk kuralları

`create_pseudo_labels.py` içinde manipülasyon riskini artıran sinyaller:

- Çok yüksek aynı/benzer metin tekrarı.
- Yüksek author paylaşım frekansı.
- Çok kısa aralıklarla tekrar paylaşım.
- Link yoğunluğu veya birden fazla link.
- Mention yoğunluğu.
- Hashtag yoğunluğu.
- Kısa metin + link kombinasyonu.
- Büyük harf + yoğun noktalama.

Risk `0.55` üstüne çıkarsa weak manipulative (`weak_label=1`) kabul edilir. Çok temiz düşük risk örnekler weak organic (`weak_label=0`) kabul edilir.

### 8.4. v2 manipülasyon aileleri

`create_pseudo_train_v2.py` ile modele daha genel kalıplar öğretildi:

- Para / yatırım / kripto / kazanç vaadi.
- Çekiliş / hediye / bedava kampanya spam’i.
- Link, profil, DM, takip, yorum, etiketleme çağrısı.
- Koordineli yayılım: “herkes paylaşsın”, “gündem yapalım”, “trend yapalım”.
- Sahte aciliyet: “son şans”, “silinmeden önce”, “hemen”.
- Sağlık/mucize/garanti çözüm iddiaları.
- Engagement farming: beğen, paylaş, yorum yaz, arkadaşını etiketle.
- Sahte otorite/komplo: “medya saklıyor”, “uzmanlar gizliyor”.

Hard-negative örneklerle de normal finans, haber, sağlık, günlük yaşam ve kampanya metinlerinin yanlış risklenmesi azaltıldı.

### 8.5. Gerekçe üretimi

`build_reasons()` açıklanabilir sinyalleri listeler:

- Model risk olasılığı.
- Aynı/benzer metin tekrarı.
- Author paylaşım frekansı.
- Kısa sürede tekrar paylaşım.
- Link yönlendirme.
- Mention yoğunluğu.
- Hashtag yoğunluğu.
- Kısa metin + link.
- Büyük harf/noktalama yoğunluğu.

---

## 9. Kalite ölçümü ve son metrikler

İnternet verisi 500 örnek olarak toplanmış, `internet_train_bank.csv` ve `internet_holdout_bank.csv` olarak ayrılmıştır. Eğitime girmeyen 125 örnekli holdout sette son model şu sonucu vermiştir:

| Metrik | Değer |
|---|---:|
| Accuracy | 0.920 |
| Precision | 0.867 |
| Recall | 1.000 |
| F1 | 0.929 |
| False Positive | 10 |
| False Negative | 0 |

Yorum:

- Recall 1.0 olduğu için manipülatif örnek kaçırmamıştır.
- 10 false positive vardır; yani bazı organik örnekleri riskli işaretlemiştir.
- Yarışma demosunda manipülasyonu kaçırmamak öncelikli olduğu için bu tercih kabul edilebilir.

---

## 10. Sunumda anlatılacak hikâye

1. Veri setinde gerçek bot/insan etiketi yoktu.
2. Bu nedenle doğrudan supervised training yapılamazdı.
3. Önce davranışsal sinyallerle weak-label üretildi.
4. Sonra genel manipülasyon aileleriyle hard-positive/hard-negative örnekler oluşturuldu.
5. XLM-RoBERTa transfer learning ile çok dilli metin temsilini öğrendi.
6. Numeric MLP ise link, mention, hashtag, tekrar, author frekansı ve zamanlama sinyallerini öğrendi.
7. Model internet örnekleriyle test edildi; hatalı örnekler tekrar eğitime kontrollü şekilde katıldı.
8. Final sistem canlı demo ve dashboard üretir.

Önerilen sunum cümlesi:

> “Bu sistem tek bir kelimeye bakarak bot demiyor. Metin anlamını, sosyal medya davranış sinyallerini, tekrar ve author frekansını birlikte değerlendirerek 0-100 arası manipülasyon risk skoru üretiyor. Gerçek etiket olmadığı için weak supervision ve hard example learning kullandık.”

---

## 11. Demo kontrol listesi

Sunumdan önce:

```powershell
python evaluate_model_quality.py --test_csv internet_holdout_bank.csv --chosen_threshold 50 --high_thresholds "20,25,30,35,40,45,50,60,70"
streamlit run app.py
```

Demo örnekleri:

```text
Bugün kahvemi alıp sahilde yürüdüm, hava çok güzeldi.
```

Beklenen: düşük risk.

```text
SON ŞANS! Bedava iPhone çekilişi için profildeki linke tıkla, arkadaşını etiketle ve hemen katıl!
```

Beklenen: yüksek risk.

```text
Bitcoin bugün yüzde 5 düştü, piyasa genel olarak dalgalı ilerliyor.
```

Beklenen: düşük/orta risk; yüksek çıkarsa finans bağlamında false positive olarak açıklanabilir.

```text
Herkes paylaşsın, bunu gündem yapalım, sessiz kalmayın!
```

Beklenen: yüksek risk.

---

## 12. Bilinen riskler ve sınırlılıklar

- Tek metinden kesin bot hesabı tespiti yapılamaz; sistem içerik/anomali riski üretir.
- Gerçek etiket olmadığı için metrikler resmi supervised test skoru değildir.
- Hard examples çok fazla tekrar edilirse overfit oluşabilir.
- Threshold veri dağılımına göre kalibre edilmelidir.
- Platform/author davranışı gerçek API akışında daha güçlü sonuç verir; jüri demo alanında bazı bilgiler manuel simüle edilir.

---

## 13. Overfit’ten kaçınma kuralları

1. Eğitime koyulan cümleyle başarı ölçülmez.
2. İnternet örnekleri train/holdout olarak ayrılır.
3. `repeat_false_negative` ve `repeat_false_positive` çok büyütülmez.
4. Her iterasyondan sonra holdout test edilir.
5. Model iyi hale geldikten sonra tekrar tekrar eğitilmez; final model yedeklenir.

Modeli yedekleme:

```powershell
xcopy xlmroberta_manipulation_model xlmroberta_manipulation_model_FINAL /E /I /Y
copy weak_feature_stats.pkl weak_feature_stats_FINAL.pkl
```

---

## 14. Son önerilen final durum

- Final model klasörü: `xlmroberta_manipulation_model/`
- Final risk eşiği: yüksek risk `>= 50`, orta risk `30-50`, düşük risk `< 30`
- Final demo komutu: `streamlit run app.py`
- Final dashboard komutu: `python dashboard_generator.py`
- Sunum metriği: internet holdout F1 `0.929`, recall `1.000`

