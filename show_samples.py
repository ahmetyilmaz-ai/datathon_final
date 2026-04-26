import pandas as pd
import polars as pl
import joblib

# Modelleri yükle
model = joblib.load('anomaly_model.pkl')
scaler = joblib.load('score_scaler.pkl')

# Veriden rastgele (veya baştan) 1000 satır çek
df = pl.scan_parquet('datathonFINAL.parquet').head(1000).collect().to_pandas()
df['english_keywords'] = df['english_keywords'].fillna('')

# Tahmin yaptır
transformed = model.named_steps['preprocessor'].transform(df)
df['raw_score'] = model.named_steps['classifier'].decision_function(transformed)
df['prediction'] = model.named_steps['classifier'].predict(transformed)
df['organic_score'] = scaler.transform(df[['raw_score']]).flatten()

# Dosyaya yazdır (Encoding hatası olmaması için)
with open("gercek_veriler.txt", "w", encoding="utf-8") as f:
    f.write("===== VERİ SETİNDEN GERÇEK MANİPÜLATİF (BOT) ÖRNEKLERİ =====\n\n")
    bots = df[df['prediction'] == -1].head(3)
    for idx, row in bots.iterrows():
        f.write(f"Orijinal Metin: {row['original_text']}\n")
        f.write(f"Platform: {row['url']} | Dil: {row['language']} | Tema: {row['primary_theme']}\n")
        f.write(f"Organiklik Skoru: {row['organic_score']:.2f}\n")
        f.write("-" * 50 + "\n")

    f.write("\n===== VERİ SETİNDEN GERÇEK ORGANİK (İNSAN) ÖRNEKLERİ =====\n\n")
    normals = df[df['prediction'] == 1].head(3)
    for idx, row in normals.iterrows():
        f.write(f"Orijinal Metin: {row['original_text']}\n")
        f.write(f"Platform: {row['url']} | Dil: {row['language']} | Tema: {row['primary_theme']}\n")
        f.write(f"Organiklik Skoru: {row['organic_score']:.2f}\n")
        f.write("-" * 50 + "\n")
        
print("Örnekler gercek_veriler.txt dosyasına başarıyla kaydedildi.")
