import pandas as pd
import pyarrow.parquet as pq
import io

file_path = 'datathonFINAL.parquet'
output_file = 'veri_ozeti.txt'

print("Veri okunuyor (100.000 satır örneklem ile)...")
parquet_file = pq.ParquetFile(file_path)
df = next(parquet_file.iter_batches(batch_size=100000)).to_pandas()

with open(output_file, 'w', encoding='utf-8') as f:
    f.write("========== SOSYAL MEDYA VERİ SETİ ÖN BAKIŞ (EDA) ==========\n")
    f.write(f"Toplam Satır (Örneklem): {len(df)}\n")
    f.write(f"Sütun Sayısı: {len(df.columns)}\n\n")
    
    f.write("--- SÜTUNLAR VE VERİ TİPLERİ ---\n")
    buffer = io.StringIO()
    df.info(buf=buffer)
    f.write(buffer.getvalue())
    f.write("\n")
    
    f.write("--- EKSİK VERİLER (NULL DEĞERLER) ---\n")
    f.write(df.isnull().sum().to_string())
    f.write("\n\n")
    
    f.write("--- SAYISAL VERİ İSTATİSTİKLERİ (SENTIMENT VB.) ---\n")
    f.write(df.describe().to_string())
    f.write("\n\n")
    
    f.write("--- KATEGORİK SÜTUNLAR İÇİN EN ÇOK TEKRAR EDENLER (TOP 5) ---\n")
    cat_cols = ['language', 'url', 'main_emotion', 'primary_theme']
    for col in cat_cols:
        f.write(f"\n[{col}] Sütunu:\n")
        f.write(df[col].value_counts().head(5).to_string())
        f.write("\n")

print(f"Bitti! Detaylı veri özeti {output_file} dosyasına kaydedildi.")
