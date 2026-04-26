import pandas as pd
import pyarrow.parquet as pq

file_path = 'datathonFINAL.parquet'

# Çok büyük bir dosya olduğu için sadece ilk 10.000 satırı okuyarak başlayalım (Sample okuma)
# Bellek kontrolü (RAM'in dolmasını önlemek) için pq.ParquetFile kullanıyoruz.
print("Parquet dosyası inceleniyor...")
parquet_file = pq.ParquetFile(file_path)

print(f"Toplam Satır Grubu (Row Group) Sayısı: {parquet_file.num_row_groups}")
print(f"Schema (Sütunlar): {parquet_file.schema.names}")

# İlk 10.000 satırı alıyoruz
print("İlk 10.000 satır örnek olarak yükleniyor...")
batches = parquet_file.iter_batches(batch_size=10000)
first_batch = next(batches)
df_sample = first_batch.to_pandas()

print(f"\nÖrnek veri seti boyutu: {df_sample.shape}")
print("\nİlk 5 satır:")
print(df_sample.head())

# İsterseniz bu örneklemi daha sonra hızlıca çalışmak için CSV veya küçük bir Parquet olarak kaydedebiliriz:
# df_sample.to_parquet("sample_data.parquet")
