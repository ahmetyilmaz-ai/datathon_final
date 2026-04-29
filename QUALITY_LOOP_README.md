# Model Kalite Döngüsü

1. Test bankasıyla modeli topluca ölç.
2. Yanlış tahminleri hard_examples.csv olarak çıkar.
3. Hard example'ları eğitime ekle.
4. Modeli 1 epoch yeniden eğit.
5. Tekrar ölç.

Komutlar:

```powershell
python evaluate_model_quality.py --test_csv juri_test_bank.csv --chosen_threshold 65
python create_pseudo_train_from_hard_examples.py
python train_xlmroberta_classifier.py --train_path pseudo_train_v3.parquet --batch_size 8 --epochs 1 --freeze_first_epoch
python evaluate_model_quality.py --test_csv juri_test_bank.csv --chosen_threshold 65
streamlit run app.py
```

GPU belleği yetmezse batch_size 4 kullan.
