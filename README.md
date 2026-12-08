# IMU ile Geçiş-Duyarlı Lokomosyon Tanıma

Alt ekstremite IMU sinyallerinden lokomosyon modu (düz zemin, rampa çıkış/iniş, merdiven çıkış/iniş) ve modlar arası geçiş tanıma. Camargo ve ark. (2021) açık veri seti üzerinde beş model: Random Forest, LSTM, CNN-LSTM, TCN, WaveNet-lite.

> **Durum: tamamlanmamış çalışma.** Ana-görev-yalnız kontrolü, çok tohumlu tekrar, öğrenme eğrisi, stride ablasyonu ve LOSO henüz koşulmadı. Mevcut koşular tek tohumla (42) yapıldı; sonuçlar ara sonuçtur.

## İçerik

| Klasör | Ne var |
|---|---|
| [`makale_calismasi/`](makale_calismasi) | Ara değerlendirme metni ([okunabilir sürüm](makale_calismasi/makale_tr_derlenmis.md)), analiz betikleri, şekiller, tablolar |
| [`raporlar/`](raporlar) | Süreç boyunca yazılan PDF raporlar (eski sürümlerdeki sayı ve yorumlar güncel olmayabilir) |
| [`camargo_data/`](camargo_data) | Veri hattı, eğitim kodu, testler, deney tanımları ve koşu sonuçları |
| [`on_isleme_ilk_denemeler/`](on_isleme_ilk_denemeler) | İlk veri temizleme betikleri (arşiv) |

## Veri

Veri seti ve ondan üretilen dosyalar (CSV, NPZ), model ağırlıkları bu depoda **yoktur**. Camargo veri setini kendi kaynağından indirip `camargo_data/data/raw/` altına yerleştirmek gerekir.
