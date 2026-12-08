# Camargo Data (RA/RD/SA/SD Benchmark Pipeline)

Bu repo, Camargo tabanlı alt ekstremite IMU verisi için **segment-aware** ve **yeniden üretilebilir** bir araştırma hattı içerir. Mevcut omurga, `RA/RD/SA/SD` semantiği ile temiz veri üretimini, branch üretimini, train-only normalizasyonu, NPZ pencerelemesini ve fixed / LOSO eğitimini destekler.

Bu dosya, yalnızca yeni makale planı için gerekli omurgayı özetler; eski ve artık çekirdek çalışmaya hizmet etmeyen açıklamalar bilinçli olarak çıkarılmıştır.

## 1. Çekirdek kapsam

- `RA/RD/SA/SD` segment-aware temizleme
- `foot + shank + thigh` kaynaklı `18` IMU kanalı
- iki signal branch:
  - `gravity`
  - `nogravity`
- üç pencere boyu:
  - `w64`
  - `w96`
  - `w128`
- üç temel değerlendirme bağlamı:
  - `14-4-4 fixed`
  - `18-2-2 fixed`
  - `LOSO`
- beş model:
  - `random_forest`
  - `lstm`
  - `cnn_lstm`
  - `tcn`
  - `wavenet`

## 2. Veri semantiği

Ham veri klasör yapısı `levelground / ramp / stair` ailesini korur. Ancak temizleme aşamasında `ramp` ve `stair` kayıtları yön ayrıştırılmış segmentlere bölünür:

- `levelground`
- `ramp_asc`
- `ramp_desc`
- `stair_asc`
- `stair_desc`

Bu segmentler, temiz CSV ve NPZ katmanında metadata olarak korunur:

- `activity_name`
- `activity_family`
- `segment_type`
- `segment_id`

## 3. Temel klasörler

- [`data/raw`](data/raw)
- [`data/clean_csv`](data/clean_csv)
- [`data/normalized_csv`](data/normalized_csv)
- [`data/npz`](data/npz)
- [`data/reports`](data/reports)
- [`runs`](runs)

## 4. Kurulum

```bash
python3 -m pip install -e .
```

Ham veriyi [`data/raw`](data/raw) altına uygun klasör yapısıyla yerleştirin veya [`scripts/setup_raw.py`](scripts/setup_raw.py) ile bağlayın.

## 5. Veri üretim hattı

Adım adım veri hattı:

```bash
python3 ./scripts/clean_and_label.py
python3 ./scripts/build_branches.py
python3 ./scripts/normalize_train_only.py
python3 ./scripts/build_npz.py
```

Tek komutla tam akış istenirse:

```bash
python3 ./scripts/run_full_pipeline.py
```

### Bu akış ne üretir?

1. [`scripts/clean_and_label.py`](scripts/clean_and_label.py)
   - segment-aware temiz CSV üretir
2. [`scripts/build_branches.py`](scripts/build_branches.py)
   - `gravity` ve `nogravity` branch’lerini üretir
3. [`scripts/normalize_train_only.py`](scripts/normalize_train_only.py)
   - train subject’lerden fit edilen `standard` scaler uygular
4. [`scripts/build_npz.py`](scripts/build_npz.py)
   - `w64 / w96 / w128` NPZ veri kümelerini üretir

## 6. Tek model eğitimi

### 14-4-4 fixed örneği

```bash
python3 ./scripts/train_one_model.py \
  --dataset nogravity_standard_w96_s10 \
  --model tcn \
  --protocol fixed \
  --fixed-split-preset 14_4_4
```

### 18-2-2 fixed örneği

```bash
python3 ./scripts/train_one_model.py \
  --dataset nogravity_standard_w96_s10 \
  --model tcn \
  --protocol fixed \
  --fixed-split-preset 18_2_2
```

### LOSO örneği

```bash
python3 ./scripts/train_one_model.py \
  --dataset nogravity_standard_w96_s10 \
  --model tcn \
  --protocol loso \
  --split-aware-normalization
```

## 7. Yeni makale planındaki benchmark yapısı

Makaledeki ana deney matrisi şu sırayla kurulacaktır.

### 7.1. Fixed benchmark — multitask

Eksensel çarpım:

- `2 branch`
- `3 window`
- `5 model`
- `2 fixed split`

Toplam:

- `2 × 3 × 5 × 2 = 60 eğitim`

### 7.2. Fixed benchmark — main-only kontrol

Aynı deney matrisi, ancak transition supervision olmadan tekrar koşulacaktır:

- `2 × 3 × 5 × 2 = 60 eğitim`

### 7.3. LOSO final benchmark

Plan:

1. Önce fixed benchmark sonuçlarından en iyi `window` seçilir.
2. Ardından en iyi `gravity / nogravity` bağlamı seçilir.
3. Sonra yalnız bu bağlam altında `5 model × 22 LOSO split` koşulur.

Toplam:

- `5 × 22 = 110 eğitim`

### 7.4. Toplam eğitim yükü

- fixed multitask: `60`
- fixed main-only: `60`
- LOSO: `110`

**Toplam: `230 eğitim`**

## 8. Makalede üretilecek ana analiz blokları

Bu çalışma için çekirdek rapor seti şunlardır:

1. `64 / 96 / 128` window karşılaştırması
2. `gravity / nogravity` karşılaştırması
3. `14-4-4 / 18-2-2 / LOSO` protokol karşılaştırması
4. `5-class main-only` vs `5-class main + 10-class transition` etkisi
5. subject-level protocol ladder analizi

### Subject-level protocol ladder

Amaç, aynı deneğin farklı protokol sertlikleri altında nasıl davrandığını göstermektir.

Örnek karşılaştırma mantığı:

- bir subject `14-4-4` testinde
- aynı subject `18-2-2` testinde
- aynı subject `LOSO` altında

Bu blok, “aynı kişi daha sert protokolde ne kadar düşüyor?” sorusuna doğrudan cevap verir.

## 9. Analiz komutu

Toplu koşular tamamlandıktan sonra:

```bash
python3 ./scripts/analyze_runs.py --with-plots
```

Çıktılar varsayılan olarak [`runs/_analysis`](runs/_analysis) altına yazılır.

## 10. Önemli yöntemsel notlar

- `fixed` koşular, önceden üretilmiş global [`data/npz`](data/npz) üstünden çalışabilir.
- `LOSO` için split-aware normalizasyon kullanılmalıdır.
- `RA/RD/SA/SD` ve coarse semantik sonuçları aynı namespace altında saklanmamalıdır.
- `main-only` ve multitask koşuları da ayrı namespace altında tutulmalıdır.
- Bu makalenin çekirdek omurgasında şu başlıklar ana çalışma dışındadır:
  - repeated-holdout
  - geniş sensör preset çalışmaları
  - personalization
  - causal vs offline ana benchmarkı

## 11. Mevcut çekirdek sweep dosyaları

- [`sweeps/seg_pilot_nogravity_w96_fixed_14_4_4.json`](sweeps/seg_pilot_nogravity_w96_fixed_14_4_4.json)
- [`sweeps/seg_pilot_nogravity_w96_fixed_18_2_2.json`](sweeps/seg_pilot_nogravity_w96_fixed_18_2_2.json)
- [`sweeps/seg_fixed_multitask_core.json`](sweeps/seg_fixed_multitask_core.json)
- [`sweeps/seg_fixed_mainonly_core.json`](sweeps/seg_fixed_mainonly_core.json)
- [`sweeps/seg_benchmark_main_loso.json`](sweeps/seg_benchmark_main_loso.json)

Bu README, yeni plan dışındaki eski açıklamaları bilinçli olarak sadeleştirilmiş biçimde bırakır ve yalnızca çekirdek makale yolunu tanımlar.
