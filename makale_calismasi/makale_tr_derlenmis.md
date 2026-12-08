

## Özet

**Amaç.** Alt ekstremite IMU sinyallerinden lokomosyon modu (düz zemin, rampa çıkış/iniş, merdiven çıkış/iniş) ve mod geçişlerinin tanınması, aktif protezler ve dış iskeletler için temel bir sorundur. Bu çalışma, Camargo veri seti üzerinde kurulan segment-duyarlı (RA/RD/SA/SD) ve geçiş-duyarlı bir ölçüt hattının ara sonuçlarını raporlar; amacı bir model sıralaması vermekten çok, bildirilen performansın hangi yöntemsel seçimlere (bölme protokolü, zaman referansı, son-işleme) bağlı olduğunu ölçmektir.

**Yöntem.** 22 denekli veride 18 kanallı (ayak, baldır, uyluk; ivme ve jiroskop) 200 Hz sinyaller, beş model (Random Forest, LSTM, CNN-LSTM, TCN, WaveNet-lite) ile iki başlı çok görevli yapıda (5 sınıflı ana görev, 10 sınıflı geçiş görevi) eğitildi. Ham sonuç dosyalarından 120 eğitim yeniden değerlendirildi: 60 koşuluk çekirdek matris (2 split × 6 veri kümesi × 5 model) ve 60 koşuluk zaman referansı ablasyonu (3 split × 5 model × 4 mod). Ek olarak 22 denek için kanal istatistikleri ve oturum tarihleri incelendi.

**Bulgular.** (i) Aynı dört test deneğini koruyan 14-4-4 ve 16-2-4 protokolleri arasında, yalnızca iki ek eğitim deneğiyle ana görev makro-F1 0,547'den 0,766'ya, geçiş makro-F1 0,308'den 0,529'a yükseldi (30 eşli koşunun 30'unda, dört test deneğinin dördünde artış). Bu büyüklükte bir sıçrama veri miktarıyla açıklanamayacak kadar büyüktür; denekler kayıt tarihine göre sistematik biçimde kaymaktadır ve 16-2-4'te eğitime geçen AB21, 2019 oturumuyla test deneklerinin zamansal komşusudur. (ii) Random Forest ana görevde en iyi (ortalama sıra 1,08), derin modeller geçiş görevinde en iyi; onset F1'inde modeller ayrışmadı (Friedman p = 0,71). (iii) Pencere ve yerçekimi kolu etkilerinin işareti protokole göre değişti. (iv) Tek ortak mod olarak seçilen `start`, yalnızca son-işlemli onset F1'inde üstündü (+0,094); ham onset F1'inde (−0,038) ve geçiş F1'inde (−0,029) geride kaldı.

**Sonuç.** Çalışma tamamlanmamıştır: ana-görev-yalnız kontrolü, çok tohumlu tekrar, öğrenme eğrisi ve LOSO henüz yapılmamıştır. Mevcut sonuçlar, "daha fazla denek" etkisinin denek kimliğinden ayrıştırılması gerektiğini, mod seçiminin ham metrikle de doğrulanması gerektiğini ve model karşılaştırmalarında tek tohumun yetersiz olduğunu göstermektedir.

**Anahtar kelimeler:** lokomosyon tanıma; IMU; geçiş tanıma; denekten bağımsız değerlendirme; dağılım kayması; ölçüt tasarımı

## 1 Giriş

Aktif alt ekstremite protezleri ve dış iskeletler, kullanıcının niyetini (düz zemin, rampa, merdiven ve aralarındaki geçişler) kontrol döngüsüne yetecek hızda ve güvenilirlikte tanımak zorundadır; yanlış bir geçiş tahmini düşme riskine yol açabilir [1]. Giyilebilir IMU sensörleri bu amaç için yaygın kullanılır; örneğin LSTM ağlarının denekten bağımsız genellemesi [1] ve frekans alanı verisiyle konvolüsyonel-tekrarlayan ağlarla mod, geçiş ve yürüyüş evresi sınıflandırması [2] incelenmiştir. Buna karşın bildirilen performanslar, veri semantiği, değerlendirme protokolü ve normalizasyon gibi seçimler farklı olduğu için doğrudan karşılaştırılamaz.

Bu sorun yalnızca bu alana özgü değildir. Bağımlı verilerde, eğitim ve test örneklerinin aynı bireyden ya da yakın zamandan gelmesi performansı sistematik olarak şişirir [3, 4]; makine öğrenmesine dayalı birçok bilim alanında veri sızıntısı belgelenmiştir [5]; az sayıda bağımsız birim olduğunda çapraz doğrulama hata çubukları geniştir [6]. Lokomosyon tanımada özellikle denek sayısı küçüktür ve test denekleri genellikle birkaç kişiden oluşur. Flanagan ve ark., rastgele %20 doğrulama kümesinin denekten bağımsız performansı olduğundan yüksek gösterdiğini ve bu farkın kullanılan çalışmalarda %10–16 mertebesinde bildirildiğini aktarır [1].

Bu rapor, Camargo veri seti [7] üzerinde kurulan bir benchmark hattının ara sonuçlarını sunar. Hattın tasarım hedefi, ham `ramp` ve `stair` kayıtlarını yön ayrıştırılmış segmentlere (RA/RD/SA/SD) bölmek, normalizasyonu yalnızca eğitim deneklerinden hesaplamak ve ana görevi (5 sınıf) geçiş görevi (10 sınıf) ile birlikte öğrenmektir. Çalışmanın sorusu bir model yarışması değildir:

- **S1.** Bölme protokolü (eğitim denek sayısı ve hangi deneklerin eğitimde olduğu) bildirilen performansı ne kadar ve neden değiştiriyor?
- **S2.** Modeller üç hedef (ana görev, geçiş sınıflandırması, onset zamanlaması) boyunca nasıl ayrışıyor ve bu ayrışma istatistiksel olarak güvenilir mi?
- **S3.** Pencere uzunluğu ve yerçekimi bastırma etkileri protokolden bağımsız mı?
- **S4.** Geçiş etiketinin zaman referansı (`center`, `start`, `buffered-center`, `shifted`) ve onset son-işlemi sonuçları nasıl etkiliyor?

**Bu çalışma tamamlanmamıştır.** Ana-görev-yalnız kontrolü (transition supervision'ın katkısı), çok tohumlu tekrar, öğrenme eğrisi, adım (stride) ablasyonu ve LOSO henüz koşulmamıştır (Bölüm 6). Rapor, mevcut kanıtın ne söylediğini ve neyi söyleyemediğini ayırmak için yazılmıştır.

## 2 Veri ve hat

### 2.1 Veri

Veri, Camargo ve ark.'nın yayımladığı alt ekstremite biyomekaniği veri setidir [7]; burada 22 deneğe (AB06–AB30) ait IMU kayıtları kullanılmıştır. Kullanılan temiz veri katmanı 5.302 dosyadan oluşur (denek başına yaklaşık 226–257 dosya, toplam yaklaşık 5,97 milyon örnek; Tablo S1). Kayıt oturumları Ekim 2018 – Mart 2019 arasındadır. Yalnızca alt ekstremite (ayak, baldır, uyluk) IMU'ları (her biri üç eksen ivme ve üç eksen jiroskop; toplam 18 kanal) ve 200 Hz örnekleme kullanılmıştır.

### 2.2 Segment-duyarlı etiketleme ve sinyal kolları

`ramp` ve `stair` kayıtları etiket bloklarına göre yön ayrıştırılmış segmentlere (`ramp_asc`, `ramp_desc`, `stair_asc`, `stair_desc`) bölünmüştür; böylece çıkış ve iniş blokları tek uzun aktivite akışı gibi pencerelenmez. Ana görev beş sınıflıdır (LG, RA, RD, SA, SD); geçiş görevi on gerçek geçiş sınıfı ve bir arka plan sınıfı içerir. İki sinyal kolu üretilmiştir: `gravity` (temizlenmiş sinyal) ve `nogravity` (ivme kanallarında yerçekimini yaklaşık bastıran yüksek geçiren filtre; hat raporuna göre nedensel ileri süzgeç, `causal_forward`).

### 2.3 Normalizasyon ve pencereleme

Standart ölçekleme yalnızca ilgili split'in eğitim deneklerinden hesaplanmıştır (`fixed__fixed`, `fixed__fixed_16_2_4`, `fixed__fixed_18_2_2`). Pencere uzunlukları 64, 96 ve 128 örnek (320, 480 ve 640 ms), adım 10 örnektir (%89,6'ya varan pencere örtüşmesi). Etiketler eğitim ve test pencereleri aynı kayıttan gelmeyecek biçimde denek düzeyinde ayrılmıştır; yine de komşu pencerelerin yüksek korelasyonu etkin örneklem büyüklüğünü ham pencere sayısından çok daha küçük kılar.

### 2.4 Modeller

Beş model aynı iki başlı çok görevli yapıda eğitilmiştir: Random Forest (200 ağaç, 1.728 düzleştirilmiş özellik, ana ve geçiş için ayrı sınıflandırıcı; yaklaşık 23–30 milyon düğüm), LSTM, CNN-LSTM, TCN ve WaveNet-lite (hepsi yaklaşık 5.400–5.900 parametre). Derin modeller `lambda_trans = 0,25`, ana görevde dengeli sınıf ağırlığı, geçiş görevinde ters-frekans ağırlığı ve odak kaybı (γ = 2) ile eğitilmiş; kontrol noktası, denek-ortalama ana F1'inin standart sapma cezalı skoruna geçiş F1 eklenerek seçilmiştir. Tüm koşular tek tohumla (42) yapılmıştır.

### 2.5 Bölme protokolleri

Üç sabit split kullanılmıştır (Tablo 1). 16-2-4, 14-4-4 ile **aynı dört test deneğini** korur ve yalnızca AB20 ile AB21'i doğrulamadan eğitime taşır; 18-2-2 ise AB25 ve AB27'yi de eğitime alır ve yalnızca AB28 ile AB30 üzerinde test eder. Dolayısıyla 18-2-2 sonuçları 14-4-4 ile aynı test zorluğunu temsil etmez.

**Tablo 1.** Fixed split protokolleri.

| Split | Eğitim | Doğrulama | Test |
|---|---|---|---|
| 14-4-4 | AB06–AB19 (14) | AB20, AB21, AB23, AB24 | AB25, AB27, AB28, AB30 |
| 16-2-4 | AB06–AB21 (16) | AB23, AB24 | AB25, AB27, AB28, AB30 |
| 18-2-2 | AB06–AB21, AB25, AB27 (18) | AB23, AB24 | AB28, AB30 |

### 2.6 Deney envanteri

Bu raporda iki koşu kümesi kullanıldı. **Çekirdek matris** (`seg_mt_fixed_start_0306`): 2 split (14-4-4, 16-2-4) × 2 kol × 3 pencere × 5 model = 60 koşu, geçiş etiketi `start`. **Zaman referansı ablasyonu** (kanonik arşiv `referance_60_split`): 3 split × 5 model × 4 mod (`center`, `start`, `buffered-center`, `shifted`) = 60 koşu, yalnızca `nogravity_w96`. İki küme de ham `results.json` ve `artifacts.json` dosyalarından yeniden okundu; her koşuda eğitim/doğrulama/test deneklerinin ayrık olduğu ve normalizasyon etiketinin split ile uyuştuğu (14-4-4 ablasyon koşularında etiket boş, varsayılan scaler AB06–AB19 olduğundan eşdeğer) kontrol edildi.

### 2.7 Ölçütler ve istatistik

Ana ve geçiş görevleri için makro-F1 (geçiş F1'i yalnızca gerçek geçiş pencerelerinde, test pencerelerinin yaklaşık %36,6'sı), Cohen kappa ve MCC; onset için ±100 ms toleransla olay düzeyi F1 (hem ham hem son-işlemli; `min_run_length = 2`, `merge_gap = 1`) ve eşleşen olaylar için zamanlama MAE'si; kalibrasyon için ECE (sıcaklık ölçekleme öncesi/sonrası). Karşılaştırmalar **eşlidir**: aynı (veri kümesi, model) ya da (split, model) birimi iki koşulda ölçülür, fark hesaplanır, %95 aralık 10.000 bootstrap ile, p değeri Wilcoxon işaretli sıra testiyle verilir. Model sıralaması için Friedman testi kullanıldı. **Önemli sınır:** bu birimler bağımsız denekler ya da bağımsız tohumlar değildir; hepsi aynı dört test deneğini ve tek tohumu paylaşır. Dolayısıyla aralıklar "yapılandırma ızgarası boyunca tutarlılığı" gösterir; yeni denek ya da yeni tohum belirsizliğini kapsamaz.

### 2.8 Bağımsız yeniden hesap ve denek kayması analizi

Tüm tablolar, proje içindeki raporlardan alınmak yerine ham `results.json` dosyalarından yeniden hesaplandı; 0406 raporundaki split ortalamaları (ana F1 0,547/0,766; geçiş F1 0,308/0,529; onset F1@100 0,176/0,327) aynen yeniden üretildi. Denek kayması için 5.302 temiz CSV dosyasından denek × aktivite ailesi başına her kanalın ortalama ve standart sapması hesaplandı; 22 denekli özellik matrisi (standartlaştırılmış) üzerinde temel bileşen analizi ve denekler arası Öklid mesafeleri çıkarıldı, kayıt tarihleri oturum klasör adlarından alındı.

## 3 Bulgular

### 3.1 Protokol sertliği performansı belirliyor

14-4-4'ten 16-2-4'e geçildiğinde, aynı dört test deneği korunduğu halde, tüm ölçütler belirgin biçimde arttı (Tablo 2, Şekil 1B). Ana görev makro-F1 0,547'den 0,766'ya (+0,219; %95 aralık 0,200–0,239), geçiş makro-F1 0,308'den 0,529'a (+0,221) ve onset F1@100 0,176'dan 0,327'ye (+0,151) çıktı; 30 eşli (veri kümesi, model) çiftinin 30'unda ve her ölçütte artış vardı. Onset zamanlama MAE'si değişmedi (+0,07 ms; aralık −1,74–1,78 ms): kazanç zamanlama hassasiyetinden değil, olayların doğru yakalanma oranından geliyor.

**Tablo 2.** Çekirdek matris: split ortalamaları ve eşli fark (60 koşu; 30 çift).

| Ölçüt | 14-4-4 | 16-2-4 | Fark [%95 aralık] | Pozitif / n |
|---|---|---|---|---|
| Ana görev makro-F1 | 0,547 | 0,766 | +0,219 [0,200; 0,239] | 30/30 |
| Geçiş makro-F1 | 0,308 | 0,529 | +0,221 [0,193; 0,248] | 30/30 |
| Onset F1@100 (son-işlemli) | 0,176 | 0,327 | +0,151 [0,128; 0,174] | 30/30 |
| Onset F1@100 (ham) | 0,122 | 0,257 | +0,134 [0,118; 0,151] | 30/30 |
| Onset MAE (ms) | 7,642 | 7,713 | +0,072 [-1,742; 1,778] | 18/30 |
| Ana görev kappa | 0,451 | 0,701 | +0,250 [0,229; 0,272] | 30/30 |

Aynı karşılaştırma denek düzeyinde yapıldığında artış dört deneğin dördünde ve (denek başına) 30 çiftin 30'unda görüldü (Tablo 3). Ablasyon kümesinde (20 eşli koşu) üç protokol bir arada okunabilir (Şekil 1A): AB28'de ana F1 14-4-4'te 0,447, 16-2-4'te 0,738, 18-2-2'de 0,869; AB30'da 0,489, 0,744 ve 0,826. 16-2-4'ten 18-2-2'ye, yani AB25 ve AB27'nin eğitime katılmasıyla, AB28'de ek +0,131 (aralık 0,120–0,142), AB30'da +0,082 (0,066–0,097) kazanç oldu.

**Tablo 3.** Çekirdek matris: denek başına ana görev makro-F1 (30 eşli çiftin ortalaması).

| Denek | Kayıt tarihi | 14-4-4 | 16-2-4 | Fark | Pozitif / n |
|---|---|---|---|---|---|
| AB25 | 2019-01-20 | 0,679 | 0,852 | +0,173 | 30/30 |
| AB27 | 2019-02-24 | 0,527 | 0,770 | +0,243 | 30/30 |
| AB28 | 2019-03-02 | 0,463 | 0,717 | +0,254 | 30/30 |
| AB30 | 2019-03-09 | 0,502 | 0,720 | +0,218 | 30/30 |

Bu sıçramanın büyüklüğü dikkat çekicidir: iki ek eğitim deneği (14 → 16) ve doğrulama kümesinin dörtten ikiye inmesi, test deneklerinin F1'ini 0,17–0,25 puan artırdı. Aşağıda bunun neden "daha fazla veri" ile açıklanamayacağını denek kayması analiziyle inceliyoruz.

<figure><img src="figs/sek1_protokol_merdiveni.png" alt="Şekil 1" loading="lazy"><figcaption><strong>Şekil 1.</strong> Protokol sertliği. (A) Aynı denek farklı protokollerde (zaman referansı ablasyonu, 20 koşu ortalaması; AB25 ve AB27 18-2-2'de eğitime geçtiği için gösterilmez). (B) Çekirdek matriste modellere göre 14-4-4 ve 16-2-4 (6 veri kümesi ortalaması).</figcaption></figure>

### 3.2 Denekler kayıt tarihine göre kayıyor

Oturum klasörlerinden alınan kayıt tarihleri, denek numarasıyla büyük ölçüde sıralıdır ancak tam değildir: AB06–AB20 ve AB23–AB24 Ekim–Aralık 2018'de, AB21 ise 27 Ocak 2019'da kaydedilmiştir; dört test deneği 20 Ocak – 9 Mart 2019 arasındadır (AB25: 20.01; AB27: 24.02; AB28: 02.03; AB30: 09.03). Denek × kanal-standart-sapma uzayında (54 özellik: 3 sensör × 6 kanal × 3 aktivite ailesi; her biri denek-içi standart sapma) ilk iki bileşen değişkenliğin %48,8 ve %14,7'sini açıklar; PC2, kayıt tarihiyle −0,61 Spearman korelasyonu gösterir (n = 22). En güçlü tek kanal ilişkisi uyluk ivme-Z standart sapmasıdır (düz zeminde ρ = 0,69; ham p ≈ 0,0003, 54 özellik için Bonferroni ile ≈ 0,019; Şekil 2B); uyluk jiroskop-Y ve diğer uyluk kanalları da benzer yönde kayar. Bu, sensör yerleşimi, bağlama ya da oturum koşullarındaki zamansal bir değişimle uyumludur; ancak bu çalışmada sebep ayrıştırılmamıştır.

AB21 bu bağlamda özeldir: PC2'de test deneklerine (AB25, AB27, AB28, AB30) yakın bir konumda yer alır ve 16-2-4'te eğitime girdiğinde AB28 ve AB30'un eğitim kümesindeki **en yakın komşusu** haline gelir (AB28 için mesafe 8,06 → 7,70, AB30 için 8,44 → 6,58; Şekil 2A). Ancak AB25 ve AB27'nin en yakın eğitim komşusu 16-2-4'te değişmez (sırasıyla AB16 ve AB11) ve bu iki denekte de artış büyüktür (+0,17 ve +0,24). Dolayısıyla "AB21 yakınlığı" tek başına gözlenen sıçramayı açıklamaz; en fazla kısmi bir açıklamadır. Sınıf bileşimi de açıklayıcı değildir: test deneklerinde sınıf payları eğitim deneklerinden pratikte farksızdır (LG %22,1 / %21,0; RA %26,5 / %26,5; SA %12,9 / %13,3).

**Bu bulgunun ne olduğu:** kayıt tarihi ile sensör istatistikleri arasında doğrulanmış (çoklu karşılaştırma sonrası da anlamlı) bir ilişki ve AB21'in test kohortuna benzerliği. **Ne olmadığı:** 14 → 16 sıçramasının nedeninin kanıtı. Bu nedeni ayırmak için öğrenme eğrisi (eğitim denek sayısı ve sırası değiştirilerek) ve AB21 çıkarma/ekleme deneyleri gerekir (Bölüm 6).

<figure><img src="figs/sek6_denek_kaymasi.png" alt="Şekil 2" loading="lazy"><figcaption><strong>Şekil 2.</strong> Denekler arası kayma. (A) 22 deneğin kanal-standart-sapma özelliklerinin temel bileşen uzayı; renkler split rolünü gösterir. (B) Uyluk ivme-Z standart sapması (düz zemin) ile kayıt tarihi. Test denekleri ve AB21, 2019 oturumlarındadır.</figcaption></figure>

### 3.3 Modeller hedefe göre ayrışıyor; onset'te ayrışmıyor

Çekirdek matriste (12 blok = 2 split × 6 veri kümesi) Friedman testi ana görev (χ² = 36,5; p = 2,2·10⁻⁷) ve geçiş görevi (χ² = 32,5; p = 1,5·10⁻⁶) için modeller arasında ayrışma gösterdi; **onset F1@100 için göstermedi** (χ² = 2,13; p = 0,71) (Tablo 4). Random Forest ana görevde tutarlı biçimde en iyiydi (ortalama sıra 1,08; yaklaşık 23–30 milyon düğümle) ancak geçiş görevinde son sıradaydı (4,92); CNN-LSTM ve TCN geçiş görevinde öndeydi (1,75 ve 1,83) ve aralarında ayrım yoktu. LSTM ve WaveNet-lite her iki hedefte de geride kaldı.

**Tablo 4.** Çekirdek matris: model ortalamaları ve Friedman ortalama sıraları (küçük = iyi).

| Model | Ana F1 (ort.) | Sıra | Geçiş F1 (ort.) | Sıra | Onset F1@100 (ort.) | Sıra |
|---|---|---|---|---|---|---|
| Random Forest | 0,721 | 1,08 | 0,256 | 4,92 | 0,189 | 3,17 |
| CNN-LSTM | 0,666 | 2,42 | 0,480 | 1,75 | 0,281 | 2,75 |
| TCN | 0,665 | 2,83 | 0,472 | 1,83 | 0,278 | 2,58 |
| LSTM | 0,618 | 4,25 | 0,444 | 3,08 | 0,257 | 3,08 |
| WaveNet-lite | 0,614 | 4,42 | 0,440 | 3,42 | 0,251 | 3,42 |
| Friedman (12 blok) | | χ²=36,5, p=2.2·10⁻7 | | χ²=32,5, p=1.5·10⁻6 | | χ²=2,13, p=0,71 |

Derin model koşuları arasında ana ve geçiş F1 pozitif ilişkilidir (Spearman ρ = 0,56 ve 0,60; n = 24 / split), oysa 16-2-4'te geçiş F1 ile onset F1 negatif ilişkilidir (ρ = −0,53); 14-4-4'te bu ilişki zayıf (−0,15). Yani geçiş penceresini doğru sınıflandıran konfigürasyonlar, onset olayını en iyi yakalayanlar değildir (Şekil 3). Bu, "geçiş" için tek bir ölçütün yeterli olmadığını destekler.

<figure><img src="figs/sek2_gorev_odunlesimi.png" alt="Şekil 3" loading="lazy"><figcaption><strong>Şekil 3.</strong> Görevler arası ilişki (çekirdek matris, 60 koşu; renk model, işaret split). Random Forest ana görevde yüksek, geçişte ve onsette düşük kalır.</figcaption></figure>

### 3.4 Pencere ve yerçekimi kolu etkileri protokole bağlı

Eşli farklar (Şekil 4, Tablo 5) iki protokol arasında yön ve büyüklük değiştirir. Örneğin w128 − w64 ana F1 farkı 16-2-4'te +0,079 (0,067–0,091) iken 14-4-4'te +0,005 (−0,029–0,039) olarak belirsizdir. `nogravity − gravity` geçiş F1 farkı 16-2-4'te +0,135 (0,084–0,194), 14-4-4'te +0,052 (0,010–0,095); ana F1'de ise 14-4-4'te −0,035 (−0,058 – −0,009), 16-2-4'te −0,006 (−0,020–0,011). Onset F1'inde `nogravity` iki protokolde de negatif eğilimlidir (−0,065 ve −0,060) fakat 16-2-4'te aralık sıfırı kapsar. Bu nedenle "nogravity geçişte, gravity ana görevde ve onset'te daha iyi" gibi görev-bağımlı bir özet olası bir okumadır; ancak etki büyüklüğü split'e bağlı olduğundan genel bir kural olarak sunulmamalıdır.

**Tablo 5.** Eşli farklar (ortalama [%95 bootstrap aralığı]; birimler: model × kol ya da model × pencere).

| Karşılaştırma | Split | Ana F1 | Geçiş F1 | Onset F1@100 |
|---|---|---|---|---|
| nogravity − gravity | 14-4-4 | -0,035 [-0,058; -0,009] * | +0,052 [0,010; 0,095] * | -0,065 [-0,115; -0,009] * |
| nogravity − gravity | 16-2-4 | -0,006 [-0,020; 0,011] | +0,135 [0,084; 0,194] * | -0,059 [-0,144; 0,037] |
| w96 − w64 | 14-4-4 | +0,033 [0,013; 0,052] * | -0,006 [-0,018; 0,005] | -0,003 [-0,038; 0,032] |
| w96 − w64 | 16-2-4 | +0,045 [0,031; 0,059] * | +0,045 [0,032; 0,059] * | +0,023 [-0,012; 0,064] |
| w128 − w64 | 14-4-4 | +0,005 [-0,029; 0,039] | -0,018 [-0,046; 0,010] | +0,040 [0,005; 0,080] * |
| w128 − w64 | 16-2-4 | +0,079 [0,067; 0,091] * | +0,063 [0,033; 0,089] * | +0,030 [-0,009; 0,070] |
| w128 − w96 | 14-4-4 | -0,028 [-0,062; 0,005] | -0,012 [-0,035; 0,011] | +0,042 [0,028; 0,058] * |
| w128 − w96 | 16-2-4 | +0,034 [0,015; 0,054] * | +0,019 [-0,015; 0,046] | +0,007 [-0,030; 0,051] |

\* aralık sıfırı kapsamıyor. n = 15 (kol) ya da 10 (pencere) birim; birimler bağımsız denek/tohum değildir.

<figure><img src="figs/sek3_branch_pencere.png" alt="Şekil 4" loading="lazy"><figcaption><strong>Şekil 4.</strong> Pencere uzunluğu ve yerçekimi kolu etkileri: eşli farklar, %95 bootstrap aralıkları. Etkinin işareti ve büyüklüğü split'e göre değişir.</figcaption></figure>

### 3.5 Zaman referansı: `start` yalnızca son-işlemli onset'te kazandırıyor

Ablasyon kümesinde (3 split × 5 model = 15 eşli birim) `center`'a göre `start` modu son-işlemli onset F1@100'ü +0,094 (0,052–0,135; p = 0,003; 12/15 birimde artış) yükseltti (yalnız derin modeller: +0,124; 12/12). Buna karşılık **ham** (son-işlemsiz) onset F1'i −0,038 (−0,064 – −0,013; p = 0,018) ve geçiş makro-F1'i −0,029 (−0,043 – −0,016; p = 0,001; 13/15 birimde azalma) düştü; ana görev F1 değişmedi (+0,009; aralık −0,004–0,023). `buffered-center` ve `shifted` hiçbir ölçütte `center`'dan ayrışmadı (Tablo 6, Şekil 5).

**Tablo 6.** Zaman referansı modunun `center`'a göre eşli etkisi (15 birim; fark [%95 aralık]).

| Mod − center | Ana F1 | Geçiş F1 | Onset F1@100 (son-işlemli) | Onset F1@100 (ham) | Onset MAE (ms) |
|---|---|---|---|---|---|
| start | +0,009 [-0,004; 0,023] | -0,029 [-0,043; -0,016] * | +0,094 [0,052; 0,135] * | -0,038 [-0,064; -0,013] * | -1,17 [-3,77; 1,17] |
| buffered-center | -0,000 [-0,014; 0,013] | -0,001 [-0,015; 0,013] | +0,004 [-0,019; 0,025] | -0,011 [-0,040; 0,014] | -0,40 [-3,40; 2,71] |
| shifted | +0,006 [-0,005; 0,019] | +0,009 [-0,006; 0,026] | -0,012 [-0,033; 0,009] | -0,015 [-0,033; 0,005] | +1,84 [-0,73; 4,49] |

\* aralık sıfırı kapsamıyor. n = 15 (3 split × 5 model).

Bu bulgu, iç belgelerde "onset öncelikli tek ortak mod olarak `start`" kararının dayanağını daraltır: karar, son-işlemli onset F1'ine dayanıyor ve ham onset metriğiyle doğrulanmıyor. Son-işlemenin kendisi de önemlidir: çekirdek matriste son-işlem onset F1'ini ortalama +0,062 (0,039–0,084; p < 10⁻⁴) artırır ve ortalama tahmin edilen olay sayısını 2.033'ten 1.455'e düşürür (gerçek olay sayısı 1.917; Şekil 6). `start`'ın son-işlem kazancı `center`'a göre ortalama +0,132 daha büyüktür (0,094 − (−0,038)). Yani `start`'ın avantajı, modelin ham çıktısındaki parçalı/titrek tahminlerin son-işlemle toplanmasıyla ortaya çıkıyor gibidir; bu, deploy edilecek bir denetleyicide aynı son-işlemin kullanılıp kullanılmayacağına bağlı bir sonuçtur.

<figure><img src="figs/sek4_zaman_referansi.png" alt="Şekil 5" loading="lazy"><figcaption><strong>Şekil 5.</strong> Geçiş etiketi zaman referansı moduna göre split ortalamaları (zaman referansı ablasyonu, 5 model).</figcaption></figure>

### 3.6 Gürültü tabanı, MAE ve kalibrasyon

**Gürültü tabanı.** Ablasyon kümesinde Random Forest'ın ana görev F1'i dört mod boyunca birebir aynıdır (aralık 0,000); bu beklenen bir sağlama sonucudur (ana etiket değişmez, RF'te ağaç tohumu sabittir). Derin modellerde ise ana görev F1'i, yalnızca geçiş etiketi referansı ve eğitim rastgeleliği değiştiği için bile modlar arasında ortalama 0,044 (en çok 0,081) aralıkta oynar (ortalama standart sapma 0,020). Bu, tek tohumlu bir koşuda ana F1 için yaklaşık 0,02–0,05 puanın altındaki farkların yorumlanmaması gerektiğine dair ampirik bir uyarıdır. Çekirdek matristeki model farkları (0,05–0,10) bunun üzerindedir; fakat WaveNet ile LSTM gibi yakın modeller arasındaki farklar değildir.

**Onset MAE.** Zamanlama MAE'si yalnızca eşleşen olaylar üzerinden hesaplanır ve onset F1 ile ilişkisi zayıftır (ρ = −0,10); çok az olay eşleştiğinde MAE sıfıra yaklaşabilir (ablasyon tablolarında 0,00 ms MAE ile %2–4 onset F1 koşuları vardır). MAE bu nedenle TP sayısıyla birlikte okunmalıdır.

**Kalibrasyon.** Derin modellerde (çekirdek, 48 koşu) sıcaklık ölçekleme ana görev ECE'sini ortalama 0,217'den 0,138'e, geçiş görevi ECE'sini 0,457'den 0,145'e düşürdü; ana görev kalibrasyonu da kabul edilebilir düzeyin altındadır. Random Forest için ölçekleme uygulanmamıştır.

**Sınır yakınlığı.** Ana görev F1'i, geçiş sınırına yakın pencerelerde uzak pencerelere göre ortalama 0,07–0,08 puan düşüktür (14-4-4: 0,076; 16-2-4: 0,068); fark RF ve WaveNet-lite'ta en büyük (0,087 ve 0,082), TCN'de en küçüktür (0,060).

## 4 Tartışma

<figure><img src="figs/sek5_onset_sonisleme.png" alt="Şekil 6" loading="lazy"><figcaption><strong>Şekil 6.</strong> Onset son-işleminin etkisi (çekirdek matris). (A) Model başına ham ve son-işlemli onset F1@100. (B) Son-işlem tahmin edilen olay sayısını azaltır.</figcaption></figure>

### 4.1 Rapor edilen performans neyi ölçüyor?

Aynı veride ve aynı dört test deneğinde, yalnızca eğitim kümesi değiştirilerek ana görev F1 0,55 ile 0,77 arasında; 18-2-2 ile 0,85 civarına kadar oynuyor. Bir model ya da bir pencere seçimi hiçbir zaman bu büyüklükte fark yaratmıyor (çekirdek matriste model ortalamaları 0,61–0,72, pencere farkları ≤ 0,08). Dolayısıyla bu alanda tek bir fixed-split sonucu, modelden çok split'in bir ölçüsüdür; iki makalenin sayıları, split'leri aynı değilse karşılaştırılamaz. Bu, benzer veri setlerinde rastgele ve denekten bağımsız bölme arasındaki farkı bildiren ve kayıt-bazlı değerlendirmeyi eleştiren literatürle uyumludur [1, 4], ancak bizim bulgumuz farklı bir şeydir: burada ikisi de denekten bağımsızdır; fark, hangi deneklerin eğitimde bulunduğuyla ilgilidir.

### 4.2 Denek kayması: açıklayıcı bir hipotez, kanıtlanmış bir neden değil

Kayıt tarihine göre sistematik kayma (özellikle uyluk kanallarında) ve test kohortuna zamansal olarak yakın AB21'in eğitime geçmesi, sıçramanın bir kısmının "kohort/oturum benzerliği" olabileceğini düşündürür. Alternatifler: (a) doğrulama kümesinin dörtten ikiye inmesiyle kontrol noktası seçiminin değişmesi; (b) scaler istatistiklerinin değişmesi; (c) AB20 ve AB21'in bireysel olarak bilgilendirici olması (AB20, AB19 ile aynı gün kaydedilmiştir ve PC uzayında eğitim kümesinin içindedir). Elimizdeki veriyle bunlar ayrıştırılamaz. Ayrıca AB25 ve AB27 için en yakın komşu değişmediği halde artış büyüktür; bu, yalnızca yakınlık hipotezini zayıflatır.

### 4.3 Model seçimi hedefe bağlı

Ana görevde Random Forest en iyidir, ancak binlerce kat daha fazla parametre ve düğüm kullanır, geçiş görevinde son sıradadır ve onset'te ayrışmaz. CNN-LSTM ve TCN, derin modeller arasında en dengelidir. Onset'te model ayrışmasının olmaması (p = 0,71), 12 blokla ve tek tohumla, "model farkı yok" anlamına gelmez; yalnızca bu tasarımın onset'te model ayrımı için gücü yetersiz olabileceğini söyler.

### 4.4 Mod seçimi ve son-işleme

`start`'ın üstünlüğü, ham metrikte ve geçiş F1'inde bulunmuyor. Bir kontrol uygulamasında onset yakalamak istiyorsak son-işleme ile birlikte `start`; geçiş sınıfı tanıma istiyorsak `center`/`shifted` benzer ya da daha iyidir. İç belgelerdeki "tek ortak mod" kararı deney tasarımı sadeliği açısından savunulabilir, ancak performans iddiası olarak "hem onset hem diğer ölçütlerde en iyi" biçiminde yazılmamalıdır; iç belgelerin kendisi de bu sınırı belirtir.

### 4.5 Önceki iç değerlendirmelerden düzeltmeler

Bu raporun hazırlanışı sırasında iç belgelerde şu tutarsızlıklar belirlendi: (i) Eleştirel değerlendirme belgesi, Flanagan ve ark.'nın çalışmasını "aynı Camargo Zenodo veri seti üzerinde" yapılmış en yakın ML çalışması olarak tanımlıyor ve %84,7 doğruluk bildiriyor; oysa makalenin metni kendi topladığı (22 amputasyonu olmayan katılımcı, ayak bileği/kalça/göğüs sensörleri, altı etkinlik) ve kendi Zenodo kaydında paylaştığı bir veri setini anlatıyor; %84,7 değerini makale metninde bulamadık. Bu nedenle bu raporda Flanagan çalışması yalnızca yöntemsel bağlam olarak anılmakta, doğrudan sayısal karşılaştırma yapılmamaktadır. (ii) Veri sızıntısı denetimi (2 Haziran 2026), 45 eski koşunun 16-2-4 ve 18-2-2 split'lerinde paylaşılan scaler ile koşulduğunu bulmuş; bu rapor yalnızca split-duyarlı etiketli kanonik arşivi ve çekirdek matrisi kullanmaktadır. (iii) Eleştirel değerlendirme belgesine göre CNN-LSTM'in evrişim katmanları nedensel değildi ve düzeltilmiştir, yüksek geçiren filtre varsayılan olarak sıfır fazlıydı ve nedensel ileri süzgece çevrilmiştir (hat raporu `causal_forward` gösterir); bu iç belge ifadelerini kod düzeyinde bağımsız doğrulamadık.

## 5 Sınırlılıklar

- **Tek tohum, tek koşu.** Her yapılandırma tek bir tohumla (42) koşulmuştur; tohum varyansı ölçülmemiştir.
- **Dört test deneği.** Tüm fixed sonuçlar AB25/AB27/AB28/AB30'a koşulludur; 18-2-2 yalnızca iki denekle.
- **Bağımsız olmayan birimler.** Bootstrap ve Wilcoxon, (veri kümesi, model) çiftlerini birim alır; bunlar aynı deneklere, aynı tohuma ve çoğunlukla aynı eğitim kümesine dayanır. Aralıklar yeni denek ya da yeni tohum belirsizliğini kapsamaz; p değerleri bu nedenle iyimserdir.
- **Denek kayması analizi korelasyoneldir.** Kayıt tarihi, denek kimliği, sensör bağlama koşulları ve olası kohort etkileri birbirinden ayrıştırılmamıştır; oturum tarihleri klasör adlarından çıkarılmıştır.
- **Ana-görev-yalnız kontrol yok.** Transition supervision'ın ana göreve katkısı bilinmiyor.
- **LOSO, öğrenme eğrisi, stride ve çok tohumlu tekrar yok.**
- **Pencere örtüşmesi.** %89,6 örtüşme etkin örneklem büyüklüğünü düşürür; stride ablasyonu hazırlanmış ancak sonucu yoktur.
- **Onset eşleştirme açgözlüdür** ve son-işleme metriği etkiler (Bölüm 3.5).
- **Literatür taraması sistematik değildir.** Yalnızca proje klasöründeki iki makale ve veri seti tanıtımı okunabildi; yakın çalışmalarla sayısal karşılaştırma yapılmamıştır.

## 6 Ara sonuçlardan çıkan sonraki deneyler

1. **Öğrenme eğrisi ve denek ablasyonu:** eğitim denek sayısını (6'dan 21'e) hem sabit sırada hem rastgele sırada artır; AB21'i eğitimden çıkar/ekle; her noktada en az üç tohum. Soru: 14 → 16 sıçraması sayıdan mı, AB21 (ve kohort) kimliğinden mi?
2. **Çok tohumlu tekrar** (en az 5 tohum) ve gürültü tabanına göre yeniden değerlendirme; özellikle modeller arası farklar ve `start` etkisi.
3. **Ana-görev-yalnız kontrolü** (60 koşu): multitask'ın ana göreve katkısı.
4. **Denek-başına/kohort-duyarlı normalizasyon** ve alan-uyarlama: tarihe bağlı kaymayı hedefleyen yöntemler.
5. **LOSO** (22 fold): split-duyarlı normalizasyonla, seçilmiş bağlamda.
6. **Metrik ve mod:** onset için ham ve son-işlemli sonuçları birlikte raporla; `start` kararını ham metrikle ve geçiş F1 ile birlikte yeniden değerlendir.

## 7 Sonuç

Bu ara değerlendirmede 120 eğitimi ham sonuç dosyalarından yeniden hesapladık ve iç raporların sayılarını doğruladık. Ana bulgular: (i) bölme protokolünün performans üzerindeki etkisi, model ve pencere seçimlerinin etkisinden büyüktür; (ii) iki ek eğitim deneğinin yarattığı +0,22 F1'lik sıçrama veri miktarıyla açıklanamayacak kadar büyüktür ve denekler kayıt tarihine göre sistematik kaymaktadır; (iii) modeller hedefe göre ayrışır, onset'te ayrışmaz; (iv) mod seçimi ham metrik ve geçiş F1 ile doğrulanmamıştır. Çalışma tamamlanmadığından bunlar kesin sonuç değil, hangi deneylerin yapılması gerektiğini gösteren ara kanıttır.

## Beyanlar

**Yapay zekâ desteği.** Bu rapor büyük ölçüde bir yapay zekâ ajanı (Anthropic Claude, Claude Code üzerinden) tarafından, yazarın yönlendirmesiyle hazırlanmıştır: ham sonuç dosyalarının yeniden okunması, istatistiksel analizler, denek kayması analizi, şekiller ve metin dahil. Altyapı (hat, modeller, 120 eğitim ve iç raporlar) yazara aittir. Sayıların, kodun ve kaynakların yazar doğrulaması beklemektedir; bağımsız bir insan incelemesi yapılmamıştır.

**Veri ve kod.** Veri, Camargo ve ark.'nın yayımlanmış veri setidir [7] (lisans koşulları doğrulanmadı). Analiz betikleri `makale_calismasi/kod/` altındadır; eğitim kodu ve koşular proje klasöründedir. `<depo / arşiv bağlantısı yazar tarafından eklenecek>`.

**Çıkar çatışması, finansman, yazar katkıları.** *Yazar tarafından tamamlanacak.*


## Kaynaklar

1. Flanagan W, et al. Locomotion mode recognition with LSTM networks (22 amputasyonu olmayan katılımcı; seen/novel kullanıcı değerlendirmesi). Sensors. 2021;21(4):1264. (başlık ve yazar listesi yazar tarafından doğrulanacak)
2. Mazón Urniza D, Muñoz-Organero M, del-Ama AJ. IMU-based classification of locomotion modes, transitions, and gait phases with convolutional recurrent neural networks. Sensors. 2022;22(22):8871. doi:10.3390/s22228871 (künye proje kaynakça dosyasından alındı)
3. Roberts DR, et al. Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography. 2017;40(8):913–929. doi:10.1111/ecog.02881
4. Saeb S, et al. The need to approximate the use-case in clinical machine learning. GigaScience. 2017. doi:10.1093/gigascience/gix019
5. Kapoor S, Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. Patterns. 2023. doi:10.1016/j.patter.2023.100804
6. Varoquaux G. Cross-validation failure: small sample sizes lead to large error bars. NeuroImage. 2018;180:68–77. doi:10.1016/j.neuroimage.2017.06.061
7. Camargo J, Ramanathan A, Flanagan W, Young A. A comprehensive, open-source dataset of lower limb biomechanics in multiple conditions of stairs, ramps, and level-ground ambulation and transitions. Journal of Biomechanics. 2021;119:110320. doi:10.1016/j.jbiomech.2021.110320 (künye proje kaynakça dosyasından alındı)

## Ek materyal

**Tablo S1.** Denek başına kayıt tarihi, dosya, örnek sayısı ve sınıf payları (temiz CSV katmanı).

| Denek | Kayıt tarihi | Dosya | Örnek | LG % | RA % | RD % | SA % | SD % |
|---|---|---|---|---|---|---|---|---|
| AB06 | 2018-10-09 | 240 | 278,877 | 19,0 | 26,5 | 26,2 | 14,3 | 13,9 |
| AB07 | 2018-10-14 | 257 | 310,186 | 21,4 | 26,9 | 27,5 | 12,8 | 11,5 |
| AB08 | 2018-10-21 | 226 | 240,243 | 30,8 | 23,9 | 24,2 | 10,9 | 10,3 |
| AB09 | 2018-10-21 | 240 | 292,082 | 25,3 | 25,4 | 29,7 | 10,2 | 9,5 |
| AB10 | 2018-10-28 | 246 | 240,097 | 21,5 | 25,1 | 24,6 | 15,0 | 13,8 |
| AB11 | 2018-10-28 | 248 | 328,738 | 17,0 | 25,7 | 26,8 | 15,8 | 14,8 |
| AB12 | 2018-11-04 | 246 | 257,264 | 21,0 | 26,6 | 26,2 | 13,8 | 12,5 |
| AB13 | 2018-11-04 | 240 | 262,526 | 20,3 | 28,1 | 26,9 | 12,4 | 12,2 |
| AB14 | 2018-11-25 | 240 | 213,687 | 19,4 | 27,6 | 28,1 | 12,8 | 12,1 |
| AB15 | 2018-11-07 | 233 | 245,767 | 17,5 | 28,5 | 26,6 | 14,4 | 13,0 |
| AB16 | 2018-11-11 | 235 | 301,277 | 23,2 | 24,9 | 27,3 | 12,6 | 11,9 |
| AB17 | 2018-11-11 | 230 | 237,699 | 15,9 | 27,3 | 26,6 | 15,6 | 14,6 |
| AB18 | 2018-11-14 | 252 | 245,720 | 19,7 | 26,5 | 27,7 | 13,5 | 12,5 |
| AB19 | 2018-11-18 | 242 | 281,249 | 21,7 | 28,5 | 25,7 | 12,8 | 11,3 |
| AB20 | 2018-11-18 | 240 | 259,817 | 21,2 | 24,9 | 24,7 | 15,0 | 14,2 |
| AB21 | 2019-01-27 | 244 | 252,741 | 18,7 | 26,6 | 29,7 | 12,9 | 12,1 |
| AB23 | 2018-11-25 | 243 | 257,155 | 20,5 | 26,8 | 25,5 | 14,5 | 12,7 |
| AB24 | 2018-12-02 | 236 | 252,133 | 20,8 | 26,9 | 26,3 | 13,3 | 12,7 |
| AB25 | 2019-01-20 | 235 | 302,847 | 26,7 | 24,0 | 26,5 | 11,7 | 11,1 |
| AB27 | 2019-02-24 | 241 | 318,241 | 21,3 | 26,0 | 24,5 | 14,7 | 13,5 |
| AB28 | 2019-03-02 | 240 | 309,302 | 21,2 | 28,5 | 28,0 | 11,6 | 10,7 |
| AB30 | 2019-03-09 | 248 | 280,936 | 19,2 | 27,7 | 27,1 | 13,7 | 12,4 |
