# Kredi Kartı Dolandırıcılık Tespiti

**Konu 1 – Dengesiz Sınıflandırma**

**Grup TODO | SEED = 5009**

Üyeler: Ömer Kanat (TODO), Umut Ağrıman (221015040), Yunus Emre Tanriverdi (221015009), Betül TODO (TODO), Mehmet TODO (TODO)

Repo: https://github.com/0merf/TODO

> Bu dosyada **[KOD n]** yazan yerler, omer.ipynb'ye eklenecek yeni kod hücrelerinin çıktısıyla doldurulacak. **[YAPILACAK]** yazan yerler ekip kararı veya bilgi bekliyor. Teslimden önce bu satır silinecek.

---

## Özet

Kredi kartı dolandırıcılığında sahte işlemler çok nadirdir ve bir sahteciliği kaçırmanın maliyeti yanlış alarmın maliyetinden çok daha yüksektir. Bu çalışmada Kaggle'daki ULB Kredi Kartı Dolandırıcılık veri setinden 50.000 işlem örnekledik (SEED = 5009). Örneklemde sahtecilik oranı %0,184'tür (92 işlem). Bir temel çizgi (DummyClassifier) ile Karar Ağacı, Rastgele Orman, Lojistik Regresyon, Gradyan Artırma, Gaussian Naive Bayes ve Yalıtım Ormanı modellerini karşılaştırdık. Sınıf dengesizliği için SMOTE, sınıf ağırlıklandırma (class_weight) ve alt örneklemeyi denedik. Ana metrik olarak PR-AUC kullandık, model seçimini eğitim setinde 5 katlı katmanlı çapraz doğrulama ile yaptık. Rastgele Orman çapraz doğrulamada PR-AUC = **[KOD 1]** elde etti; test setinde 18 sahteciliğin 13'ünü sıfır yanlış alarmla yakaladı (kesinlik 1,00, F1 = 0,84). Maliyet tabanlı eşik seçimi, ayarlanmış Gaussian Naive Bayes için toplam maliyeti hiç işaretleme yapmamaya göre %74 azalttı. SMOTE ile class_weight'in Rastgele Orman için aynı sınıflandırma sonucunu verdiğini, doğruluğun bu veri setinde yanıltıcı olduğunu ve zaman tabanlı bölmenin bu örneklemde rastgele bölmeden daha düşük değil daha yüksek PR-AUC verdiğini gösterdik.

## 1. Giriş

Kredi kartı dolandırıcılık tespiti, finansal veri madenciliğinde kritik bir problemdir. Zorluk iki yönlüdür: (1) sahte işlemler meşru işlemlere göre son derece nadirdir ve ciddi bir sınıf dengesizliği oluşturur; (2) bir dolandırıcılığı kaçırmanın maliyeti (yanlış negatif) genellikle bir yanlış alarmın maliyetinden (yanlış pozitif) çok daha yüksektir.

Bu çalışma, Brüksel Özgür Üniversitesi (ULB) tarafından Kaggle'da yayınlanan veri setine bilgi keşfi sürecini uçtan uca uygulamaktadır. Veri seti, Eylül 2013'te iki gün boyunca gerçekleşen 284.807 işlem içerir; bunların 492'si (%0,172) sahtedir. Proje kuralına uygun olarak SEED = 5009 ile 50.000 işlem örnekledik.

Katkılarımız: (1) ölçekleme ve yeniden örneklemenin çapraz doğrulama katları içinde yapıldığı, veri sızıntısı olmayan bir model karşılaştırması; (2) maliyet tabanlı eşik seçimi; (3) denetimli modellerle denetimsiz Yalıtım Ormanının karşılaştırılması; (4) SMOTE ve class_weight yaklaşımlarının deneysel karşılaştırması.

**Araştırma Soruları:**

1. *Sınıf dengesizliği nasıl ele alınabilir; SMOTE ile class_weight="balanced" farklı sonuç verir mi?*
2. *Bu veri setinde doğruluk, PR-AUC, recall ve F1'e göre ne kadar yanıltıcıdır?*
3. *Rastgele eğitim/test bölmesi, zaman tabanlı bölmeye göre performansı olduğundan yüksek gösterir mi?*

## 2. İlgili Çalışmalar

Dal Pozzolo ve ark. [1], aynı ULB veri setinin kaynağı olan çalışmada kredi kartı dolandırıcılık tespitini uygulayıcı bakış açısıyla incelemiştir. Gerçek bir işlem akışında dengesizlik, kavram kayması ve doğrulama gecikmesi gibi sorunları tartışmış, alt örnekleme ve topluluk yöntemlerinin etkili olduğunu göstermiştir. Bizim çalışmamız daha küçük bir örneklemde SMOTE ile class_weight'i doğrudan karşılaştırmakta ve denetimsiz bir temel ekleyerek farklılaşmaktadır.

Dal Pozzolo ve ark. [2], alt örneklemenin modelin olasılık tahminlerini bozduğunu ve kalibrasyon düzeltmesi gerektiğini göstermiştir. Biz de alt örneklemenin bu veri setinde başarısız olduğunu deneysel olarak gözlemledik (Bölüm 7.2).

Chawla ve ark. [3], azınlık sınıfı örnekleri ile komşuları arasında interpolasyon yaparak sentetik örnek üreten SMOTE yöntemini önermiştir. SMOTE'u, Lemaître ve ark.'nın [7] imbalanced-learn kütüphanesindeki Pipeline yapısıyla yalnızca eğitim katlarına uyguladık; böylece sentetik örnekler doğrulama verisine sızmadı.

Breiman [4], önyükleme örnekleri ve rastgele özellik alt kümeleri üzerinde eğitilen karar ağaçlarının topluluğu olan Rastgele Ormanı önermiştir. Rastgele Orman varyansı düşürür ve özellik önem skorları sağlar. Çalışmamızda en dengeli sonucu veren model Rastgele Ormandır.

Liu ve ark. [5], anomalileri rastgele bölmelerle izole eden Yalıtım Ormanını önermiştir; anomaliler daha az bölmeyle izole edilir. Proje tanımındaki ek görev gereği Yalıtım Ormanını denetimsiz temel olarak kullandık ve denetimli modellerle karşılaştırdık.

Saito ve Rehmsmeier [6], dengesiz veri setlerinde Kesinlik-Duyarlılık (PR) eğrisinin ROC eğrisinden daha bilgilendirici olduğunu göstermiştir. Negatif sınıf çok baskın olduğunda ROC-AUC zayıf sınıflandırıcılar için bile yüksek çıkabilir. Bu nedenle PR-AUC'yi ana metrik olarak seçtik.

He ve Garcia [8], dengesiz veriden öğrenme üzerine kapsamlı bir derleme sunmuş; örnekleme, maliyet duyarlı öğrenme ve topluluk yaklaşımlarını karşılaştırmış ve en iyi yöntemin veri setine ve sınıflandırıcıya bağlı olduğunu belirtmiştir. Bu, birden fazla dengesizlik yöntemini karşılaştırmamızın gerekçesidir.

## 3. Veri Seti ve Ön İşleme

### 3.1 Veri Kaynağı

- **Kaynak:** Kaggle — Credit Card Fraud Detection (ULB Machine Learning Group)
- **URL:** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- **Lisans:** **[YAPILACAK: Kaggle sayfasındaki lisansı tarayıcıda kontrol et ve yaz]**
- **İndirilme Tarihi:** 2026-11-26
- **Orijinal Boyut:** 284.807 satır, 31 sütun, 492 sahte işlem (%0,172)

### 3.2 Değişkenler

| Değişken | Tür | Açıklama |
|---|---|---|
| Time | Sayısal (sürekli) | İlk işlemden bu yana geçen saniye |
| V1–V28 | Sayısal (sürekli) | Gizlilik için PCA ile dönüştürülmüş özellikler |
| Amount | Sayısal (sürekli) | Euro cinsinden işlem tutarı |
| Class | İkili (hedef) | 0 = meşru, 1 = sahte |

### 3.3 Örnekleme

Proje kuralı gereği (>100.000 satır) 50.000 işlem örnekledik:

```python
df = df_full.sample(n=50000, random_state=5009)
```

Örneklem: 49.908 meşru, 92 sahte (%0,184); orijinal orana (%0,172) yakındır.

### 3.4 Keşifsel Veri Analizi

![Şekil 1](figures/omer_fig01.png)

*Şekil 1 – Sınıf dağılımı.* 49.908 normal ve 92 sahte işlem vardır (yaklaşık 543:1). Her işleme "normal" diyen bir model hiç sahtecilik yakalamadan %99,82 doğruluk elde eder. Bu yüzden doğruluk yerine PR-AUC kullandık.

![Şekil 2](figures/omer_fig02.png)

*Şekil 2 – İşlem tutarı dağılımı (solda normal, sağda sahte).* Her iki sınıf da sağa çarpıktır; sahte işlemlerin büyük kısmı çok düşük tutarlıdır. Tutar tek başına iki sınıfı ayırmaz. Eğitim setindeki 74 sahteciliğin 35'inin (%47) tutarı 5 €'nun altındadır; bu, maliyet analizinde önemli bir rol oynar (Bölüm 6.7).

![Şekil 3](figures/omer_fig03.png)

*Şekil 3 – İşlem zamanı dağılımı.* İşlemler iki günlük süreye yayılmıştır; gündüz saatlerinde iki tepe, gece saatlerinde iki çukur görülür. Sahte işlemler (kırmızı) her iki güne de dağılmıştır ve belirgin bir zaman örüntüsü göstermez.

![Şekil 4](figures/omer_fig04.png)

*Şekil 4 – Özelliklerin Class ile korelasyonu.* En güçlü negatif korelasyonlar V17 (−0,33), V14 (−0,31), V12 (−0,26) ve V10 (−0,21); en güçlü pozitif korelasyonlar V11 (+0,15) ve V4 (+0,13)'tür. Amount ve Time'ın Class ile korelasyonu sıfıra yakındır.

![Şekil 5](figures/omer_fig05.png)

*Şekil 5 – Seçilen özelliklerin korelasyon matrisi.* V özellikleri birbirleriyle ilişkisizdir (PCA'nın beklenen sonucu). Amount ile V7 arasında orta düzeyde bir korelasyon (0,38) vardır.

![Şekil 6](figures/omer_fig06.png)

*Şekil 6 – En önemli altı özelliğin sınıflara göre kutu grafikleri.* Sahte işlemlerde V14, V12, V10, V17, V3 ve V7'nin medyanı belirgin şekilde negatiftir. Normal sınıfta çok sayıda aykırı değer vardır; bu nedenle aykırı değerleri silmek yerine aykırı değerlere dayanıklı RobustScaler'ı tercih ettik.

### 3.5 Ön İşleme Adımları

1. **Eksik değerler:** Yoktur (50.000 × 31 hücrenin hiçbiri boş değil); doldurma gerekmedi.
2. **Aykırı değerler:** Sahte işlemlerin kendisi aykırı değer niteliğinde olduğundan aykırı değerler silinmedi.
3. **Ölçekleme:** Time ve Amount'a RobustScaler uygulandı (medyan ve çeyrekler arası aralık kullanır, aykırı değerlere dayanıklıdır). V1–V28 PCA ile zaten ölçeklenmiş olduğundan değiştirilmedi.
4. **Eğitim/test bölmesi:** %80/20 katmanlı bölme → 40.000 eğitim (74 sahte) ve 10.000 test (18 sahte).
5. **Dengesizlik yönetimi:** SMOTE (74 → 39.926 sahte) veya class_weight="balanced". Çapraz doğrulamada her ikisi de yalnızca eğitim katına uygulanır.

### 3.6 Ön İşlemenin Sonuçlara Etkisi

Her adımın etkisini çapraz doğrulama PR-AUC'si ile ölçtük (ayrıntı ve grafik: Bölüm 6.6).

| Ayar | RF PR-AUC (ort ± std) | LR PR-AUC (ort ± std) |
|---|---|---|
| Ölçekleme yok, dengesizlik yönetimi yok | **[KOD 3]** | **[KOD 3]** |
| Yalnızca ölçekleme | **[KOD 3]** | **[KOD 3]** |
| Ölçekleme + SMOTE | **[KOD 3]** | **[KOD 3]** |
| Ölçekleme + class_weight | **[KOD 3]** | **[KOD 3]** |

**[KOD 3 sonrası yorum: ölçeklemenin RF'yi etkilemediği (ağaçlar ölçekten bağımsızdır), LR'yi ise ne kadar etkilediği; SMOTE/class_weight'in PR-AUC'yi mi yoksa yalnızca eşikteki recall'u mu değiştirdiği yazılacak.]**

## 4. Yöntemler

### 4.1 Temel Çizgi: DummyClassifier

Eğitim setindeki sınıf oranını tahmin eder (strategy="prior"). PR-AUC = 0,0019 ± 0,0001, ROC-AUC = 0,50. Her model bu değerin üzerinde olmalıdır.

### 4.2 Karar Ağacı (CART)

Özellik uzayını her düğümde Gini safsızlığını en çok azaltan bölmeyle özyinelemeli olarak böler:

Gini(t) = 1 − Σₖ pₖ²

Burada pₖ, t düğümündeki k sınıfının oranıdır. Yorumlanabilir bir modeldir ancak derinlik sınırlanmazsa aşırı öğrenir. Ders listesindeki algoritmalardandır.

### 4.3 Rastgele Orman

B adet karar ağacından oluşur; her ağaç bir önyükleme örneği üzerinde ve her bölmede rastgele seçilen özellik alt kümesiyle eğitilir [4]. Olasılık tahmini ağaçların ortalamasıdır:

p̂(x) = (1/B) Σᵦ p̂ᵦ(x)

Ağaçların ortalaması varyansı düşürür. Özellik önem skorları sağlar.

### 4.4 Lojistik Regresyon

Pozitif sınıfın log-olasılık oranını özelliklerin doğrusal bir fonksiyonu olarak modeller:

log[P(Y=1|X) / P(Y=0|X)] = β₀ + β₁x₁ + … + βₚxₚ

Parametreler olabilirlik en büyüklenerek bulunur. L1/L2 düzenlileştirme ve C parametresi aşırı öğrenmeyi kontrol eder. Doğrusal bir model olduğu için özelliklerin ölçeğine duyarlıdır.

### 4.5 Gradyan Artırma

Sığ karar ağaçlarını, kayıp fonksiyonunun negatif gradyanına sırayla uydurarak toplamsal bir model kurar:

Fₘ(x) = Fₘ₋₁(x) + η · hₘ(x)

η öğrenme oranıdır. Çok sayıda ağaç veya yüksek öğrenme oranı aşırı öğrenmeye yol açabilir.

### 4.6 Gaussian Naive Bayes

Özelliklerin sınıf verildiğinde koşullu bağımsız ve normal dağılımlı olduğunu varsayar:

P(xᵢ | y) = 1/√(2πσ²ᵢᵧ) · exp(−(xᵢ − μᵢᵧ)² / (2σ²ᵢᵧ))

class_weight parametresi olmadığından dengeleme için priors=[0,5, 0,5] kullanıldı. var_smoothing, en büyük varyansın bir katını tüm varyanslara ekler; ayarlama sonucunda var_smoothing = 100 seçildi ve model fiilen en yakın sınıf ortalaması sınıflandırıcısına dönüştü. Ders listesindeki Naive Bayes algoritmasıdır.

### 4.7 Yalıtım Ormanı

Denetimsiz bir anomali tespit yöntemidir [5]. Bir noktayı rastgele bölmelerle izole etmek için gereken ortalama yol uzunluğu E(h(x)) ile anomali skoru hesaplanır:

s(x, n) = 2^(−E(h(x)) / c(n))

Kısa yollu (kolay izole edilen) noktalar daha yüksek skor alır. İki mod denendi: tüm eğitim verisi (denetimsiz) ve yalnızca normal işlemler (yenilik tespiti). Umut'un IsolationForestClassifier sarmalayıcısı, anomali skorunu predict_proba olarak döndürerek ortak boru hattıyla uyumlu hale getirir.

### 4.8 SMOTE

Bir azınlık örneği xᵢ ile k en yakın azınlık komşusundan biri xₙₙ arasında rastgele bir nokta üretir [3]:

x_yeni = xᵢ + λ · (xₙₙ − xᵢ),  λ ~ U(0, 1)

Alt örneklemenin aksine veri atmaz; basit kopyalamanın aksine aynı noktayı tekrar etmez.

## 5. Deneysel Tasarım

### 5.1 Veri Bölme ve Çapraz Doğrulama

- **Eğitim/Test:** %80/20 katmanlı bölme (40.000 / 10.000), random_state = 5009.
- **Çapraz doğrulama:** Eğitim setinde StratifiedKFold(n_splits=5, shuffle=True, random_state=5009). Her doğrulama katında 14–15 sahtecilik vardır; tek bir sahteciliği kaçırmak recall'u yaklaşık 7 puan değiştirir. Bu yüzden sonuçları ortalama ± standart sapma olarak veriyoruz.
- **Model seçimi** yalnızca çapraz doğrulama sonuçlarına göre yapıldı. Test seti sonuçları (Tablo 2) raporlama amaçlıdır. Kısıt: test setinde birden fazla modelin sonucuna baktık; bu nedenle test sonuçları tek bir modelin tarafsız tahmini değil, karşılaştırmalı bir göstergedir.

### 5.2 Boru Hattı

```
RobustScaler (Time, Amount) → [SMOTE | class_weight | alt örnekleme | yok] → Model
```

Çapraz doğrulamada ölçekleyici ve örnekleyici imbalanced-learn Pipeline içindedir; her katta yalnızca eğitim kısmına uydurulur. Test seti için modeller tüm eğitim setine uydurulmuş ölçekleyici ve SMOTE ile eğitildi; test verisine SMOTE uygulanmadı.

### 5.3 Hiperparametre Ayarlama

Tüm aramalarda GridSearchCV, aynı 5 katlı çapraz doğrulama kullanıldı.

| Model (kim) | Arama uzayı | Puanlama | En iyi değerler | CV skoru |
|---|---|---|---|---|
| Rastgele Orman (Ömer) | n_estimators {50, 100, 200}; max_depth {10, 20, None}; min_samples_split {2, 5} — 18 kombinasyon | F1 | 100, None, 5 | F1 = 0,829 |
| Gradyan Artırma (Ömer) | n_estimators {50, 100, 200}; max_depth {3, 5, 7}; learning_rate {0,01, 0,1, 0,2} — 27 kombinasyon | F1 | 200, 7, 0,2 | F1 = 0,788 |
| Gaussian NB (Umut) | var_smoothing {1e-9 … 100}, 11 değer | PR-AUC | 100 | 0,740 ± 0,060 |
| Yalıtım Ormanı (Umut) | n_estimators {100, 300}; max_samples {auto, 1024, 4096, 8192, 16384, 1,0}; max_features {0,5, 1,0} | PR-AUC | 300, 1,0, 1,0 (yalnız normal) | 0,415 ± 0,077 |
| Lojistik Regresyon (Yunus) | C {0,001, 0,01, 0,1, 1, 10}; penalty {l1, l2} | PR-AUC | C = 0,1, L1 (yönetimsiz) | 0,769 ± 0,038 |

**[YAPILACAK: Yunus'un LR kodu repoda yok (src/models/yunus.py hiçbir branch'te bulunmuyor). Hoca kodu yeniden çalıştırdığında bu sonucu üretemez. Yunus push etmezse LR satırları rapordan çıkarılmalı.]**

Rastgele Orman ve Gradyan Artırma için puanlama metriği olarak F1 seçildi; ana metrik PR-AUC olduğundan bu bir tutarsızlıktır ve sınırlılıklarda belirtilmiştir. Ayrıca en iyi parametreler aynı katlarda seçildiği için ayarlanmış modellerin CV skorları hafif iyimserdir.

Ayarlamanın test setindeki etkisi: ayarlanmış Gradyan Artırmanın F1'i 0,47'den 0,81'e çıktı (yanlış alarm 24'ten 1'e düştü); ayarlanmış Rastgele Ormanın F1'i değişmedi (0,84), ROC-AUC 0,956'dan 0,960'a çıktı.

### 5.4 Metrikler

| Metrik | Açıklama | Rolü |
|---|---|---|
| PR-AUC (average precision) | PR eğrisinin özet değeri | Ana metrik |
| Recall | Yakalanan sahteciliklerin oranı | Dolandırıcılıkta kritik |
| Precision | Alarmların ne kadarının gerçekten sahte olduğu | Yanlış alarm yükü |
| F1 | Precision ve recall'un harmonik ortalaması (eşik 0,5) | Eşikteki denge |
| ROC-AUC | ROC eğrisi altındaki alan | Yalnızca referans [6] |

PR-AUC'yi `average_precision_score` ile hesapladık. Şekil 9'daki eğrilerin efsanesindeki değerler ise yamuk (trapez) yöntemiyle hesaplanmıştır ve average precision'dan biraz farklıdır.

### 5.5 Tekrarlanabilirlik

SEED = 5009 örneklemede, bölmede, CV katlarında, SMOTE'ta ve tüm modellerde kullanılır. Kütüphane sürümleri requirements.txt'de sabitlenmiştir.

## 6. Sonuçlar

### 6.1 Çapraz Doğrulama Karşılaştırması (Eğitim Seti)

**Tablo 1 – 5 katlı katmanlı çapraz doğrulama, eğitim seti (40.000 işlem, 74 sahte). Ortalama ± standart sapma.**

| Model | Dengesizlik | PR-AUC | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| DummyClassifier (Yunus) | yok | 0,002 ± 0,000 | 0,00 | 0,00 | 0,50 |
| Karar Ağacı | SMOTE | **[KOD 1]** | **[KOD 1]** | **[KOD 1]** | **[KOD 1]** |
| Rastgele Orman | SMOTE | **[KOD 1]** | **[KOD 1]** | **[KOD 1]** | **[KOD 1]** |
| Rastgele Orman | class_weight | **[KOD 1]** | **[KOD 1]** | **[KOD 1]** | **[KOD 1]** |
| Lojistik Regresyon | SMOTE | **[KOD 1]** | **[KOD 1]** | **[KOD 1]** | **[KOD 1]** |
| Gradyan Artırma | SMOTE | **[KOD 1]** | **[KOD 1]** | **[KOD 1]** | **[KOD 1]** |
| Gaussian NB, ayarlanmış (Umut) | SMOTE | 0,740 ± 0,060 | 0,41 ± 0,08 | 0,54 | — |
| Yalıtım Ormanı, ayarlanmış, yalnız normal (Umut) | yok | 0,415 ± 0,077 | 0,66 | 0,33 | — |
| Lojistik Regresyon, ayarlanmış (Yunus) **[YAPILACAK]** | yok | 0,769 ± 0,038 | 0,57 ± 0,13 | — | 0,98 |

**[KOD 1 sonrası yorum: hangi modelin en yüksek PR-AUC'ye sahip olduğu ve farkların standart sapmadan büyük olup olmadığı yazılacak.]**

![Şekil 7](figures/omer_fig11.png)

*Şekil 7 – Çapraz doğrulama PR-AUC karşılaştırması (hata çubukları: standart sapma).* **[KOD 6 çalıştırılınca görsel oluşacak.]**

### 6.2 Test Seti Sonuçları

**Tablo 2 – Test seti (10.000 işlem, 18 sahte). Eşik = 0,5.**

| Model | PR-AUC (AP) | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Karar Ağacı (SMOTE) | **[KOD 2]** | 0,37 | 0,72 | 0,49 | 0,860 |
| Rastgele Orman (SMOTE) | **[KOD 2]** | 1,00 | 0,72 | 0,84 | 0,956 |
| Rastgele Orman (class_weight) | **[KOD 2]** | 1,00 | 0,72 | 0,84 | 0,913 |
| Lojistik Regresyon (SMOTE) | **[KOD 2]** | 0,07 | 0,89 | 0,13 | 0,971 |
| Gradyan Artırma (SMOTE) | **[KOD 2]** | 0,35 | 0,72 | 0,47 | 0,951 |
| Rastgele Orman, ayarlanmış (SMOTE) | **[KOD 2]** | 1,00 | 0,72 | 0,84 | 0,960 |
| Gradyan Artırma, ayarlanmış (SMOTE) | **[KOD 2]** | 0,93 | 0,72 | 0,81 | 0,931 |
| Yalıtım Ormanı, varsayılan (yalnız normal) | **[KOD 2]** | 0,22 | 0,22 | 0,22 | 0,910 |

Lojistik Regresyon en yüksek recall'a (0,89) ve en yüksek ROC-AUC'ye sahip olmasına rağmen yalnızca %7 kesinliğe sahiptir; ROC-AUC'nin dengesiz veride yanıltıcı olabileceğinin somut bir örneğidir. Varsayılan Yalıtım Ormanı ROC-AUC = 0,91 alırken 18 sahteciliğin yalnızca 4'ünü yakalamıştır.

### 6.3 Karışıklık Matrisleri

![Şekil 8](figures/omer_fig08.png)

*Şekil 8 – Dört modelin test setindeki karışıklık matrisleri.*

| Model | DP | YN | YP | DN | Recall | Precision |
|---|---|---|---|---|---|---|
| Karar Ağacı | 13 | 5 | 22 | 9960 | 0,72 | 0,37 |
| Rastgele Orman | 13 | 5 | 0 | 9982 | 0,72 | 1,00 |
| Lojistik Regresyon | 16 | 2 | 208 | 9774 | 0,89 | 0,07 |
| Gradyan Artırma | 13 | 5 | 24 | 9958 | 0,72 | 0,35 |

Rastgele Orman hiç yanlış alarm üretmemiştir; işaretlediği 13 işlemin hepsi gerçekten sahtedir. Karar Ağacı, Rastgele Orman ve Gradyan Artırma aynı sayıda (5) sahteciliği kaçırmıştır; bunların aynı işlemler olup olmadığı Bölüm 8.3'te incelenmiştir.

### 6.4 Kesinlik-Duyarlılık Eğrileri

![Şekil 9](figures/omer_fig07.png)

*Şekil 9 – Test setinde PR eğrileri (efsanedeki AUC değerleri yamuk yöntemiyle hesaplanmıştır).* Rastgele Orman ve Gradyan Artırma, recall ≈ 0,72'ye kadar kesinliği 1,0'da tutar, sonra keskin bir düşüş gösterir. Lojistik Regresyon daha yüksek recall'a ulaşır ancak kesinlik hızla düşer. Karar Ağacı tek bir çalışma noktasına sahip olduğu için eğrisi düz bir çizgidir.

![Şekil 10](figures/umut_pr_curves.png)

*Şekil 10 – Umut'un modelleri: eğitim seti OOF (out-of-fold) tahminleri üzerinde PR eğrileri.* Ayarlanmış Gaussian NB (AP = 0,71) geniş bir recall aralığında 0,8 civarında kesinlik korur. Yalıtım Ormanı modelleri (AP = 0,38 ve 0,16) denetimli modelin belirgin şekilde altında kalır. Noktalar, maliyet-optimal eşikleri gösterir.

### 6.5 Özellik Önemi

![Şekil 11](figures/omer_fig09.png)

*Şekil 11 – Rastgele Orman, en önemli 15 özellik.* V14 (≈0,21) açık ara en önemli özelliktir; onu V12, V10, V17 ve V16 izler.

![Şekil 12](figures/omer_fig10.png)

*Şekil 12 – Gradyan Artırma, en önemli 15 özellik.* V14 tek başına önemin ≈%82'sini taşır; kalan özelliklerin katkısı çok küçüktür.

İki model de V14'ü en önemli özellik olarak bulmuştur; bu, korelasyon analiziyle (Şekil 4) ve kutu grafikleriyle (Şekil 6) tutarlıdır. Gradyan Artırmanın tek bir özelliğe bu kadar dayanması, V14 değeri normal aralıkta olan sahteciliklerde başarısız olma riskini artırır.

### 6.6 Ablasyon Çalışması

Bölüm 3.6'daki tablonun grafiği:

![Şekil 13](figures/omer_fig13.png)

*Şekil 13 – Ablasyon: ölçekleme ve dengesizlik yönetimi adımlarının çapraz doğrulama PR-AUC'sine etkisi.* **[KOD 6 çalıştırılınca görsel oluşacak.]**

**SMOTE ve class_weight karşılaştırması (test seti):** Rastgele Orman için iki yöntem aynı karışıklık matrisini (13 DP, 0 YP) ve neredeyse aynı PR-AUC'yi verdi (0,7425'e karşı 0,7427, yamuk yöntemi). Ancak ROC-AUC farklıdır (SMOTE 0,956, class_weight 0,913): eşik 0,5'te sonuç aynı olsa da iki modelin işlemleri sıralama biçimi farklıdır. Lojistik Regresyonda (Yunus) SMOTE 0,672 ± 0,087, class_weight 0,676 ± 0,086 PR-AUC verdi; fark standart sapmanın çok altındadır.

### 6.7 Maliyet Analizi (Umut)

Kaçırılan bir sahteciliğin maliyeti işlem tutarı, bir yanlış alarmın maliyeti FP_COST = 5 olarak alındı. Eşik, eğitim setinin OOF tahminleri üzerinde seçildi; test seti kullanılmadı.

![Şekil 14](figures/umut_cost_vs_alerts.png)

*Şekil 14 – Alarm sayısına göre toplam maliyet.* Daireler maliyet-optimal noktayı, kareler varsayılan 0,5 eşiğini gösterir. Kesikli çizgi hiç işaretleme yapmamanın maliyetidir (8.667).

| Model | Optimal eşik | Maliyet (OOF) | Dürüst maliyet | Alarm | Recall | Precision |
|---|---|---|---|---|---|---|
| Gaussian NB (ayarlanmış, SMOTE) | 0,487 | 2.197 | 2.285 | 71 / 40.000 | 0,80 | 0,85 |
| Yalıtım Ormanı (ayarlanmış, yalnız normal) | 0,469 | 4.051 | 4.767 | 349 / 40.000 | 0,73 | 0,16 |
| Hiç işaretleme yapmamak | — | 8.667 | — | 0 | 0,00 | — |

"Dürüst maliyet", eşiği dört katta seçip beşinci katta test ederek hesaplanmıştır. Gaussian NB maliyeti %74 azaltmıştır (8.667 → 2.285). Varsayılan 0,5 eşiği hiçbir model için optimal değildir; ayarlanmış Gaussian NB (yönetimsiz) 0,5 eşiğinde hiç alarm vermez (recall = 0), oysa PR-AUC'si 0,69'dur. Sıralama kalitesi (PR-AUC) ile eşik seçimi ayrı problemlerdir.

![Şekil 15](figures/umut_fp_cost_sensitivity.png)

*Şekil 15 – Yanlış alarm maliyetine göre recall (dürüst tahmin, sıra kuralı).* FP_COST 1'den 50'ye çıkarken ayarlanmış Gaussian NB'nin recall'u ≈0,80'de sabit kalır; Yalıtım Ormanının recall'u 0,82'den 0,16'ya düşer.

### 6.8 Zaman Tabanlı ve Rastgele Bölme (AS3)

Veri Time'a göre sıralandı; ilk %80 eğitim, son %20 test olarak kullanıldı. Ölçekleyici ve SMOTE yalnızca ilk %80'e uyduruldu, yani gelecekten bilgi sızmadı. Test bölümünde yine 18 sahtecilik vardır.

![Şekil 16](figures/omer_fig12.png)

*Şekil 16 – Rastgele ve zaman tabanlı bölmede test PR-AUC'si (yamuk yöntemi).* **[KOD 6 çalıştırılınca görsel oluşacak.]**

| Model | PR-AUC (Rastgele) | PR-AUC (Zaman) | F1 (Rastgele) | F1 (Zaman) | Recall (Rastgele) | Recall (Zaman) |
|---|---|---|---|---|---|---|
| Rastgele Orman | 0,74 | 0,83 | 0,84 | 0,85 | 0,72 | 0,78 |
| Gradyan Artırma | 0,74 | 0,83 | 0,47 | 0,39 | 0,72 | 0,83 |
| Lojistik Regresyon | 0,66 | 0,78 | 0,13 | 0,09 | 0,89 | 0,94 |
| Karar Ağacı | 0,55 | 0,55 | 0,49 | 0,46 | 0,72 | 0,78 |

Beklentimizin aksine zaman tabanlı bölme daha düşük değil, daha yüksek PR-AUC verdi.

## 7. İşe Yaramayan Şeyler

### 7.1 K-En Yakın Komşu (Ömer)

**Neden denedik:** Ders listesinde yer alıyor ve mesafe tabanlı bir yöntemin sahtecilikleri komşuluk ilişkisiyle yakalayıp yakalayamayacağını görmek istedik.
**Sonuç:** SMOTE ile KNN (k = 5) CV F1 = 0,403 ± 0,054 verdi (Rastgele Orman: 0,816 ± 0,033).
**Neden başarısız oldu:** SMOTE eğitim katını yaklaşık 64.000 satıra çıkarır ve KNN tahmin anında tüm bu noktalara uzaklık hesaplar; deney çok yavaştı. Ayrıca SMOTE'un ürettiği sentetik noktalar azınlık bölgesini yapay olarak sıklaştırdığından komşuluk ilişkisi gürültülü hale gelir.

### 7.2 Rastgele Alt Örnekleme (Ömer, Yunus)

**Neden denedik:** Dengesizliği gidermenin en basit yolu ve Dal Pozzolo ve ark. [1, 2] tarafından önerilen bir yöntem.
**Sonuç:** Eğitim seti 40.000 satırdan **148 satıra** düştü (74 normal + 74 sahte). Rastgele Orman ile test setinde recall 0,78 ama precision 0,07, F1 0,14 elde edildi. Yunus'un Lojistik Regresyon deneyinde PR-AUC 0,397 ± 0,224'tü; precision 0,03'e düştü.
**Neden başarısız oldu:** Normal işlemlerin %99,8'i atıldığı için model normal işlemlerin çeşitliliğini öğrenemedi ve çok sayıda yanlış alarm üretti. Çok küçük eğitim seti katlar arasında yüksek varyansa yol açtı.

### 7.3 Varsayılan Gaussian NB (Umut)

**Sonuç:** Varsayılan Gaussian NB (var_smoothing = 1e-9) PR-AUC = 0,097 ± 0,010 verdi, oysa ROC-AUC 0,956'ydı.
**Neden başarısız oldu:** Yaklaşık 600 eğitim işlemine tam olarak 1,0 olasılık verdi; model bu işlemleri kendi aralarında sıralayamadı. Yeniden örnekleme sorunu çözmedi. var_smoothing araması (1e-9 → 100) PR-AUC'yi 0,730'a çıkardı.

### 7.4 Yeniden Örnekleme Yalıtım Ormanını Bozdu (Umut)

**Sonuç:** Yalıtım Ormanı ile SMOTE PR-AUC 0,061, alt örnekleme 0,084, yeniden örneklemesiz 0,197 verdi.
**Neden başarısız oldu:** Yalıtım Ormanı etiket kullanmaz, nadir noktaları izole etmeye dayanır. SMOTE sahte işlemleri çoğaltarak onları "nadir" olmaktan çıkarır. Çözüm: yeniden örnekleme yapmamak, yalnızca normal işlemlerle eğitmek ve hiperparametre ayarlamak (0,415).

### 7.5 Aşırı C Değerleri (Yunus)

**Sonuç:** C = 0,001 ve L1 ile tüm katsayılar sıfırlandı, PR-AUC temel çizgiye düştü. C = 10 ve class_weight ile arama 10 dakikayı aştı.
**Çözüm:** class_weight varyantında C = 10 çıkarıldı; arama süresi 48 saniyeye indi.

### 7.6 Sabit Eşik Katlar Arasında Taşınmadı (Umut)

**Sonuç:** Ayarlanmış Gaussian NB'de (yönetimsiz) eşik dört katta seçilip beşinci katta uygulandığında maliyet 3.376 oldu; aynı veride seçilen eşiğin maliyeti 2.320'ydi.
**Neden:** Skorlar 0,40–0,43 gibi dar bir bantta toplanıyor ve bu bant katlar arasında kayıyor. "En yüksek skorlu %k işlemi işaretle" şeklindeki sıra kuralı maliyeti 2.242'ye düşürdü.

## 8. Tartışma

### 8.1 Araştırma Sorularının Yanıtları

**AS1 – SMOTE ve class_weight.** Rastgele Ormanda iki yöntem test setinde aynı karışıklık matrisini ve aynı F1'i (0,84) verdi; Lojistik Regresyonda PR-AUC farkı standart sapmanın çok altındadır. class_weight sentetik örnek üretmediği için daha hızlıdır ve eğitim setini büyütmez. Ancak iki yöntem eşdeğer değildir: Rastgele Ormanda ROC-AUC farkı (0,956'ya karşı 0,913) sıralama davranışlarının farklı olduğunu gösterir. class_weight parametresi olmayan Gaussian NB için SMOTE veya priors gerekir; Yalıtım Ormanı için ise yeniden örnekleme zararlıdır (Bölüm 7.4). **[KOD 3 sonrası: dengesizlik yönetiminin hiç yapılmadığı durumla karşılaştırma eklenecek.]**

**AS2 – Doğruluğun yanıltıcılığı.** LazyPredict ile 26 sınıflandırıcıyı yeniden örnekleme yapmadan taradığımızda neredeyse hepsi %99,8 üzeri doğruluk ve 0,99 üzeri F1 aldı; DummyClassifier bile 0,998 doğruluk elde etti. LazyPredict'in F1'i sınıf ağırlıklı ortalama F1 olduğu için baskın sınıf tarafından belirlenir. Aynı modellerin dengeli doğrulukları 0,50–0,86 arasındadır. Ayrıca yüksek ROC-AUC da yanıltıcı olabilir: varsayılan Gaussian NB ROC-AUC = 0,956 alırken PR-AUC = 0,097'dir; test setinde Lojistik Regresyon en yüksek ROC-AUC'ye (0,971) sahipken kesinliği %7'dir.

**AS3 – Rastgele ve zaman tabanlı bölme.** Bu örneklemde rastgele bölme performansı olduğundan yüksek göstermedi; tersine, zaman tabanlı bölmede RF, GB ve LR'nin PR-AUC'si daha yüksekti (RF: 0,83'e karşı 0,74). Bunun iki olası açıklaması vardır: (1) veri yalnızca iki gün kapsadığı için sahtecilik örüntüleri zaman içinde pek değişmemiştir; (2) test setinde yalnızca 18 sahtecilik vardır ve tek bir sahteciliğin yakalanıp kaçırılması recall'u 5,6 puan değiştirir, dolayısıyla farkın bir kısmı rastlantısal olabilir. Daha uzun dönemli verilerde kavram kayması nedeniyle sonuç farklı olabilir. Yine de zaman tabanlı bölme, geçmişle eğitip gelecekte kullanılan gerçek bir sistemi daha iyi temsil eder.

### 8.2 Denetimli ve Denetimsiz

Etiketler büyük fark yaratır. Maliyet-optimal eşikte ayarlanmış Gaussian NB'nin kesinliği 0,85, en iyi Yalıtım Ormanınınki 0,16'dır; Yalıtım Ormanı yakalanan sahtecilik başına yaklaşık beş kat daha fazla alarm üretir. Buna rağmen etiket kullanmadan maliyeti %45 azaltabilmesi, etiketin olmadığı durumlarda faydalı bir başlangıç noktası olduğunu gösterir.

### 8.3 Yanlış Sınıflandırılan Örnekler

**[KOD 4 çıktısıyla doldurulacak. Yazılacaklar: (a) RF'nin kaçırdığı 5 sahteciliğin Amount, V14, V12, V10, V17 medyanlarının yakalanan 13 sahtecilikle ve normal işlemlerle karşılaştırması; (b) DT, RF ve GB'nin kaçırdığı sahteciliklerin aynı işlemler olup olmadığı; (c) LR'nin bu işlemlerden kaçını yakaladığı.]**

### 8.4 Aşırı Öğrenme

| Model | Eğitim F1 | CV F1 | Test F1 |
|---|---|---|---|
| Karar Ağacı (SMOTE) | **[KOD 5]** | 0,438 ± 0,058 | 0,49 |
| Rastgele Orman (SMOTE) | **[KOD 5]** | 0,816 ± 0,033 | 0,84 |
| Lojistik Regresyon (SMOTE) | **[KOD 5]** | 0,131 ± 0,015 | 0,13 |
| Gradyan Artırma (SMOTE) | **[KOD 5]** | 0,562 ± 0,014 | 0,47 |

**[KOD 5 sonrası yorum: eğitim ile CV/test arasındaki farkın en büyük olduğu model (beklenen: Karar Ağacı) ve Rastgele Ormanın farkı nasıl kapattığı yazılacak.]**

### 8.5 Sınırlılıklar

1. **Az sayıda sahtecilik:** Eğitimde 74, her CV katında 14–15, testte 18 sahtecilik vardır. Tüm metriklerin belirsizliği yüksektir.
2. **Test setinin tekrar kullanımı:** Test setinde birden fazla modelin sonucuna bakıldı; Tablo 2 tek bir modelin tarafsız tahmini değildir.
3. **Puanlama tutarsızlığı:** RF ve GB ayarlaması F1 ile yapıldı, ana metrik ise PR-AUC'dir.
4. **PCA anonimleştirme:** V14'ün neden önemli olduğu alan bilgisiyle açıklanamaz.
5. **İki günlük veri:** Uzun dönemli örüntüler ve kavram kayması yakalanamaz.
6. **Maliyet varsayımı:** FP_COST = 5 bir varsayımdır; etkisi Şekil 15'te 1–50 aralığında gösterilmiştir.

### 8.6 Etik, Adalet ve Gizlilik

Veri sağlayıcı orijinal özellikleri PCA ile anonimleştirmiştir; kart sahiplerinin kimliği veriden çıkarılamaz (KVKK/GDPR). Veride demografik bilgi olmadığı için adalet analizi yapılamadı; gerçek bir sistemde eğitim verisindeki önyargılar belirli müşteri gruplarının işlemlerinin daha sık engellenmesine yol açabilir. Yanlış alarm, müşterinin kartının haksız yere bloke edilmesi demektir; bu nedenle eşik yalnızca kayıp para üzerinden değil müşteri deneyimi de düşünülerek seçilmeli ve kullanılan model düzenli olarak denetlenmelidir.

## 9. Sonuç ve Gelecek Çalışmalar

%0,184 sahtecilik oranına sahip bir örneklemde yedi yöntemi karşılaştırdık. Temel bulgular:

1. Rastgele Orman en dengeli modeldir: CV PR-AUC **[KOD 1]**, test setinde 18 sahteciliğin 13'ünü sıfır yanlış alarmla yakaladı.
2. SMOTE ve class_weight Rastgele Orman için aynı sınıflandırma sonucunu verir; class_weight daha basit ve hızlıdır, ancak sıralama davranışları farklıdır.
3. Doğruluk ve hatta ROC-AUC bu veri setinde yanıltıcıdır; PR-AUC ana metrik olmalıdır.
4. Varsayılan 0,5 eşiği hiçbir model için optimal değildir; maliyet tabanlı eşik Gaussian NB'de maliyeti %74 azalttı.
5. Bu örneklemde zaman tabanlı bölme rastgele bölmeden daha yüksek PR-AUC verdi; fark küçük test seti nedeniyle temkinli yorumlanmalıdır.
6. Denetimsiz Yalıtım Ormanı denetimli modellerden belirgin şekilde zayıftır ama etiketsiz durumda maliyeti %45 azaltabilir.

**Gelecek çalışmalar:** XGBoost/LightGBM denemek; ayarlamayı PR-AUC ile yapmak; olasılık kalibrasyonu; SHAP ile yorumlanabilirlik; soft-voting veya stacking ile topluluk modeli; daha uzun dönemli veride kavram kaymasını incelemek.

## Kaynaklar

[1] A. Dal Pozzolo, O. Caelen, Y.-A. Le Borgne, S. Waterschoot, ve G. Bontempi, "Learned lessons in credit card fraud detection from a practitioner perspective," *Expert Systems with Applications*, c. 41, no. 10, ss. 4915–4928, 2014. DOI: 10.1016/j.eswa.2014.02.026

[2] A. Dal Pozzolo, O. Caelen, R. A. Johnson, ve G. Bontempi, "Calibrating probability with undersampling for unbalanced classification," *2015 IEEE Symposium Series on Computational Intelligence (SSCI)*, ss. 159–166, 2015. DOI: 10.1109/SSCI.2015.33

[3] N. V. Chawla, K. W. Bowyer, L. O. Hall, ve W. P. Kegelmeyer, "SMOTE: Synthetic minority over-sampling technique," *Journal of Artificial Intelligence Research*, c. 16, ss. 321–357, 2002. DOI: 10.1613/jair.953

[4] L. Breiman, "Random forests," *Machine Learning*, c. 45, no. 1, ss. 5–32, 2001. DOI: 10.1023/A:1010933404324

[5] F. T. Liu, K. M. Ting, ve Z.-H. Zhou, "Isolation forest," *2008 Eighth IEEE International Conference on Data Mining (ICDM)*, ss. 413–422, 2008. DOI: 10.1109/ICDM.2008.17

[6] T. Saito ve M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLOS ONE*, c. 10, no. 3, e0118432, 2015. DOI: 10.1371/journal.pone.0118432

[7] G. Lemaître, F. Nogueira, ve C. K. Aridas, "Imbalanced-learn: A Python toolbox to tackle the curse of imbalanced datasets in machine learning," *Journal of Machine Learning Research*, c. 18, no. 17, ss. 1–5, 2017. URL: https://jmlr.org/papers/v18/16-365.html

[8] H. He ve E. A. Garcia, "Learning from imbalanced data," *IEEE Transactions on Knowledge and Data Engineering*, c. 21, no. 9, ss. 1263–1284, 2009. DOI: 10.1109/TKDE.2008.239

[9] Machine Learning Group – ULB, "Credit Card Fraud Detection," Kaggle, 2018. URL: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (erişim: 2026-11-26)

## Ek A – Katkı Tablosu

**[YAPILACAK: Betül ve Mehmet'in commit'i yok; tablo commit geçmişiyle çelişmemeli. Ekip olarak karar verilecek.]**

| Üye (isim, öğrenci no) | Çalışmanın bölümleri | Yakl. pay | İmza |
|---|---|---|---|
| Yunus Emre Tanriverdi (221015009) | Ortak altyapı (config, veri, boru hattı, değerlendirme, tune, run_all), DummyClassifier, Lojistik Regresyon ve ayarlaması, README, JOURNAL | | |
| Umut Ağrıman (221015040) | Gaussian NB ve Yalıtım Ormanı, ayarlama, maliyet/eşik analizi, Bölüm 4.6–4.7, 6.7, 7.3–7.6 | | |
| Ömer Kanat (TODO) | EDA, LazyPredict, Karar Ağacı, Rastgele Orman, Gradyan Artırma, Lojistik Regresyon (SMOTE), SMOTE/class_weight karşılaştırması, ablasyon, özellik önemi, zaman tabanlı bölme, KNN ve alt örnekleme denemeleri, rapor | | |
| Betül TODO (TODO) | **[YAPILACAK]** | | |
| Mehmet TODO (TODO) | **[YAPILACAK]** | | |

## Ek B – Dürüstlük Beyanı

"Bu çalışmada yapay zeka araçları kullanmadık; kod, metin ve yorumlar bize aittir; kullandığımız dış kaynaklar alıntılanmıştır. Grubun her üyesi bu projenin her bölümünü açıklayabilir."

Grup numarası: TODO  Tarih: 2026-12-06  İmzalar: ______________________
