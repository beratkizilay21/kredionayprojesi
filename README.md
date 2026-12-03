# Banka Kredi Risk Analizi - K-NN Sınıflandırma Projesi

Bu proje, Dicle Üniversitesi Ergani Meslek Yüksekokulu **Makine Öğrenmesi & Derin Öğrenme** dersi kapsamında (Öğr. Gör. Faruk Aksoy) **Berat Kızılay (257040075)** tarafından geliştirilmiştir.

## 📌 Proje Amacı
Müşterilerin finansal verilerine (yaş, gelir, talep edilen kredi miktarı, çalışma süresi ve geçmiş ödemesizlik durumu) dayanarak banka kredi başvurularının onaylanıp onaylanmayacağını **K-NN (K-En Yakın Komşu)** algoritmasıyla yüksek doğrulukla sınıflandırmak.

## 🛠️ Kullanılan Teknolojiler ve Kütüphaneler
* **Python 3.x**
* **Pandas & NumPy** (Veri manipülasyonu ve analizi)
* **Scikit-Learn** (K-NN modeli, StandardScaler, Train-Test Split ve Metrikler)
* **Matplotlib & Seaborn** (Keşifsel veri analizi ve başarı görselleştirme)

## 📊 5 Temel Proje Kriterinin Uygulanması
1. **Veri Seti & Ön İşleme:** Özgün banka kredi veri seti üretilmiş, NaN (eksik) değerler medyan ile doldurulmuş ve `StandardScaler` ile ölçeklendirilmiştir.
2. **Keşifsel Veri Analizi (EDA):** İstatistiksel özetler çıkarılmış ve korelasyon ısı haritası (`heatmap`) çizdirilmiştir.
3. **Model Eğitimi:** Veri %80 eğitim ve %20 test olarak bölünmüş, veri sızıntısı önlenmiş ve 1-20 arası K değerleri denenerek en ideal K optimize edilmiştir.
4. **Değerlendirme Metrikleri:** Accuracy, Precision, Recall, F1-Score ve Confusion Matrix hesaplanarak konsola ve ekrana yansıtılmıştır.
5. **GitHub & Dokümantasyon:** Proje kodları ve bu README dosyası eksiksiz olarak GitHub reposuna eklenmiştir.

## 🚀 Çalıştırma Talimatları
Terminal veya komut istemcisinde proje klasörüne gelerek şu komutu çalıştırabilirsiniz:
```bash
python kredi_knn_tam_proje.py