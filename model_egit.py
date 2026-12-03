# Dosya Adı: model_egit.py
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from veri_on_isleme import veri_hazirla

def model_calistir():
    print("\n--- 2. Adım: K-NN Modeli Kuruluyor ve Eğitiliyor ---")
    
    # 1. Adımdaki hazırlık fonksiyonundan verileri çağırıyoruz
    X_train_scaled, X_test_scaled, y_train, y_test, scaler = veri_hazirla()

    # K-NN Modelini Oluşturma (Komşu sayısı K = 5 seçiyoruz)
    k_degeri = 5
    knn = KNeighborsClassifier(n_neighbors=k_degeri)
    
    # Modeli Eğitme (Fit)
    knn.fit(X_train_scaled, y_train)
    print(f"Model başarıyla eğitildi! (Seçilen K Komşu Sayısı: {k_degeri})")

    # Test Verisi ile Tahmin Yapma
    y_pred = knn.predict(X_test_scaled)

    # Başarı Değerlendirmesi
    basari_orani = accuracy_score(y_test, y_pred)
    print(f"\nModel Başarı Oranı (Accuracy): % {basari_orani * 100:.2f}")

    print("\n--- Detaylı Sınıflandırma Raporu ---")
    print(classification_report(y_test, y_pred, target_names=['Reddedildi (0)', 'Onaylandı (1)']))

    # Örnek Yeni Müşteri Tahmini
    print("\n--- Örnek Müşteri Kredi Risk Tahmini ---")
    # [Yaş, Gelir(Bin TL), Kredi Miktarı(Bin TL), Çalışma Süresi(Yıl), Geçmiş Ödemesizlik(0/1)]
    yeni_musteri = np.array([[35, 80, 150, 6, 0]]) 
    yeni_musteri_scaled = scaler.transform(yeni_musteri)
    tahmin_sonuc = knn.predict(yeni_musteri_scaled)

    print(f"Müşteri Bilgileri: 35 Yaş, 85k Gelir, 150k Kredi Talebi, 6 Yıl Çalışma, Ödemesizlik Yok")
    if tahmin_sonuc[0] == 1:
        print("Kredi Durumu: ONAYLANDI ✅")
    else:
        print("Kredi Durumu: REDDEDİLDİ ❌")

    return knn, X_test_scaled, y_test, y_pred

if __name__ == "__main__":
    model_calistir()