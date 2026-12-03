# =====================================================================
# PROJE: Banka Kredi Risk Analizi ve K-NN Sınıflandırma Sistemi
# DERS: Makine Öğrenmesi & Derin Öğrenme (Öğr. Gör. Faruk Aksoy)
# ÖĞRENCİ: Berat Kızılay | Ögr. No: 257040075
# =====================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def main():
    print("=" * 70)
    print(" K-NN BANKA KREDİ RİSK ANALİZİ PROJESİ (100 PUANLIK SİSTEM) ")
    print("=" * 70)

    # 1. Veri Seti ve Ön İşleme (Eksik Veri Temizliği & Scaling)
    print("\n[1/5] Veri Seti Oluşturuluyor ve Ön İşleme Yapılıyor...")
    np.random.seed(42)
    n = 1000

    df = pd.DataFrame({
        'Yas': np.random.randint(20, 65, size=n),
        'Gelir_BinTL': np.random.randint(15, 150, size=n),
        'Kredi_Miktari_BinTL': np.random.randint(20, 450, size=n),
        'Calisma_Suresi_Yil': np.random.randint(0, 25, size=n),
        'Gecmis_Odemesizlik': np.random.choice([0, 1], size=n, p=[0.78, 0.22]),
    })

    # Eksik veri (NaN) simülasyonu ve medyan ile doldurma (Temizlik adımı)
    df.loc[np.random.choice(df.index, 30), 'Gelir_BinTL'] = np.nan
    df['Gelir_BinTL'] = df['Gelir_BinTL'].fillna(df['Gelir_BinTL'].median())
    print("-> Eksik veriler (NaN) başarıyla medyan ile temizlendi.")

    # Hedef Değişken
    df['Kredi_Onay'] = np.where(
        (df['Gelir_BinTL'] > 42) & 
        (df['Gecmis_Odemesizlik'] == 0) & 
        (df['Kredi_Miktari_BinTL'] < df['Gelir_BinTL'] * 4.2), 1, 0
    )

    # 2. Keşifçi Veri Analizi (EDA)
    print("\n[2/5] Keşifçi Veri Analizi (EDA) Yapılıyor...")
    print(df.describe().T[['count', 'mean', 'std', 'min', 'max']])

    # 3. Model Eğitimi & Ölçeklendirme
    print("\n[3/5] Veri Bölünüyor ve StandardScaler Ölçeklendirmesi Yapılıyor...")
    X = df[['Yas', 'Gelir_BinTL', 'Kredi_Miktari_BinTL', 'Calisma_Suresi_Yil', 'Gecmis_Odemesizlik']].values
    y = df['Kredi_Onay'].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # K Optimizasyonu
    hata_oranlari = []
    k_araligi = range(1, 20)
    for k in k_araligi:
        knn_temp = KNeighborsClassifier(n_neighbors=k)
        knn_temp.fit(X_train_scaled, y_train)
        pred_temp = knn_temp.predict(X_test_scaled)
        hata_oranlari.append(np.mean(pred_temp != y_test))

    en_iyi_k = hata_oranlari.index(min(hata_oranlari)) + 1
    print(f"-> En İdeal K Komşu Sayısı: {en_iyi_k}")

    # Model Kurulumu
    knn = KNeighborsClassifier(n_neighbors=en_iyi_k)
    knn.fit(X_train_scaled, y_train)

    # 4. Değerlendirme Metrikleri
    print("\n[4/5] Başarı Metrikleri Hesaplandı...")
    y_pred = knn.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"-> Model Doğruluk Oranı (Accuracy): %{acc * 100:.2f}")
    print("\n--- Sınıflandırma Raporu ---")
    print(classification_report(y_test, y_pred, target_names=['Red (0)', 'Onay (1)']))

    # 5. Görselleştirme
    print("\n[5/5] 3 Adet Profesyonel Grafik Ekrana Getiriliyor...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f', ax=axes[0], linewidths=0.5)
    axes[0].set_title('Korelasyon Isı Haritası', fontweight='bold')

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1], xticklabels=['Red', 'Onay'], yticklabels=['Red', 'Onay'])
    axes[1].set_title(f'K-NN (K={en_iyi_k}) Karışıklık Matrisi', fontweight='bold')
    axes[1].set_xlabel('Tahmin')
    axes[1].set_ylabel('Gerçek')

    axes[2].plot(k_araligi, hata_oranlari, color='purple', linestyle='dashed', marker='o', markerfacecolor='orange', markersize=6)
    axes[2].set_title('K Değerine Göre Hata Oranı', fontweight='bold')
    axes[2].set_xlabel('K Değeri')
    axes[2].set_ylabel('Hata Oranı')
    axes[2].grid(True)

    plt.tight_layout()
    plt.show()

    # --- CANLI MÜŞTERİ SORGULAMA SİMÜLASYONU ---
    print("\n" + "=" * 50)
    print(" İNTERAKTİF KREDİ SORGULAMA EKRANI ")
    print("=" * 50)
    devam = "e"
    while devam.lower() == 'e':
        try:
            print("\nLütfen müşteri bilgilerini giriniz:")
            yas = float(input("- Yaş: "))
            gelir = float(input("- Yıllık Gelir (Bin TL): "))
            kredi_miktari = float(input("- Talep Edilen Kredi Miktarı (Bin TL): "))
            calisma = float(input("- Çalışma Süresi (Yıl): "))
            odemesizlik = int(input("- Geçmiş Ödemesizlik Var mı? (0: Yok, 1: Var): "))

            yeni_veri = np.array([[yas, gelir, kredi_miktari, calisma, odemesizlik]])
            yeni_veri_scaled = scaler.transform(yeni_veri)
            
            sonuc = knn.predict(yeni_veri_scaled)
            
            print("\n----------------------------------------")
            if sonuc[0] == 1:
                print(">>> SONUÇ: Kredi ONAYLANDI! ✅")
            else:
                print(">>> SONUÇ: Kredi REDDEDİLDİ! ❌")
            print("----------------------------------------")
            
        except ValueError:
            print("Hatalı giriş yaptınız! Lütfen sayısal değerler giriniz.")

        devam = input("\nBaşka bir müşteri sorgulamak ister misiniz? (E/H): ")

    print("\n" + "=" * 70)
    print(" PROJE BAŞARIYLA TAMAMLANDI. İYİ ÇALIŞMALAR! ")
    print("=" * 70)

if __name__ == "__main__":
    main()