# Dosya Adı: veri_on_isleme.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def veri_hazirla():
    print("--- 1. Adım: Banka Kredi Veri Seti Yükleniyor ve Hazırlanıyor ---")
    
    # Gerçekçi ve simüle edilmiş banka kredi verileri
    np.random.seed(42)
    n_samples = 600

    veri = {
        'Yas': np.random.randint(22, 65, size=n_samples),
        'Gelir_BinTL': np.random.randint(15, 130, size=n_samples),
        'Kredi_Miktari_BinTL': np.random.randint(25, 350, size=n_samples),
        'Calisma_Suresi_Yil': np.random.randint(0, 25, size=n_samples),
        'Gecmis_Odemesizlik': np.random.choice([0, 1], size=n_samples, p=[0.75, 0.25]), # 0: Yok, 1: Var
    }

    df = pd.DataFrame(veri)

    # Hedef Değişken (Target): Kredi Onay Durumu (1 = Onaylandı, 0 = Reddedildi)
    df['Kredi_Onay'] = np.where(
        (df['Gelir_BinTL'] > 40) & 
        (df['Gecmis_Odemesizlik'] == 0) & 
        (df['Kredi_Miktari_BinTL'] < df['Gelir_BinTL'] * 4.5), 1, 0
    )

    print(f"Veri Seti Başarıyla Oluşturuldu. Boyut: {df.shape}")
    print(df.head())

    # Bağımsız değişkenler (X) ve Hedef değişken (y) olarak ayırma
    X = df[['Yas', 'Gelir_BinTL', 'Kredi_Miktari_BinTL', 'Calisma_Suresi_Yil', 'Gecmis_Odemesizlik']].values
    y = df['Kredi_Onay'].values

    # Veriyi Eğitim (%80) ve Test (%20) olarak bölme
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # K-NN algoritması için verileri ölçeklendirme (Standardization)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\nVeriler başarıyla ölçeklendirildi ve eğitime hazır hale getirildi!")
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

if __name__ == "__main__":
    veri_hazirla()