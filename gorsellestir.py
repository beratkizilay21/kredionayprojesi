# Dosya Adı: gorsellestir.py
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from model_egit import model_calistir

def sonuclari_gorsellestir():
    print("\n--- 3. Adım: Model Sonuçları Görselleştiriliyor ---")
    
    # Model eğitimi ve tahmin sonuçlarını alıyoruz
    knn, X_test_scaled, y_test, y_pred = model_calistir()

    # Karışıklık Matrisi (Confusion Matrix) Hesaplama
    cm = confusion_matrix(y_test, y_pred)

    # Matplotlib & Seaborn ile Görselleştirme
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Reddedildi (0)', 'Onaylandı (1)'], 
                yticklabels=['Reddedildi (0)', 'Onaylandı (1)'])
    
    plt.title('Banka Kredi Risk Analizi - K-NN Sınıflandırma Matrisi', fontsize=12, fontweight='bold')
    plt.xlabel('Tahmin Edilen Sınıf', fontsize=10)
    plt.ylabel('Gerçek Sınıf', fontsize=10)
    
    # Grafiği ekranda göster
    print("Grafik ekrana getiriliyor...")
    plt.show()

if __name__ == "__main__":
    sonuclari_gorsellestir()