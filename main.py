#1. veri işleme kütüphanelerini ekleme 
import subprocess
import pandas as pd 
import numpy as np 

#2. veri görselleştirme kütüphanelerini ekleme 
import seaborn as sns 
import matplotlib.pyplot as plt 

#3. Veri Ön İşleme ve model seçme kütüphanelerini ekleme 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from xgboost import XGBRegressor


#4. makine öğrenmesi modellerini ekleme (regresyon) 
from sklearn.ensemble import RandomForestRegressor

#5.model değerlendirme kütüphanelerini ekleme
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score


#veri analizi 

df = pd.read_csv("global_urban_heat_island_2015_2025.csv")
#print(df.head())   #verinin ilk 5 satırına baktık ve düzgün yüklenmiş
#print(df.describe()) #verileri açıklar


"""
--------------Çıkarımlar--------------
1.)Çıktımıza göre 33 satırda ölüm oranı verisi eksik. 
2.)pop_density_km2 kolonunda %75'lik dilime baktığımızda şehirlerin nüfus yoğunluğu 10.431'lerde gezinirken
maksimum değer (max) bir anda 71.263'e fırlamış yani outlier değer olduğunu tespit ettik.
--------------------------------------
"""

#veri ön işleme 
#1.Sadece 'heat_mortality_per_100k' sütununda boşluk olan satırları sil
#df.dropna(subset=['heat_mortality_per_100k'],inplace=True)


# Veri setinin yeni boyutunu kontrol edelim (517 satır kalmalı)
#print(f"Temizlik sonrası veri seti boyutu: {df.shape}")



# 1. Hedef Değişken (y) ve Özelliklerin (X) Ayrılması
y = df['heat_mortality_per_100k']

# Modelin ezber yapmasını önlemek için kimlik (şehir, ülke, yıl) bilgilerini çıkarıyoruz
X = df.drop(['city', 'country', 'year', 'heat_mortality_per_100k'], axis=1)

# 2. Kategorik Veriyi Sayısallaştırma (One-Hot Encoding)
# climate_zone sütunundaki metinleri 0 ve 1'lere çeviriyoruz
X = pd.get_dummies(X, columns=['climate_zone'], drop_first=True)

# 3. Veriyi Eğitim (%70) , Test (%15) ve Validation(%15) Olarak Bölme


# İlk Bölme: %70 Eğitim, %30 Geçici (Validation + Test için)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42)
# İkinci Bölme: %30'luk geçici veriyi tam ikiye bölüyoruz (%15 Validation, %15 Test)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42)

# 4. Ölçeklendirme (Scaling)
scaler = StandardScaler()

# Scaler SADECE eğitim verisinden öğrenir (fit) ve dönüştürür (transform)
X_train_scaled = scaler.fit_transform(X_train)

# Validation ve Test verileri sadece dönüştürülür 
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print(f"Eğitim (Train) verisi: {X_train_scaled.shape[0]} satır (%70)")
print(f"Doğrulama (Validation) verisi: {X_val_scaled.shape[0]} satır (%15)")
print(f"Test (Test) verisi: {X_test_scaled.shape[0]} satır (%15)")


# Modeli Tanımlama ve Eğitme
# XGBoost'u kuruyoruz. Öğrenme oranını (learning_rate) ve ağaç sayısını belirliyoruz.
model = XGBRegressor(n_estimators=1000, learning_rate=0.05, random_state=42)


# Modeli eğitiyoruz. eval_set olarak validation (doğrulama) verisini veriyoruz.
# early_stopping_rounds=50 ile model 50 tur boyunca iyileşmezse eğitimi durduracak.
model.fit(
    X_train_scaled, y_train,
    eval_set=[(X_val_scaled, y_val)],
    early_stopping_rounds=50,
    verbose=False
)

# Test Seti Üzerinde Tahmin 
y_pred = model.predict(X_test_scaled)

#Model Başarısını Ölçme
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("--- MODEL BAŞARI METRİKLERİ ---")
print(f"MAE (Ortalama Mutlak Hata): {mae:.2f}")
print(f"RMSE (Kök Ortalama Kare Hata): {rmse:.2f}")
print(f"R² (Açıklanan Varyans Oranı): {r2:.2f}")


# 4. GÖRSELLEŞTİRME AŞAMASI

plt.figure(figsize=(16, 6))

# Grafik 1: Gerçek ve Tahmin Edilen Değerlerin Karşılaştırması
plt.subplot(1, 2, 1)
sns.scatterplot(x=y_test, y=y_pred, alpha=0.7, color='blue')
# Kusursuz tahmin çizgisini (y=x) çiziyoruz
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title('Gerçek vs Tahmin Edilen Ölüm Oranları')
plt.xlabel('Gerçek Değerler')
plt.ylabel('Modelin Tahminleri')

# Grafik 2: Özellik Önemi (Hangi değişken daha etkili?)
plt.subplot(1, 2, 2)
# X dataframe'inin sütun isimlerini alıyoruz (Ölçeklenmiş veride isimler kaybolur)
feature_names = X.columns
importances = model.feature_importances_

# Önem derecesine göre sıralamak için bir DataFrame oluşturuyoruz
feat_imp_df = pd.DataFrame({'Özellik': feature_names, 'Önem': importances})
feat_imp_df = feat_imp_df.sort_values(by='Önem', ascending=False)

sns.barplot(x='Önem', y='Özellik', data=feat_imp_df, palette='viridis')
plt.title('Özellik Önemi (Feature Importance)')
plt.xlabel('Etki Puanı')
plt.ylabel('Değişkenler')

plt.tight_layout()
plt.show()