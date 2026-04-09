import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import seaborn as sns
import os

def download_data(ticker="BTC-USD", period="5y"):
    """
    yfinance kullanarak belirtilen kripto para/hisse senedinin geçmiş verilerini indirir.
    """
    print(f"{ticker} verisi indiriliyor ({period})...")
    data = yf.download(ticker, period=period)
    
    # Sadece Close (kapanış) fiyatını kullanıyoruz.
    df = data[['Close']].copy()
    df.dropna(inplace=True)
    return df

def plot_raw_data(df, save_dir="plots"):
    """
    İndirilen ham veriyi görselleştirir ve kaydeder.
    """
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(14, 6))
    plt.plot(df.index, df['Close'], label='BTC-USD Kapanış Fiyatı', color='blue')
    plt.title('Bitcoin (BTC-USD) 5 Yıllık Kapanış Fiyatları')
    plt.xlabel('Tarih')
    plt.ylabel('Fiyat (USD)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "raw_data.png"))
    plt.close()

def split_and_scale_data(df, train_ratio=0.7, val_ratio=0.15):
    """
    Veriyi Train, Validation ve Test olarak zaman sırasına göre böler.
    Ardından Data Leakage olmaması adına sadece Train veri setine göre fit edilmiş 
    MinMaxScaler ile tüm verileri ölçeklendirir.
    """
    dataset = df.values # Numpy array'e çeviriyoruz.
    
    # Veri boyutlarının hesaplanması
    train_size = int(len(dataset) * train_ratio)
    val_size = int(len(dataset) * val_ratio)
    
    # Bölme işlemi
    train_data = dataset[:train_size]
    val_data = dataset[train_size:train_size+val_size]
    test_data = dataset[train_size+val_size:]
    
    print(f"Veri Bölme İşlemi Başarılı: Train={len(train_data)}, Validation={len(val_data)}, Test={len(test_data)}")
    
    # Ölçeklendirme (0 ile 1 arasına sıkıştırma)
    scaler = MinMaxScaler(feature_range=(0, 1))
    
    # YALNIZCA train datasına fit ediyoruz!
    scaled_train = scaler.fit_transform(train_data)
    
    # Val ve Test datasına train'de öğrendiğimiz min-max değerlerini uyguluyoruz.
    scaled_val = scaler.transform(val_data)
    scaled_test = scaler.transform(test_data)
    
    return scaled_train, scaled_val, scaled_test, scaler

def create_lookback_dataset(dataset, look_back=60):
    """
    Zaman serisi verisinden modelin öğrenebileceği X ve y dizilerini oluşturur.
    X: Geriye dönük 'look_back' kadar gün (örneğin 60 gün)
    y: Tahmin edilecek olan gün (örn: 61. gün)
    """
    X, y = [], []
    for i in range(look_back, len(dataset)):
        X.append(dataset[i-look_back:i, 0])
        y.append(dataset[i, 0])
    
    return np.array(X), np.array(y)

if __name__ == "__main__":
    # Test amaçlı main fonksiyonu
    df = download_data()
    print("Veri yapısı:\n", df.head())
    plot_raw_data(df)
    train, val, test, scaler = split_and_scale_data(df)
    
    X_train, y_train = create_lookback_dataset(train, 60)
    print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
