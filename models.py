import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout

def build_mlp_model(look_back, learning_rate=0.001):
    """
    Çok Katmanlı Perceptron (MLP) Modeli
    
    Açıklama:
    - Zaman serisi verisi normalde 3 boyutludur: [samples, time_steps, features]
    - MLP modeli sadece 2 boyutlu veri beklediğinden veriyi doğrudan Dense katmanlarına besleyeceğiz.
    - Aktivasyon Fonksiyonu (Gizli Katmanlar): ReLU seçilmiştir. Çünkü türevi hesaplamak ucuzdur ve "Vanishing Gradient" problemine karşı dirençlidir.
    - Aktivasyon Fonksiyonu (Çıktı Katmanı): Linear (belirtilmezse varsayılandır). Çünkü bu bir regresyon problemidir.
    - Optimizasyon: Adam Optimizer (Adaptif öğrenme oranı sayesinde hızlı yakınsar).
    - Kayıp Fonksiyonu (Loss): Mean Squared Error (MSE), regresyon problemlerinin standart metriğidir, büyük hataları daha çok cezalandırır.
    """
    model = Sequential([
        # Girdi katmanı boyutu look_back'e (örneğin 60) eşit olacak.
        Dense(64, activation='relu', input_dim=look_back),
        Dropout(0.2), # Overfitting'i önlemek için %20 oranında nöron kapatılır
        Dense(32, activation='relu'),
        Dense(1) # Tek bir sürekli sayısal değer (fiyat) tahmini
    ])
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='mean_squared_error', metrics=['mae'])
    return model

def build_lstm_model(look_back, learning_rate=0.001):
    """
    Uzun Kısa Süreli Bellek (LSTM) Modeli
    
    Açıklama:
    - LSTM dizisel verileri (sequential data) tutmakta çok başarılıdır, geçmiş hafızayı korur.
    - Aktivasyon (LSTM): tanh kullanılması standarttır, verinin -1 ile 1 arasında kalmasını sağlar.
    - Çıktı Katmanı: Regresyon olduğu için Linear aktivasyon (aktivasyonsuz).
    """
    model = Sequential([
        # LSTM input shape => (time_steps, features). Bizim feature sayımız 1 (sadece fiyat).
        LSTM(50, return_sequences=True, input_shape=(look_back, 1)),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(25, activation='relu'),
        Dense(1)
    ])
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='mean_squared_error', metrics=['mae'])
    return model
