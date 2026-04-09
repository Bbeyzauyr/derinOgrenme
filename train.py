import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.callbacks import EarlyStopping

from data_prep import download_data, plot_raw_data, split_and_scale_data, create_lookback_dataset
from models import build_mlp_model, build_lstm_model

# Sonuçları kaydedeceğimiz ana klasör
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

def plot_learning_curve(history, model_name):
    """Eğitim ve doğrulama kayıplarını çizerek overfitting analizi yapar."""
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(f'{model_name} - Öğrenme Eğrisi (Learning Curve)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(RESULTS_DIR, f"{model_name}_learning_curve.png"))
    plt.close()

def plot_predictions(y_true, y_pred, model_name):
    """Gerçek veriler ile modelin tahmin ettiği verileri karşılaştırır."""
    plt.figure(figsize=(14, 6))
    plt.plot(y_true, color='blue', label='Gerçek BTC Fiyatı')
    plt.plot(y_pred, color='red', label=f'{model_name} Tahmini')
    plt.title(f'{model_name} - Gerçek vs Tahmin (Test Seti)')
    plt.xlabel('Zaman')
    plt.ylabel('Fiyat (Scale Edilmiş Formattan Orijinale Döndürülmüş)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(RESULTS_DIR, f"{model_name}_predictions.png"))
    plt.close()

def evaluate_model(y_true, y_pred, model_name):
    """Test seti üzerinde performans metriklerini hesaplar."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    print(f"\n--- {model_name} Performansı ---")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAE: {mae:.2f}")
    print(f"R2 Score: {r2:.4f}")
    
    return {"RMSE": rmse, "MAE": mae, "R2": r2}

def main():
    LOOK_BACK = 60
    EPOCHS = 50
    BATCH_SIZE = 32
    
    # 1. Veri Hazırlığı
    df = download_data(ticker="BTC-USD", period="5y")
    plot_raw_data(df, save_dir=RESULTS_DIR)
    
    scaled_train, scaled_val, scaled_test, scaler = split_and_scale_data(df, train_ratio=0.7, val_ratio=0.15)
    
    X_train, y_train = create_lookback_dataset(scaled_train, LOOK_BACK)
    X_val, y_val = create_lookback_dataset(scaled_val, LOOK_BACK)
    X_test, y_test = create_lookback_dataset(scaled_test, LOOK_BACK)
    
    # MLP veri şekli = [samples, features]
    X_train_mlp = X_train.reshape((X_train.shape[0], X_train.shape[1]))
    X_val_mlp = X_val.reshape((X_val.shape[0], X_val.shape[1]))
    X_test_mlp = X_test.reshape((X_test.shape[0], X_test.shape[1]))
    
    # LSTM veri şekli = [samples, time_steps, features]
    X_train_lstm = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_val_lstm = X_val.reshape((X_val.shape[0], X_val.shape[1], 1))
    X_test_lstm = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
    
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    # 2. Deneysel Çalışmalar: Hiperparametre Analizi (Batch Size denemesi yapalım)
    print("\n[Deneysel Analiz] Farklı Batch Size değerleri MLP üzerinde test ediliyor...")
    test_batches = [16, 64]
    for b_size in test_batches:
        print(f"\nBatch Size = {b_size} deneniyor...")
        temp_model = build_mlp_model(LOOK_BACK)
        history_temp = temp_model.fit(X_train_mlp, y_train, epochs=10, batch_size=b_size, validation_data=(X_val_mlp, y_val), verbose=0)
        temp_loss = history_temp.history['val_loss'][-1]
        print(f"Batch Size: {b_size} -> Final Val Loss: {temp_loss:.5f}")
    
    # 3. Model A Eğitimi (MLP)
    print("\n--- Model A: MLP Eğitimi Başlıyor ---")
    mlp_model = build_mlp_model(LOOK_BACK)
    mlp_history = mlp_model.fit(
        X_train_mlp, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val_mlp, y_val),
        callbacks=[early_stop],
        verbose=1
    )
    plot_learning_curve(mlp_history, "MLP")
    
    # MLP Tahmin
    mlp_preds_scaled = mlp_model.predict(X_test_mlp)
    mlp_preds = scaler.inverse_transform(mlp_preds_scaled) # Gerçek fiyata geri döndürüyoruz
    y_test_unscaled = scaler.inverse_transform(y_test.reshape(-1, 1))
    
    eval_mlp = evaluate_model(y_test_unscaled, mlp_preds, "MLP_Model")
    plot_predictions(y_test_unscaled, mlp_preds, "MLP")

    # 4. Model B Eğitimi (LSTM)
    print("\n--- Model B: LSTM Eğitimi Başlıyor ---")
    lstm_model = build_lstm_model(LOOK_BACK)
    lstm_history = lstm_model.fit(
        X_train_lstm, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val_lstm, y_val),
        callbacks=[early_stop],
        verbose=1
    )
    plot_learning_curve(lstm_history, "LSTM")
    
    # LSTM Tahmin
    lstm_preds_scaled = lstm_model.predict(X_test_lstm)
    lstm_preds = scaler.inverse_transform(lstm_preds_scaled)
    
    eval_lstm = evaluate_model(y_test_unscaled, lstm_preds, "LSTM_Model")
    plot_predictions(y_test_unscaled, lstm_preds, "LSTM")
    
    # Kıyaslama Tablosunu Kaydetme
    comparison_df = pd.DataFrame([eval_mlp, eval_lstm], index=["MLP", "LSTM"])
    comparison_df.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"))
    print("\nModel Kıyaslama Tablosu:")
    print(comparison_df)
    
    print("\nTüm testler bitti. Metrikler ve grafikler 'results' klasörüne kaydedildi.")

if __name__ == "__main__":
    main()
