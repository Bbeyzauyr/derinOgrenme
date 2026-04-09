# Bitcoin (BTC) Fiyat Tahmini Derin Öğrenme Projesi

Bu proje, Bitcoin'in fiyat hareketlerini geçmiş verilerine dayanarak derin öğrenme modelleri (MLP ve LSTM) ile tahmin etmeyi amaçlayan akademik/mühendislik düzeyinde bir makine öğrenmesi uygulamasıdır.

## Proje Yapısı

- `data_prep.py`: Veri indirme (yfinance), temizleme, bölme (Train/Val/Test) ve ölçeklendirme (MinMaxScaler) süreçlerini yönetir.
- `models.py`: Projenin temel taşları olan Çok Katmanlı Perceptron (MLP) ve Uzun Kısa Süreli Bellek (LSTM) ağlarının mimarilerini barındırır.
- `train.py`: Modelleri eğitir, hiperparametre analizi yapar, `results` klasörüne performans metriklerini ve görsel analiz sonuçlarını (Overfitting / Tahmin vs Gerçek) kaydeder.
- `requirements.txt`: Projenin bağımlılıklarını içerir.

## Kurulum ve Çalıştırma Talimatları

1. **Gereksinimleri Yükleyin:**
   Bilgisayarınızda Python yüklü olduğundan emin olun. Daha sonra aşağıdaki komutla gerekli kütüphaneleri indirin:
   ```bash
   pip install -r requirements.txt
   ```

2. **Kodu Çalıştırın:**
   Ana çalıştırılabilir dosyamız train.py dosyasıdır. Terminal veya komut satırından çalıştırarak veri indirme, model eğitimi ve analiz süreçlerini başlatın:
   ```bash
   python train.py
   ```

3. **Sonuçları İnceleyin:**
   Program başarıyla tamamlandıktan sonra, otomatik olarak oluşturulacak olan `results/` klasörü içerisinde şu çıktılar yer alacaktır:
   - `raw_data.png`: İndirilen BTC verisinin görseli.
   - `MLP_learning_curve.png` & `LSTM_learning_curve.png`: Modellerin overfitting analizleri için öğrenme eğrileri.
   - `MLP_predictions.png` & `LSTM_predictions.png`: Test setinde gerçek ve modelin tahmin ettiği fiyatların karşılaştırması.
   - `model_comparison.csv`: İki modelin RMSE, MAE ve R2 metriklerinin yer aldığı dosya.
