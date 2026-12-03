import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # TensorFlow'un gereksiz bilgi mesajlarını gizle

import sys
import time
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

from ayarlar import BOLME_TARIHI, EGITIM_BASLANGIC
from ozellikler import veri_oku
from model_yardimci import sehir_id_bul, sonuclari_kaydet, metrikleri_hesapla

# ---------- Ayarlar ----------
if len(sys.argv) < 2:
    raise SystemExit("Kullanım: python lstm.py <Sehir> [ufuklar] [dene]\n"
                     "Örnek:    python lstm.py Erzurum 24\n"
                     "Deneme:   python lstm.py Erzurum 24 dene   (2 tur, DB'ye yazmaz)")
SEHIR = sys.argv[1]
UFUKLAR = [int(u) for u in sys.argv[2].split(",")] if len(sys.argv) > 2 else [24, 1]
DENEME = len(sys.argv) > 3 and sys.argv[3] == "dene"

PENCERE = 48        # model son 48 saate bakar
BIRIM = 64          # LSTM katmanındaki hücre sayısı
MAX_EPOCH = 2 if DENEME else 30   # en fazla kaç tur (erken durdurma daha önce kesebilir)
BATCH = 128
SABIT_TOHUM = 42
# -----------------------------

OZELLIKLER = ["pm2_5", "pm10", "no2", "o3", "temp", "humidity",
              "wind_speed", "pressure", "precip"]


def ozellik_matrisi(df):
    F = df[OZELLIKLER].copy()
    saat, ay = df.index.hour, df.index.month
    F["saat_sin"] = np.sin(2 * np.pi * saat / 24)
    F["saat_cos"] = np.cos(2 * np.pi * saat / 24)
    F["ay_sin"] = np.sin(2 * np.pi * ay / 12)
    F["ay_cos"] = np.cos(2 * np.pi * ay / 12)
    return F


egitim_baslangic = EGITIM_BASLANGIC[SEHIR]
etiket = f" (egitim {egitim_baslangic[:4]}+)" if egitim_baslangic else ""
bolme = pd.Timestamp(BOLME_TARIHI)

sehir_id = sehir_id_bul(SEHIR)
df = veri_oku(SEHIR)
F = ozellik_matrisi(df)
print(f"{SEHIR}: {len(df)} saatlik veri okundu. Eğitim başlangıcı: {egitim_baslangic or '2018 (tümü)'}")
if DENEME:
    print(">>> DENEME MODU: 2 tur eğitilecek, sonuç veritabanına YAZILMAYACAK <<<")

# Ölçekleyici SADECE eğitim dönemindeki satırlara uydurulur (test verisi sızmaz)
olcek_satirlari = F.index < bolme
if egitim_baslangic:
    olcek_satirlari &= F.index >= pd.Timestamp(egitim_baslangic)
ozellik_olcek = StandardScaler().fit(F[olcek_satirlari])
F_olcekli = ozellik_olcek.transform(F).astype("float32")
pm = df["pm2_5"].to_numpy()

# Her pencere = art arda 48 saatlik öznitelik dizisi, pencerenin bittiği satıra göre etiketlenir
pencereler = sliding_window_view(F_olcekli, (PENCERE, F_olcekli.shape[1]))[:, 0]
bitis_idx = np.arange(PENCERE - 1, len(F))
bitis_zaman = F.index[bitis_idx]

ozet = []
for ufuk in UFUKLAR:
    print(f"\n=== {ufuk} saat sonrası ===")
    y_son = pd.Series(pm).shift(-ufuk).to_numpy()[bitis_idx]
    gecerli = ~np.isnan(y_son)

    egitim_mask = gecerli & ((bitis_zaman + pd.Timedelta(hours=ufuk)) < bolme)
    if egitim_baslangic:
        egitim_mask &= bitis_zaman >= pd.Timestamp(egitim_baslangic)
    test_mask = gecerli & (bitis_zaman >= bolme)

    X_egitim, y_egitim = pencereler[egitim_mask], y_son[egitim_mask]
    X_test, y_test = pencereler[test_mask], y_son[test_mask]
    hedef_zamanlar = bitis_zaman[test_mask] + pd.Timedelta(hours=ufuk)
    print(f"eğitim: {len(X_egitim)} örnek, test: {len(X_test)} örnek")

    # Hedefi de ölçekliyoruz (sadece eğitim verisinden)
    y_olcek = StandardScaler().fit(y_egitim.reshape(-1, 1))
    y_egitim_o = y_olcek.transform(y_egitim.reshape(-1, 1)).ravel().astype("float32")

    keras.utils.set_random_seed(SABIT_TOHUM)
    model = keras.Sequential([
        keras.layers.Input(shape=(PENCERE, F_olcekli.shape[1])),
        keras.layers.LSTM(BIRIM),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")

    # Doğrulama kaybı 4 tur üst üste iyileşmezse dur, en iyi turun ağırlıklarına dön
    durdur = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True)

    t0 = time.time()
    gecmis = model.fit(
        X_egitim, y_egitim_o,
        validation_split=0.15,      # eğitim verisinin en SON %15'i (zaman sırasıyla)
        epochs=MAX_EPOCH, batch_size=BATCH,
        callbacks=[durdur], verbose=2)
    tur = len(gecmis.history["loss"])
    print(f"LSTM eğitimi: {time.time() - t0:.0f} sn, {tur} tur "
          f"(tur başına ortalama {(time.time() - t0) / tur:.0f} sn)")

    tahmin_o = model.predict(X_test, batch_size=512, verbose=0).ravel()
    tahmin = y_olcek.inverse_transform(tahmin_o.reshape(-1, 1)).ravel()

    if DENEME:
        rmse, mae, r2 = metrikleri_hesapla(y_test, tahmin)
        print("DENEME modu: sonuç veritabanına YAZILMADI.")
    else:
        params = {
            "pencere": PENCERE, "birim": BIRIM, "dropout": 0.2, "batch": BATCH,
            "max_epoch": MAX_EPOCH, "calisan_epoch": tur,
            "egitim_baslangic": egitim_baslangic, "egitim_satiri": int(len(X_egitim)),
        }
        _, rmse, mae, r2 = sonuclari_kaydet(
            f"LSTM{etiket}", sehir_id, ufuk, params, hedef_zamanlar, tahmin, y_test)
    sapma = float(np.mean(tahmin - y_test))
    ozet.append((ufuk, f"LSTM{etiket}", rmse, mae, r2, sapma))

print("\n" + "=" * 72)
print(f"{'Ufuk':<6}{'Model':<28}{'RMSE':>8}{'MAE':>8}{'R2':>8}{'Sapma':>9}")
for ufuk, ad, rmse, mae, r2, sapma in ozet:
    print(f"{ufuk:<6}{ad:<28}{rmse:>8.2f}{mae:>8.2f}{r2:>8.3f}{sapma:>+9.2f}")
print("\n" + ("DENEME bitti, veritabanına yazılmadı." if DENEME else "Sonuçlar veritabanına yazıldı."))