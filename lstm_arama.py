import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import sys
import time
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import StandardScaler
from sqlalchemy import text
from tensorflow import keras

from ayarlar import BOLME_TARIHI, EGITIM_BASLANGIC
from db import engine
from ozellikler import veri_oku
from model_yardimci import sehir_id_bul, sonuclari_kaydet

# ---------- Ayarlar ----------
if len(sys.argv) < 3:
    raise SystemExit("Kullanım: python lstm_arama.py <Sehir> <ufuk> [dene]\n"
                     "Örnek:    python lstm_arama.py Erzurum 24\n"
                     "Deneme:   python lstm_arama.py Erzurum 24 dene  (2 aday, 2 tur, DB'ye yazmaz)")
SEHIR = sys.argv[1]
UFUK = int(sys.argv[2])
DENEME = len(sys.argv) > 3 and sys.argv[3] == "dene"

BATCH = 128
MAX_EPOCH = 2 if DENEME else 20
SABIT_TOHUM = 42
ADAYLAR = [          # (pencere, birim, dropout)
    (48, 64, 0.2),   # şu anki ayar (referans)
    (24, 64, 0.2),
    (72, 64, 0.2),
    (48, 32, 0.2),
    (48, 128, 0.2),
    (48, 64, 0.4),
]
if DENEME:
    ADAYLAR = ADAYLAR[:2]
# -----------------------------

OZELLIKLER = ["pm2_5", "pm10", "no2", "o3", "temp", "humidity",
              "wind_speed", "pressure", "precip"]

egitim_baslangic = EGITIM_BASLANGIC[SEHIR]
yil = egitim_baslangic[:4] if egitim_baslangic else "2018"
MODEL_ADI = f"LSTM ayarli (egitim {yil}+)"
bolme = pd.Timestamp(BOLME_TARIHI)

sehir_id = sehir_id_bul(SEHIR)

if not DENEME:
    with engine.connect() as conn:
        var = conn.execute(
            text("""SELECT COUNT(*) FROM model_runs
                    WHERE model_name = :m AND location_id = :l AND horizon_saat = :u"""),
            {"m": MODEL_ADI, "l": sehir_id, "u": UFUK}).scalar_one()
    if var:
        raise SystemExit(f"'{MODEL_ADI}' bu şehir ve ufuk için zaten kayıtlı, durduruldu (çift kayıt olmasın).")

df = veri_oku(SEHIR)
F = df[OZELLIKLER].copy()
F["saat_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
F["saat_cos"] = np.cos(2 * np.pi * df.index.hour / 24)
F["ay_sin"] = np.sin(2 * np.pi * df.index.month / 12)
F["ay_cos"] = np.cos(2 * np.pi * df.index.month / 12)

# Ölçekleyici SADECE eğitim dönemindeki satırlara uydurulur
olcek_satirlari = F.index < bolme
if egitim_baslangic:
    olcek_satirlari &= F.index >= pd.Timestamp(egitim_baslangic)
F_olcekli = StandardScaler().fit(F[olcek_satirlari]).transform(F).astype("float32")
pm = df["pm2_5"].to_numpy()
print(f"{SEHIR}, {UFUK} saat | {len(ADAYLAR)} aday | en fazla {MAX_EPOCH} tur"
      + (" | DENEME MODU (DB'ye yazılmaz)" if DENEME else ""))


def pencere_verisi(pencere):
    pencereler = sliding_window_view(F_olcekli, (pencere, F_olcekli.shape[1]))[:, 0]
    bitis_idx = np.arange(pencere - 1, len(F))
    bitis_zaman = F.index[bitis_idx]
    y_son = pd.Series(pm).shift(-UFUK).to_numpy()[bitis_idx]
    gecerli = ~np.isnan(y_son)
    egitim = gecerli & ((bitis_zaman + pd.Timedelta(hours=UFUK)) < bolme)
    if egitim_baslangic:
        egitim &= bitis_zaman >= pd.Timestamp(egitim_baslangic)
    test = gecerli & (bitis_zaman >= bolme)
    return (pencereler[egitim], y_son[egitim], pencereler[test], y_son[test],
            bitis_zaman[test] + pd.Timedelta(hours=UFUK))


def model_kur(pencere, birim, dropout):
    keras.utils.set_random_seed(SABIT_TOHUM)
    m = keras.Sequential([
        keras.layers.Input(shape=(pencere, F_olcekli.shape[1])),
        keras.layers.LSTM(birim),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(1),
    ])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return m


sonuclar = []
for pencere, birim, dropout in ADAYLAR:
    X_egitim, y_egitim, _, _, _ = pencere_verisi(pencere)
    y_olcek = StandardScaler().fit(y_egitim.reshape(-1, 1))
    y_o = y_olcek.transform(y_egitim.reshape(-1, 1)).ravel().astype("float32")

    model = model_kur(pencere, birim, dropout)
    durdur = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True)
    t0 = time.time()
    gecmis = model.fit(X_egitim, y_o, validation_split=0.15, epochs=MAX_EPOCH,
                       batch_size=BATCH, callbacks=[durdur], verbose=0)
    sure = time.time() - t0
    val = float(min(gecmis.history["val_loss"]))
    tur = len(gecmis.history["loss"])
    print(f"pencere={pencere:>2}  birim={birim:>3}  dropout={dropout}  |  "
          f"en iyi val_loss {val:.4f}  |  {tur} tur  |  {sure:.0f} sn")
    sonuclar.append({"pencere": pencere, "birim": birim, "dropout": dropout,
                     "val_loss": val, "tur": tur, "sure_sn": round(sure),
                     "model": model, "y_olcek": y_olcek})

# En düşük doğrulama kaybına sahip aday seçilir (TEST verisine bakılmaz)
sonuclar.sort(key=lambda s: s["val_loss"])
en_iyi = sonuclar[0]
print("\nDoğrulama kaybına göre sıralama (düşük = iyi):")
for s in sonuclar:
    print(f"  pencere={s['pencere']:>2} birim={s['birim']:>3} dropout={s['dropout']}  val_loss {s['val_loss']:.4f}")
pd.DataFrame([{k: v for k, v in s.items() if k not in ("model", "y_olcek")} for s in sonuclar]).to_csv(
    f"lstm_arama_{SEHIR}_{UFUK}saat.csv", index=False, encoding="utf-8-sig")

# Seçilen adayı test dönemine YALNIZCA BİR KEZ uygula
_, _, X_test, y_test, hedef_zamanlar = pencere_verisi(en_iyi["pencere"])
tahmin_o = en_iyi["model"].predict(X_test, batch_size=512, verbose=0).ravel()
tahmin = en_iyi["y_olcek"].inverse_transform(tahmin_o.reshape(-1, 1)).ravel()
sapma = float(np.mean(tahmin - y_test))

if DENEME:
    from model_yardimci import metrikleri_hesapla
    rmse, mae, r2 = metrikleri_hesapla(y_test, tahmin)
else:
    params = {"pencere": en_iyi["pencere"], "birim": en_iyi["birim"],
              "dropout": en_iyi["dropout"], "batch": BATCH, "max_epoch": MAX_EPOCH,
              "calisan_epoch": en_iyi["tur"], "val_loss": round(en_iyi["val_loss"], 4),
              "n_aday": len(ADAYLAR), "egitim_baslangic": egitim_baslangic}
    _, rmse, mae, r2 = sonuclari_kaydet(
        MODEL_ADI, sehir_id, UFUK, params, hedef_zamanlar, tahmin, y_test)

with engine.connect() as conn:
    onceki = conn.execute(
        text("""SELECT m.rmse, m.mae, m.r2 FROM model_metrics m
                JOIN model_runs r ON r.id = m.run_id
                WHERE r.model_name LIKE 'LSTM (egitim%' AND r.location_id = :l
                  AND r.horizon_saat = :u ORDER BY r.id DESC LIMIT 1"""),
        {"l": sehir_id, "u": UFUK}).fetchone()

print("\n" + "=" * 66)
print(f"{'Model':<34}{'RMSE':>8}{'MAE':>8}{'R2':>8}{'Sapma':>9}")
if onceki:
    print(f"{'LSTM ayarsız (önceki kayıt)':<34}{onceki[0]:>8.3f}{onceki[1]:>8.3f}{onceki[2]:>8.3f}")
etiket = (f"LSTM seçilen ({en_iyi['pencere']}/{en_iyi['birim']}/{en_iyi['dropout']})")
print(f"{etiket:<34}{rmse:>8.3f}{mae:>8.3f}{r2:>8.3f}{sapma:>+9.2f}")
print("\n" + ("DENEME bitti, veritabanına yazılmadı." if DENEME else "Seçilen model veritabanına yazıldı."))