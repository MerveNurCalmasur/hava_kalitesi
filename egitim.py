import sys
import time
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from ayarlar import BOLME_TARIHI, EGITIM_BASLANGIC
from ozellikler import veri_oku, ozellik_uret, zamana_gore_bol
from model_yardimci import sehir_id_bul, sonuclari_kaydet

# ---------- Ayarlar komut satırından gelir ----------
if len(sys.argv) < 3:
    raise SystemExit(
        'Kullanım: python egitim.py <Sehir> "<modeller>"\n'
        'Örnek:    python egitim.py Ankara "baseline,rf,svr"'
    )
SEHIR = sys.argv[1]
MODELLER = sys.argv[2].split(",")   # seçenekler: baseline, rf, svr
UFUKLAR = [24, 1]
MAX_EGITIM_SATIRI = None            # SVR çok yavaşsa örn. 15000 yaz
# -----------------------------------------------------

RF_PARAMS = {"n_estimators": 200, "min_samples_leaf": 5, "random_state": 42}
SVR_PARAMS = {"kernel": "rbf", "C": 10, "epsilon": 0.1, "gamma": "scale"}


def svr_modeli():
    # SVR ölçeklemeye çok duyarlıdır: hem öznitelikleri hem hedefi ölçekliyoruz.
    # Ölçekleyici sadece eğitim verisine "fit" edilir (test verisi sızmaz).
    cekirdek = make_pipeline(StandardScaler(), SVR(**SVR_PARAMS))
    return TransformedTargetRegressor(regressor=cekirdek, transformer=StandardScaler())


def kaydet(ad, params, tahmin, ufuk, sehir_id, hedef_zamanlar, y_test, ozet):
    _, rmse, mae, r2 = sonuclari_kaydet(
        ad, sehir_id, ufuk, params, hedef_zamanlar, tahmin, y_test)
    sapma = float(np.mean(np.asarray(tahmin) - y_test.to_numpy()))
    ozet.append((ufuk, ad, rmse, mae, r2, sapma))


egitim_baslangic = EGITIM_BASLANGIC[SEHIR]
etiket = f" (egitim {egitim_baslangic[:4]}+)" if egitim_baslangic else ""

sehir_id = sehir_id_bul(SEHIR)
df = veri_oku(SEHIR)
print(f"{SEHIR}: {len(df)} saatlik veri okundu. Eğitim başlangıcı: {egitim_baslangic or '2018 (tümü)'}")

ozet = []
for ufuk in UFUKLAR:
    X, y = ozellik_uret(df, ufuk)
    X_egitim, X_test, y_egitim, y_test = zamana_gore_bol(
        X, y, BOLME_TARIHI, ufuk, egitim_baslangic)
    hedef_zamanlar = X_test.index + pd.Timedelta(hours=ufuk)
    print(f"\n=== {ufuk} saat sonrası | eğitim: {len(X_egitim)} saat, test: {len(X_test)} saat ===")

    if "baseline" in MODELLER:
        kaydet("Baseline (persistence)", {}, X_test["pm25_t"],
               ufuk, sehir_id, hedef_zamanlar, y_test, ozet)

    if "rf" in MODELLER:
        t0 = time.time()
        model = RandomForestRegressor(n_jobs=-1, **RF_PARAMS)
        model.fit(X_egitim, y_egitim)
        tahmin = model.predict(X_test)
        print(f"Random Forest: {time.time() - t0:.0f} sn")
        params = {**RF_PARAMS, "egitim_baslangic": egitim_baslangic}
        kaydet(f"Random Forest{etiket}", params, tahmin,
               ufuk, sehir_id, hedef_zamanlar, y_test, ozet)

    if "svr" in MODELLER:
        Xe, ye = X_egitim, y_egitim
        if MAX_EGITIM_SATIRI:
            Xe, ye = Xe.iloc[-MAX_EGITIM_SATIRI:], ye.iloc[-MAX_EGITIM_SATIRI:]
        print(f"SVR eğitimi başladı ({len(Xe)} satır)... bu birkaç dakika sürebilir.")
        t0 = time.time()
        model = svr_modeli()
        model.fit(Xe, ye)
        print(f"SVR eğitim bitti: {time.time() - t0:.0f} sn. Test tahmini yapılıyor...")
        tahmin = model.predict(X_test)
        print(f"SVR toplam: {time.time() - t0:.0f} sn")
        params = {**SVR_PARAMS, "egitim_baslangic": egitim_baslangic, "egitim_satiri": len(Xe)}
        kaydet(f"SVR{etiket}", params, tahmin,
               ufuk, sehir_id, hedef_zamanlar, y_test, ozet)

print("\n" + "=" * 72)
print(f"{'Ufuk':<6}{'Model':<28}{'RMSE':>8}{'MAE':>8}{'R2':>8}{'Sapma':>9}")
for ufuk, ad, rmse, mae, r2, sapma in sorted(ozet):
    print(f"{ufuk:<6}{ad:<28}{rmse:>8.2f}{mae:>8.2f}{r2:>8.3f}{sapma:>+9.2f}")
print("\nSonuçlar veritabanına yazıldı.")