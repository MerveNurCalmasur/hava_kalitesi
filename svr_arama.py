import sys
import time
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sqlalchemy import text

from ayarlar import BOLME_TARIHI, EGITIM_BASLANGIC
from db import engine
from ozellikler import veri_oku, ozellik_uret, zamana_gore_bol
from model_yardimci import sehir_id_bul, sonuclari_kaydet, metrikleri_hesapla

# ---------- Ne çalışacak? ----------
# python svr_arama.py                  -> 3 şehir x 2 ufuk (hepsi)
# python svr_arama.py dene             -> hızlı deneme (Erzurum 24, DB'ye yazmaz)
# python svr_arama.py Ankara           -> tek şehir, 2 ufuk
# python svr_arama.py Ankara 24        -> tek şehir, tek ufuk
arg = sys.argv[1:]
DENEME = len(arg) > 0 and arg[0] == "dene"
if DENEME:
    SEHIRLER, UFUKLAR = ["Erzurum"], [24]
elif len(arg) >= 1:
    SEHIRLER = [arg[0]]
    UFUKLAR = [int(u) for u in arg[1].split(",")] if len(arg) > 1 else [24, 1]
else:
    SEHIRLER, UFUKLAR = ["Erzurum", "Ankara", "Istanbul"], [24, 1]

SVR_UZAY = {
    "regressor__svr__C": [1, 3, 10, 30, 100],
    "regressor__svr__epsilon": [0.02, 0.05, 0.1, 0.2],
    "regressor__svr__gamma": [0.01, 0.03, 0.06, 0.1],
}
N_DENEME = 3 if DENEME else 10
ADIM = 6 if DENEME else 3                  # aramada eğitim satırlarının her ADIM'ıncısı kullanılır
SON_EGITIM_SATIRI = 5000 if DENEME else None   # deneme modunda son eğitim de küçük
# -----------------------------------


def sade(v):
    return v.item() if hasattr(v, "item") else v


def kayitli_mi(model_adi, sehir_id, ufuk):
    with engine.connect() as conn:
        n = conn.execute(
            text("""SELECT COUNT(*) FROM model_runs
                    WHERE model_name = :m AND location_id = :l AND horizon_saat = :u"""),
            {"m": model_adi, "l": sehir_id, "u": ufuk}).scalar_one()
    return n > 0


def svr_kur(**p):
    # Hem öznitelikler hem hedef ölçeklenir; ölçekleyici sadece eğitim verisine uydurulur
    cekirdek = make_pipeline(StandardScaler(), SVR(kernel="rbf", **p))
    return TransformedTargetRegressor(regressor=cekirdek, transformer=StandardScaler())


print(("DENEME MODU (DB'ye yazılmaz) | " if DENEME else "") +
      f"şehirler: {SEHIRLER} | ufuklar: {UFUKLAR}")
t_toplam = time.time()
ozet = []

for sehir in SEHIRLER:
    egitim_baslangic = EGITIM_BASLANGIC[sehir]
    yil = egitim_baslangic[:4] if egitim_baslangic else "2018"
    etiket = f"(egitim {yil}+)"
    ad = f"SVR ayarli {etiket}"
    sehir_id = sehir_id_bul(sehir)
    df = veri_oku(sehir)

    for ufuk in UFUKLAR:
        print(f"\n=== {sehir} | {ufuk} saat ===")
        if not DENEME and kayitli_mi(ad, sehir_id, ufuk):
            print(f"   atlandı (zaten kayıtlı): {ad}")
            continue

        X, y = ozellik_uret(df, ufuk)
        X_egitim, X_test, y_egitim, y_test = zamana_gore_bol(
            X, y, BOLME_TARIHI, ufuk, egitim_baslangic)
        hedef_zamanlar = X_test.index + pd.Timedelta(hours=ufuk)
        print(f"eğitim: {len(X_egitim)} saat, test: {len(X_test)} saat")

        # Arama: hızlı olsun diye eğitim satırlarının her ADIM'ıncısı (zaman sırası korunur)
        Xa, ya = X_egitim.iloc[::ADIM], y_egitim.iloc[::ADIM]
        bosluk = max(1, int(np.ceil(ufuk / ADIM)))
        t0 = time.time()
        arama = RandomizedSearchCV(
            svr_kur(), SVR_UZAY, n_iter=N_DENEME,
            cv=TimeSeriesSplit(n_splits=3, gap=bosluk),
            scoring="neg_root_mean_squared_error", random_state=42, n_jobs=1)
        arama.fit(Xa, ya)
        p = {k.split("__")[-1]: sade(v) for k, v in arama.best_params_.items()}
        cv_rmse = round(float(-arama.best_score_), 3)
        print(f"   arama ({len(Xa)} satır alt örnek): {time.time() - t0:.0f} sn | en iyi: {p}")

        # Seçilen ayarla TÜM eğitim verisinde son eğitim
        Xe, ye = X_egitim, y_egitim
        if SON_EGITIM_SATIRI:
            Xe, ye = Xe.iloc[-SON_EGITIM_SATIRI:], ye.iloc[-SON_EGITIM_SATIRI:]
        t0 = time.time()
        model = svr_kur(**p).fit(Xe, ye)
        print(f"   son eğitim ({len(Xe)} satır): {time.time() - t0:.0f} sn")
        tahmin = model.predict(X_test)

        if DENEME:
            rmse, mae, r2 = metrikleri_hesapla(y_test, tahmin)
        else:
            params = {**p, "kernel": "rbf", "egitim_baslangic": egitim_baslangic,
                      "egitim_satiri": int(len(Xe)), "arama_alt_ornek_adimi": ADIM,
                      "cv_rmse_alt_ornek": cv_rmse, "n_deneme": N_DENEME}
            _, rmse, mae, r2 = sonuclari_kaydet(
                ad, sehir_id, ufuk, params, hedef_zamanlar, tahmin, y_test)
        print(f"   -> {ad}: RMSE {rmse:.3f} | MAE {mae:.3f} | R2 {r2:.3f}")
        ozet.append((sehir, ufuk, p, rmse, mae, r2))

print("\n" + "=" * 86)
print(f"{'Şehir':<10}{'Ufuk':<6}{'C':>6}{'epsilon':>9}{'gamma':>8}{'RMSE':>9}{'MAE':>8}{'R2':>8}")
for sehir, ufuk, p, rmse, mae, r2 in ozet:
    print(f"{sehir:<10}{ufuk:<6}{p['C']:>6}{p['epsilon']:>9}{p['gamma']:>8}"
          f"{rmse:>9.3f}{mae:>8.3f}{r2:>8.3f}")
print(f"\nToplam süre: {(time.time() - t_toplam) / 60:.1f} dk")
print("DENEME bitti, veritabanına yazılmadı." if DENEME
      else "Sonuçlar veritabanına yazıldı. Tüm modellerin özeti için: python ozet_tablo.py")