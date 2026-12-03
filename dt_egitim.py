import sys
import time
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.tree import DecisionTreeRegressor
from sqlalchemy import text

from ayarlar import BOLME_TARIHI, EGITIM_BASLANGIC
from db import engine
from ozellikler import veri_oku, ozellik_uret, zamana_gore_bol
from model_yardimci import sehir_id_bul, sonuclari_kaydet, metrikleri_hesapla

# ---------- Ne çalışacak? ----------
# python dt_egitim.py                  -> 3 şehir x 2 ufuk (hepsi)
# python dt_egitim.py dene             -> hızlı deneme (Erzurum 24, DB'ye yazmaz)
# python dt_egitim.py Ankara           -> tek şehir, 2 ufuk
# python dt_egitim.py Ankara 24        -> tek şehir, tek ufuk
arg = sys.argv[1:]
DENEME = len(arg) > 0 and arg[0] == "dene"
if DENEME:
    SEHIRLER, UFUKLAR = ["Erzurum"], [24]
elif len(arg) >= 1:
    SEHIRLER = [arg[0]]
    UFUKLAR = [int(u) for u in arg[1].split(",")] if len(arg) > 1 else [24, 1]
else:
    SEHIRLER, UFUKLAR = ["Erzurum", "Ankara", "Istanbul"], [24, 1]

DT_VARSAYILAN = {"max_depth": 10, "min_samples_leaf": 5, "random_state": 42}   # ilk tahmin
DT_UZAY = {
    "max_depth": [3, 5, 8, 10, 15, 20, None],
    "min_samples_leaf": [1, 2, 5, 10, 20, 50],
    "max_features": [0.3, 0.5, 0.7, 1.0],
}
N_DENEME = 3 if DENEME else 20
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


ozet = []


def isle(model_adi, params, tahmin, sehir, sehir_id, ufuk, hedef_zamanlar, y_test):
    if DENEME:
        rmse, mae, r2 = metrikleri_hesapla(y_test, tahmin)
    else:
        _, rmse, mae, r2 = sonuclari_kaydet(
            model_adi, sehir_id, ufuk, params, hedef_zamanlar, tahmin, y_test)
    print(f"   -> {model_adi}: RMSE {rmse:.3f} | MAE {mae:.3f} | R2 {r2:.3f}")
    ozet.append((sehir, ufuk, model_adi, rmse, mae, r2))


print(("DENEME MODU (DB'ye yazılmaz) | " if DENEME else "") +
      f"şehirler: {SEHIRLER} | ufuklar: {UFUKLAR}")
t_toplam = time.time()

for sehir in SEHIRLER:
    egitim_baslangic = EGITIM_BASLANGIC[sehir]
    yil = egitim_baslangic[:4] if egitim_baslangic else "2018"
    etiket = f"(egitim {yil}+)"
    sehir_id = sehir_id_bul(sehir)
    df = veri_oku(sehir)

    for ufuk in UFUKLAR:
        print(f"\n=== {sehir} | {ufuk} saat ===")
        X, y = ozellik_uret(df, ufuk)
        X_egitim, X_test, y_egitim, y_test = zamana_gore_bol(
            X, y, BOLME_TARIHI, ufuk, egitim_baslangic)
        hedef_zamanlar = X_test.index + pd.Timedelta(hours=ufuk)
        print(f"eğitim: {len(X_egitim)} saat, test: {len(X_test)} saat")
        ortak = dict(sehir=sehir, sehir_id=sehir_id, ufuk=ufuk,
                     hedef_zamanlar=hedef_zamanlar, y_test=y_test)

        # ---- 1) Decision Tree, ilk tahmin ayarları ----
        ad = f"Decision Tree {etiket}"
        if not DENEME and kayitli_mi(ad, sehir_id, ufuk):
            print(f"   atlandı (zaten kayıtlı): {ad}")
        else:
            m = DecisionTreeRegressor(**DT_VARSAYILAN).fit(X_egitim, y_egitim)
            isle(ad, {**DT_VARSAYILAN, "egitim_baslangic": egitim_baslangic},
                 m.predict(X_test), **ortak)

        # ---- 2) Decision Tree, ayarlı (RF aramasıyla aynı yöntem) ----
        ad = f"Decision Tree ayarli {etiket}"
        if not DENEME and kayitli_mi(ad, sehir_id, ufuk):
            print(f"   atlandı (zaten kayıtlı): {ad}")
        else:
            t0 = time.time()
            arama = RandomizedSearchCV(
                DecisionTreeRegressor(random_state=42), DT_UZAY,
                n_iter=N_DENEME, cv=TimeSeriesSplit(n_splits=3, gap=ufuk),
                scoring="neg_root_mean_squared_error", random_state=42, n_jobs=1)
            arama.fit(X_egitim, y_egitim)
            en_iyi = {k: sade(v) for k, v in arama.best_params_.items()}
            print(f"   arama: {time.time() - t0:.0f} sn | en iyi: {en_iyi}")
            params = {**en_iyi, "random_state": 42, "egitim_baslangic": egitim_baslangic,
                      "cv_rmse": round(float(-arama.best_score_), 3), "n_deneme": N_DENEME}
            isle(ad, params, arama.best_estimator_.predict(X_test), **ortak)

print("\n" + "=" * 80)
print(f"{'Şehir':<10}{'Ufuk':<6}{'Model':<36}{'RMSE':>8}{'MAE':>8}{'R2':>8}")
for sehir, ufuk, ad, rmse, mae, r2 in ozet:
    print(f"{sehir:<10}{ufuk:<6}{ad:<36}{rmse:>8.3f}{mae:>8.3f}{r2:>8.3f}")
print(f"\nToplam süre: {(time.time() - t_toplam) / 60:.1f} dk")
print("DENEME bitti, veritabanına yazılmadı." if DENEME
      else "Sonuçlar veritabanına yazıldı. Tüm modellerin özeti için: python ozet_tablo.py")