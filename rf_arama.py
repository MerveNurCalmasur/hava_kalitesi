import json
import sys
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sqlalchemy import text

from ayarlar import BOLME_TARIHI, EGITIM_BASLANGIC
from db import engine
from ozellikler import veri_oku, ozellik_uret, zamana_gore_bol
from model_yardimci import sehir_id_bul, sonuclari_kaydet, metrikleri_hesapla

# ---------- Ayarlar ----------
if len(sys.argv) < 2:
    raise SystemExit("Kullanım: python rf_arama.py <Sehir> [ufuklar]\n"
                     "Örnek:    python rf_arama.py Erzurum 24")
SEHIR = sys.argv[1]
UFUKLAR = [int(u) for u in sys.argv[2].split(",")] if len(sys.argv) > 2 else [24, 1]
N_DENEME = 15     # kaç farklı ayar kombinasyonu denensin
KATLAR = 3        # zaman serisi çapraz doğrulama kat sayısı
VARSAYILAN = {"n_estimators": 200, "min_samples_leaf": 5, "random_state": 42}
ARAMA_UZAYI = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20, 30],
    "min_samples_leaf": [1, 2, 5, 10, 20],
    "max_features": [0.3, 0.5, 0.7, 1.0],
}
# -----------------------------


def sade(v):
    """numpy sayılarını json'a yazılabilir Python sayılarına çevirir."""
    return v.item() if hasattr(v, "item") else v


def zaten_var(model_adi, sehir_id, ufuk):
    with engine.connect() as conn:
        n = conn.execute(
            text("""SELECT COUNT(*) FROM model_runs
                    WHERE model_name = :m AND location_id = :l AND horizon_saat = :u"""),
            {"m": model_adi, "l": sehir_id, "u": ufuk},
        ).scalar_one()
    return n > 0


egitim_baslangic = EGITIM_BASLANGIC[SEHIR]
yil = egitim_baslangic[:4] if egitim_baslangic else "2018"
MODEL_ADI = f"Random Forest ayarli (egitim {yil}+)"

sehir_id = sehir_id_bul(SEHIR)
df = veri_oku(SEHIR)
print(f"{SEHIR}: {len(df)} saatlik veri okundu. Eğitim başlangıcı: {egitim_baslangic or '2018 (tümü)'}")

ozet = []
for ufuk in UFUKLAR:
    print(f"\n=== {ufuk} saat sonrası ===")
    if zaten_var(MODEL_ADI, sehir_id, ufuk):
        print(f"'{MODEL_ADI}' bu şehir ve ufuk için zaten kayıtlı, atlandı (çift kayıt olmasın).")
        continue

    X, y = ozellik_uret(df, ufuk)
    X_egitim, X_test, y_egitim, y_test = zamana_gore_bol(
        X, y, BOLME_TARIHI, ufuk, egitim_baslangic)
    hedef_zamanlar = X_test.index + pd.Timedelta(hours=ufuk)
    print(f"eğitim: {len(X_egitim)} saat, test: {len(X_test)} saat")

    # 1) Varsayılan RF (sadece karşılaştırma için, veritabanına yazılmaz)
    varsayilan = RandomForestRegressor(n_jobs=-1, **VARSAYILAN).fit(X_egitim, y_egitim)
    tahmin_v = varsayilan.predict(X_test)
    rmse_v, mae_v, r2_v = metrikleri_hesapla(y_test, tahmin_v)
    sapma_v = float(np.mean(tahmin_v - y_test.to_numpy()))
    print(f"Varsayılan RF: RMSE {rmse_v:.3f}")

    # 2) Arama (yalnızca eğitim verisi; gap = ufuk: katlar arasında sızıntı olmasın)
    arama = RandomizedSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        ARAMA_UZAYI, n_iter=N_DENEME,
        cv=TimeSeriesSplit(n_splits=KATLAR, gap=ufuk),
        scoring="neg_root_mean_squared_error",
        random_state=42, n_jobs=1, verbose=1,
    )
    t0 = time.time()
    arama.fit(X_egitim, y_egitim)
    sure = time.time() - t0
    en_iyi = {k: sade(v) if v is not None else None for k, v in arama.best_params_.items()}
    cv_rmse = float(-arama.best_score_)
    print(f"Arama bitti: {sure:.0f} sn. En iyi ayar: {en_iyi}")
    print(f"Çapraz doğrulama RMSE (yalnızca eğitim verisi): {cv_rmse:.3f}")

    # Tüm adayların sonuçları rapora konabilir (Excel'de açılır)
    tablo = pd.DataFrame(arama.cv_results_)[["params", "mean_test_score", "rank_test_score"]]
    tablo["cv_rmse"] = -tablo["mean_test_score"]
    tablo.sort_values("rank_test_score").drop(columns="mean_test_score").to_csv(
        f"rf_arama_{SEHIR}_{ufuk}saat.csv", index=False, encoding="utf-8-sig")

    # 3) En iyi ayarla (tüm eğitim verisiyle yeniden eğitilmiş model) test tahmini
    tahmin_a = arama.best_estimator_.predict(X_test)
    params = {**en_iyi, "random_state": 42, "egitim_baslangic": egitim_baslangic,
              "cv_rmse": round(cv_rmse, 3), "n_deneme": N_DENEME}
    _, rmse_a, mae_a, r2_a = sonuclari_kaydet(
        MODEL_ADI, sehir_id, ufuk, params, hedef_zamanlar, tahmin_a, y_test)
    sapma_a = float(np.mean(tahmin_a - y_test.to_numpy()))

    ozet.append((ufuk, "RF varsayılan", rmse_v, mae_v, r2_v, sapma_v))
    ozet.append((ufuk, "RF ayarlı", rmse_a, mae_a, r2_a, sapma_a))

print("\n" + "=" * 70)
print(f"{'Ufuk':<6}{'Model':<18}{'RMSE':>8}{'MAE':>8}{'R2':>8}{'Sapma':>9}")
for ufuk, ad, rmse, mae, r2, sapma in ozet:
    print(f"{ufuk:<6}{ad:<18}{rmse:>8.3f}{mae:>8.3f}{r2:>8.3f}{sapma:>+9.2f}")
print("\nAyarlı model veritabanına yazıldı. Aday ayarların listesi rf_arama_*.csv dosyasında.")