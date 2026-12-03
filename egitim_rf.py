import time
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from ozellikler import veri_oku, ozellik_uret, zamana_gore_bol
from model_yardimci import sehir_id_bul, sonuclari_kaydet

SEHIR = "Erzurum"
UFUKLAR = [1, 24]            # kaç saat sonrasını tahmin edelim
BOLME_TARIHI = "2025-01-01"  # bu tarihten sonrası TEST

RF_PARAMS = {"n_estimators": 200, "min_samples_leaf": 5, "random_state": 42}

sehir_id = sehir_id_bul(SEHIR)
df = veri_oku(SEHIR)
print(f"{SEHIR}: {len(df)} saatlik veri okundu ({df.index.min()} -> {df.index.max()})")

ozet = []
for ufuk in UFUKLAR:
    X, y = ozellik_uret(df, ufuk)
    X_egitim, X_test, y_egitim, y_test = zamana_gore_bol(X, y, BOLME_TARIHI, ufuk)
    print(f"\n=== {ufuk} saat sonrası | eğitim: {len(X_egitim)} saat, test: {len(X_test)} saat ===")

    hedef_zamanlar = X_test.index + pd.Timedelta(hours=ufuk)

    # 1) Baseline: "ilerideki değer = şimdiki değer"
    _, rmse, mae, r2 = sonuclari_kaydet(
        "Baseline (persistence)", sehir_id, ufuk, {},
        hedef_zamanlar, X_test["pm25_t"], y_test)
    ozet.append((ufuk, "Baseline (persistence)", rmse, mae, r2))

    # 2) Random Forest
    t0 = time.time()
    model = RandomForestRegressor(n_jobs=-1, **RF_PARAMS)
    model.fit(X_egitim, y_egitim)
    tahmin = model.predict(X_test)
    print(f"Random Forest eğitimi: {time.time() - t0:.0f} sn")

    _, rmse, mae, r2 = sonuclari_kaydet(
        "Random Forest", sehir_id, ufuk, RF_PARAMS,
        hedef_zamanlar, tahmin, y_test)
    ozet.append((ufuk, "Random Forest", rmse, mae, r2))

    # En önemli öznitelikler
    onem = sorted(zip(model.feature_importances_, X.columns), reverse=True)[:6]
    print("En önemli öznitelikler:",
          ", ".join(f"{ad} ({deger:.2f})" for deger, ad in onem))

print("\n" + "=" * 62)
print(f"{'Ufuk':<6}{'Model':<26}{'RMSE':>8}{'MAE':>8}{'R2':>8}")
for ufuk, ad, rmse, mae, r2 in ozet:
    print(f"{ufuk:<6}{ad:<26}{rmse:>8.2f}{mae:>8.2f}{r2:>8.3f}")
print("\nSonuçlar veritabanına yazıldı.")