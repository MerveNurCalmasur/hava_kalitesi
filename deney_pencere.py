import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from ozellikler import veri_oku, ozellik_uret, zamana_gore_bol
from model_yardimci import sehir_id_bul, sonuclari_kaydet, metrikleri_hesapla

SEHIR = "Erzurum"
UFUKLAR = [1, 24]
BOLME_TARIHI = "2025-01-01"   # TEST dönemi sabit: bu tarihten sonrası

# (eğitim başlangıcı, veritabanına kaydedilsin mi)
DENEMELER = [
    ("2018-01-01", False),    # referans: zaten kayıtlı, sadece karşılaştırma için
    ("2022-01-01", True),
    ("2023-01-01", True),
]
RF_PARAMS = {"n_estimators": 200, "min_samples_leaf": 5, "random_state": 42}

sehir_id = sehir_id_bul(SEHIR)
df = veri_oku(SEHIR)

sonuclar = []
for ufuk in UFUKLAR:
    X, y = ozellik_uret(df, ufuk)
    X_egitim, X_test, y_egitim, y_test = zamana_gore_bol(X, y, BOLME_TARIHI, ufuk)
    hedef_zamanlar = X_test.index + pd.Timedelta(hours=ufuk)

    for baslangic, kaydet in DENEMELER:
        # Eğitim verisini baslangic tarihinden itibaren al (test aynı kalıyor)
        maske = X_egitim.index >= pd.Timestamp(baslangic)
        Xe, ye = X_egitim[maske], y_egitim[maske]

        model = RandomForestRegressor(n_jobs=-1, **RF_PARAMS)
        model.fit(Xe, ye)
        tahmin = model.predict(X_test)

        ad = f"Random Forest (egitim {baslangic[:4]}+)"
        sapma = float((tahmin - y_test).mean())

        if kaydet:
            params = {**RF_PARAMS, "egitim_baslangic": baslangic}
            _, rmse, mae, r2 = sonuclari_kaydet(
                ad, sehir_id, ufuk, params, hedef_zamanlar, tahmin, y_test)
        else:
            rmse, mae, r2 = metrikleri_hesapla(y_test, tahmin)

        sonuclar.append((ufuk, baslangic[:4], len(Xe), rmse, mae, r2, sapma))
        print(f"{ufuk} saat | egitim {baslangic[:4]}+ | {len(Xe)} satır | RMSE {rmse:.2f}")

print("\n" + "=" * 70)
print(f"{'Ufuk':<6}{'Eğitim':<10}{'Satır':>8}{'RMSE':>8}{'MAE':>8}{'R2':>8}{'Sapma':>9}")
for ufuk, yil, satir, rmse, mae, r2, sapma in sonuclar:
    print(f"{ufuk:<6}{yil + '+':<10}{satir:>8}{rmse:>8.2f}{mae:>8.2f}{r2:>8.3f}{sapma:>+9.2f}")
print("\n2022+ ve 2023+ sonuçları veritabanına yazıldı (2018+ zaten kayıtlıydı).")