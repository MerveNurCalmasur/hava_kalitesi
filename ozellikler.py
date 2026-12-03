import pandas as pd
from sqlalchemy import text
from db import engine

SORGU = text("""
    SELECT a.ts, a.pm2_5, a.pm10, a.no2, a.o3,
           w.temp, w.humidity, w.wind_speed, w.pressure, w.precip
    FROM air_quality_raw a
    JOIN weather_raw w
      ON a.location_id = w.location_id AND a.ts = w.ts
    JOIN locations l ON l.id = a.location_id
    WHERE l.name = :sehir
    ORDER BY a.ts
""")


def veri_oku(sehir):
    """Bir şehrin hava kalitesi + hava durumu verisini DB'den okur."""
    with engine.connect() as conn:
        sonuc = conn.execute(SORGU, {"sehir": sehir})
        df = pd.DataFrame(sonuc.fetchall(), columns=list(sonuc.keys()))
    df["ts"] = pd.to_datetime(df["ts"])
    return df.set_index("ts").astype(float)


def ozellik_uret(df, horizon):
    """Her satır = bir saat. Sütunlar = o saatte bildiğimiz şeyler.
    Hedef = horizon saat sonraki PM2.5."""
    pm = df["pm2_5"]
    X = pd.DataFrame(index=df.index)

    X["pm25_t"] = pm                                  # şu anki PM2.5
    for gecikme in [1, 3, 6, 12, 24]:
        X[f"pm25_lag{gecikme}"] = pm.shift(gecikme)   # geçmiş değerler
    X["pm25_ort6"] = pm.rolling(6).mean()             # son 6 saatin ortalaması
    X["pm25_ort24"] = pm.rolling(24).mean()           # son 24 saatin ortalaması

    for sutun in ["pm10", "no2", "o3", "temp", "humidity",
                  "wind_speed", "pressure", "precip"]:
        X[sutun] = df[sutun]

    hedef_zaman = df.index + pd.Timedelta(hours=horizon)
    X["hedef_saat"] = hedef_zaman.hour                # tahmin edilen saat (0-23)
    X["hedef_ay"] = hedef_zaman.month                 # tahmin edilen ay (1-12)

    y = pm.shift(-horizon).rename("hedef")            # horizon saat sonraki değer
    veri = X.join(y).dropna()
    return veri.drop(columns="hedef"), veri["hedef"]


def zamana_gore_bol(X, y, bolme_tarihi, horizon, egitim_baslangic=None):
    """Eski tarihler eğitim, yeni tarihler test. Rastgele bölme YOK.
    egitim_baslangic verilirse eğitim verisi bu tarihten başlar."""
    bolme = pd.Timestamp(bolme_tarihi)
    # Eğitim örneğinin HEDEFİ de eğitim döneminde kalsın (veri sızıntısı olmasın)
    egitim = (X.index + pd.Timedelta(hours=horizon)) < bolme
    if egitim_baslangic is not None:
        egitim = egitim & (X.index >= pd.Timestamp(egitim_baslangic))
    test = X.index >= bolme
    return X[egitim], X[test], y[egitim], y[test]