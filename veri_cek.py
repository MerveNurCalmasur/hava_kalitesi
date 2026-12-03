import time
import requests
from sqlalchemy import text
from db import engine

# locations tablosundaki 'name' ile birebir aynı olmalı.
# Erzurum'un verisi zaten yüklü olduğu için listede yok.
SEHIRLER = ["Ankara", "Istanbul"]
BASLANGIC_YILI = 2018
BITIS_TARIHI = "2026-11-19"   # arşiv verisi gecikmeli gelir, bugünden ~1 hafta öncesi

HAVA_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
HAVA_DEGISKENLER = {            # API adı : tablodaki sütun adı
    "pm2_5": "pm2_5",
    "pm10": "pm10",
    "nitrogen_dioxide": "no2",
    "ozone": "o3",
}

DURUM_URL = "https://archive-api.open-meteo.com/v1/archive"
DURUM_DEGISKENLER = {
    "temperature_2m": "temp",
    "relative_humidity_2m": "humidity",
    "wind_speed_10m": "wind_speed",
    "surface_pressure": "pressure",
    "precipitation": "precip",
}

SQL_HAVA = text("""
    INSERT INTO air_quality_raw (location_id, ts, pm2_5, pm10, no2, o3)
    VALUES (:location_id, :ts, :pm2_5, :pm10, :no2, :o3)
    ON CONFLICT (location_id, ts) DO NOTHING
""")

SQL_DURUM = text("""
    INSERT INTO weather_raw (location_id, ts, temp, humidity, wind_speed, pressure, precip)
    VALUES (:location_id, :ts, :temp, :humidity, :wind_speed, :pressure, :precip)
    ON CONFLICT (location_id, ts) DO NOTHING
""")


def sehri_oku(sehir):
    with engine.connect() as conn:
        satir = conn.execute(
            text("SELECT id, lat, lon FROM locations WHERE name = :ad"),
            {"ad": sehir},
        ).fetchone()
    if satir is None:
        raise SystemExit(f"'{sehir}' locations tablosunda yok!")
    return satir


def yillar():
    son_yil = int(BITIS_TARIHI[:4])
    for yil in range(BASLANGIC_YILI, son_yil + 1):
        bas = f"{yil}-01-01"
        son = f"{yil}-12-31" if yil < son_yil else BITIS_TARIHI
        yield yil, bas, son


def api_cek(adres, degiskenler, lat, lon, bas, son):
    parametreler = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(degiskenler),
        "start_date": bas,
        "end_date": son,
        "timezone": "Europe/Istanbul",
    }
    cevap = requests.get(adres, params=parametreler, timeout=120)
    if cevap.status_code != 200:
        print("API hatası:", cevap.text)
        cevap.raise_for_status()
    return cevap.json()["hourly"]


def kayitlara_cevir(hourly, eslesme, location_id):
    kayitlar = []
    for i, zaman in enumerate(hourly["time"]):
        kayit = {"location_id": location_id, "ts": zaman}
        for api_adi, sutun in eslesme.items():
            kayit[sutun] = hourly[api_adi][i]
        kayitlar.append(kayit)
    return kayitlar


def sehri_isle(sehir):
    location_id, lat, lon = sehri_oku(sehir)
    print(f"\nŞehir: {sehir} (id={location_id}, lat={lat}, lon={lon})")

    for yil, bas, son in yillar():
        # 1) hava kalitesi
        hourly = api_cek(HAVA_URL, HAVA_DEGISKENLER, lat, lon, bas, son)
        kayitlar = kayitlara_cevir(hourly, HAVA_DEGISKENLER, location_id)
        dolu = sum(1 for k in kayitlar if k["pm2_5"] is not None)
        with engine.begin() as conn:
            conn.execute(SQL_HAVA, kayitlar)
        print(f"{yil} hava kalitesi : {len(kayitlar)} saat, PM2.5 dolu: {dolu}")
        time.sleep(1)

        # 2) hava durumu
        hourly = api_cek(DURUM_URL, DURUM_DEGISKENLER, lat, lon, bas, son)
        kayitlar = kayitlara_cevir(hourly, DURUM_DEGISKENLER, location_id)
        dolu = sum(1 for k in kayitlar if k["temp"] is not None)
        with engine.begin() as conn:
            conn.execute(SQL_DURUM, kayitlar)
        print(f"{yil} hava durumu   : {len(kayitlar)} saat, sıcaklık dolu: {dolu}")
        time.sleep(1)


def main():
    for sehir in SEHIRLER:
        sehri_isle(sehir)
    print("\nBitti.")


if __name__ == "__main__":
    main()