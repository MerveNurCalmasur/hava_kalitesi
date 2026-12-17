import os
import base64
import pandas as pd
import streamlit as st
from sqlalchemy import text

from db import engine

st.set_page_config(page_title="Hava Kalitesi Tahmini")


# ---------- Arka plan resmi ----------
def arka_plan_ekle(dosya):
    if not os.path.exists(dosya):
        return  # resim yoksa düz arka planla devam eder
    with open(dosya, "rb") as f:
        veri = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpeg;base64,{veri}");
            background-size: cover;
            background-attachment: fixed;
        }}
        .block-container {{
            background-color: rgba(255, 255, 255, 0.85);
            padding: 2rem;
            border-radius: 10px;
            margin-top: 2rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


arka_plan_ekle(os.path.join(os.path.dirname(__file__), "arkaplan.jpg"))

# ---------- Seçenekler ----------
SEHIRLER = ["Erzurum", "Ankara", "Istanbul"]
UFUKLAR = {"1 saat sonrası": 1, "24 saat sonrası": 24}
# Ekranda görünen ad -> veritabanındaki model adı (ayarlı sürümler)
MODELLER = {
    "Baseline": "Baseline (persistence)",
    "Decision Tree": "Decision Tree ayarli (egitim 2022+)",
    "Random Forest": "Random Forest ayarli (egitim 2022+)",
    "SVR": "SVR ayarli (egitim 2022+)",
    "LSTM": "LSTM ayarli (egitim 2022+)",
}


# ---------- Veritabanından okuyan fonksiyonlar ----------
def calisma_bul(sehir, ufuk, db_model_adi):
    """Bu şehir, ufuk ve model için en son eğitim kaydının id'sini bulur."""
    with engine.connect() as conn:
        return conn.execute(
            text("""SELECT r.id FROM model_runs r
                    JOIN locations l ON l.id = r.location_id
                    WHERE l.name = :sehir AND r.horizon_saat = :ufuk
                      AND r.model_name = :model
                    ORDER BY r.id DESC LIMIT 1"""),
            {"sehir": sehir, "ufuk": ufuk, "model": db_model_adi},
        ).scalar_one_or_none()


def tahminleri_oku(run_id):
    with engine.connect() as conn:
        sonuc = conn.execute(
            text("""SELECT target_ts, predicted_pm25, actual_pm25
                    FROM predictions WHERE run_id = :r ORDER BY target_ts"""),
            {"r": run_id},
        )
        df = pd.DataFrame(sonuc.fetchall(), columns=list(sonuc.keys()))
    df["target_ts"] = pd.to_datetime(df["target_ts"])
    return df.set_index("target_ts")


def metrikleri_oku(run_id):
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT rmse, mae, r2 FROM model_metrics WHERE run_id = :r"),
            {"r": run_id},
        ).fetchone()


# ---------- Sayfa ----------
st.title("Hava Kalitesi Tahmin Sistemi")
st.write("Erzurum, Ankara ve İstanbul için PM2.5 tahminleri.")

sehir = st.selectbox("Şehir seç:", SEHIRLER)
ufuk_adi = st.radio("Ne kadar sonrası tahmin edilsin?", list(UFUKLAR))
model_adi = st.selectbox("Model seç:", list(MODELLER))
ufuk = UFUKLAR[ufuk_adi]

# Buton 1: seçilen modelin tahminini göster
if st.button("Tahmini Göster"):
    run_id = calisma_bul(sehir, ufuk, MODELLER[model_adi])
    if run_id is None:
        st.warning("Bu seçim için kayıtlı sonuç bulunamadı.")
    else:
        df = tahminleri_oku(run_id)
        son_7_gun = df[df.index > df.index.max() - pd.Timedelta(days=7)]
        son_7_gun = son_7_gun.rename(
            columns={"actual_pm25": "Gerçek", "predicted_pm25": "Tahmin"})

        st.subheader(f"{sehir} - {model_adi} - {ufuk_adi}")
        st.line_chart(son_7_gun[["Gerçek", "Tahmin"]])
        st.caption("Son 7 günün saatlik PM2.5 değerleri (µg/m³).")

        rmse, mae, r2 = metrikleri_oku(run_id)
        st.write("Tüm test dönemi (2025-2026) için başarı ölçütleri:")
        st.write(f"RMSE: {rmse:.2f}")
        st.write(f"MAE: {mae:.2f}")
        st.write(f"R2: {r2:.3f}")

# Buton 2: aynı şehir ve ufuk için tüm modelleri karşılaştır
if st.button("Tüm Modelleri Karşılaştır"):
    satirlar = []
    for ad, db_ad in MODELLER.items():
        run_id = calisma_bul(sehir, ufuk, db_ad)
        if run_id is None:
            continue
        rmse, mae, r2 = metrikleri_oku(run_id)
        satirlar.append({"Model": ad, "RMSE": round(rmse, 2),
                         "MAE": round(mae, 2), "R2": round(r2, 3)})

    if len(satirlar) == 0:
        st.warning("Bu seçim için kayıtlı sonuç bulunamadı.")
    else:
        tablo = pd.DataFrame(satirlar).set_index("Model")
        st.subheader(f"{sehir} - {ufuk_adi}: model karşılaştırması")
        st.table(tablo.astype(str))
        st.bar_chart(tablo["RMSE"])
        st.caption("RMSE ve MAE ne kadar küçükse, R2 ne kadar büyükse model o kadar iyidir.")

st.caption("Veri kaynağı: Open-Meteo (CAMS hava kalitesi ve ERA5 hava durumu verileri).")