import pandas as pd
from sqlalchemy import text
from db import engine

# Veritabanındaki model adı -> tabloda görünecek kısa ad
ADLAR = {
    "Baseline (persistence)": "Baseline",
    "Random Forest (egitim 2022+)": "RF",
    "Random Forest ayarli (egitim 2022+)": "RF ayarli",
    "Decision Tree (egitim 2022+)": "DT",
    "Decision Tree ayarli (egitim 2022+)": "DT ayarli",
    "SVR (egitim 2022+)": "SVR",
    "SVR ayarli (egitim 2022+)": "SVR ayarli",
    "LSTM (egitim 2022+)": "LSTM",
    "LSTM ayarli (egitim 2022+)": "LSTM ayarli",
}
SIRA = list(ADLAR.values())

SORGU = text("""
    SELECT r.id AS run_id, l.name AS sehir, r.horizon_saat AS ufuk, r.model_name,
           m.rmse, m.mae, m.r2
    FROM model_metrics m
    JOIN model_runs r ON r.id = m.run_id
    JOIN locations l ON l.id = r.location_id
    ORDER BY r.id
""")

with engine.connect() as conn:
    sonuc = conn.execute(SORGU)
    df = pd.DataFrame(sonuc.fetchall(), columns=list(sonuc.keys()))

df = df[df["model_name"].isin(ADLAR)].copy()
df["model"] = df["model_name"].map(ADLAR)
# Aynı model aynı şehir/ufuk için birden fazla yazıldıysa sonuncusunu al
df = df.drop_duplicates(subset=["sehir", "ufuk", "model"], keep="last")
df["ufuk"] = df["ufuk"].astype(int)


def pivot(sutun):
    t = df.pivot(index=["sehir", "ufuk"], columns="model", values=sutun)
    return t.reindex(columns=[s for s in SIRA if s in t.columns])


for baslik, sutun, basamak in [("RMSE (düşük = iyi)", "rmse", 3),
                               ("MAE (düşük = iyi)", "mae", 3),
                               ("R2 (yüksek = iyi)", "r2", 3)]:
    print(f"\n{baslik}")
    print(pivot(sutun).round(basamak).to_string())

print("\nEn düşük RMSE'ye sahip model:")
en_iyi = df.loc[df.groupby(["sehir", "ufuk"])["rmse"].idxmin()][["sehir", "ufuk", "model", "rmse"]]
print(en_iyi.round(3).to_string(index=False))

df.sort_values(["sehir", "ufuk", "rmse"])[["sehir", "ufuk", "model", "rmse", "mae", "r2"]].to_csv(
    "tum_sonuclar.csv", index=False, encoding="utf-8-sig")
print("\nTüm sonuçlar tum_sonuclar.csv dosyasına kaydedildi.")