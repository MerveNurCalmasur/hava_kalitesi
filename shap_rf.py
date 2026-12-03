import json
import sys
import time
import matplotlib
matplotlib.use("Agg")          # pencere açmadan dosyaya kaydet
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sqlalchemy import text

from ayarlar import BOLME_TARIHI, EGITIM_BASLANGIC
from db import engine
from ozellikler import veri_oku, ozellik_uret, zamana_gore_bol
from model_yardimci import sehir_id_bul

if len(sys.argv) < 3:
    raise SystemExit("Kullanım: python shap_rf.py <Sehir> <ufuk>\n"
                     "Örnek:    python shap_rf.py Erzurum 24")
SEHIR = sys.argv[1]
UFUK = int(sys.argv[2])
N_ORNEK = 1500      # SHAP test döneminden rastgele bu kadar saat üzerinde hesaplanır

sehir_id = sehir_id_bul(SEHIR)

# Ayarlı RF'in parametrelerini veritabanından oku (rf_arama.py yazmıştı)
with engine.connect() as conn:
    ham = conn.execute(
        text("""SELECT params_json FROM model_runs
                WHERE model_name LIKE 'Random Forest ayarli%'
                  AND location_id = :l AND horizon_saat = :u
                ORDER BY id DESC LIMIT 1"""),
        {"l": sehir_id, "u": UFUK},
    ).scalar_one_or_none()
if ham is None:
    raise SystemExit("Bu şehir ve ufuk için ayarlı RF kaydı yok. Önce rf_arama.py çalıştır.")
p = json.loads(ham)
rf_params = {k: p[k] for k in ["n_estimators", "min_samples_leaf", "max_features", "max_depth"]}
print(f"{SEHIR}, {UFUK} saat | ayarlı RF parametreleri: {rf_params}")

df = veri_oku(SEHIR)
X, y = ozellik_uret(df, UFUK)
X_egitim, X_test, y_egitim, y_test = zamana_gore_bol(
    X, y, BOLME_TARIHI, UFUK, EGITIM_BASLANGIC[SEHIR])
model = RandomForestRegressor(random_state=42, n_jobs=-1, **rf_params).fit(X_egitim, y_egitim)

X_ornek = X_test.sample(n=min(N_ORNEK, len(X_test)), random_state=42).sort_index()
print(f"SHAP hesaplanıyor ({len(X_ornek)} test saati)... birkaç dakika sürebilir.")
t0 = time.time()
aciklayici = shap.TreeExplainer(model)
try:
    sv = aciklayici(X_ornek)
except Exception as hata:
    print("Uyarı (toplamsallık kontrolü kapatılarak yeniden denendi):", hata)
    sv = aciklayici(X_ornek, check_additivity=False)
print(f"SHAP hesabı bitti: {time.time() - t0:.0f} sn")

# Ortalama |SHAP| = öznitelik önemi
tablo = pd.DataFrame({"oznitelik": X_ornek.columns,
                      "ort_mutlak_shap": np.abs(sv.values).mean(axis=0)}
                     ).sort_values("ort_mutlak_shap", ascending=False)
tablo.to_csv(f"shap_{SEHIR}_{UFUK}saat.csv", index=False, encoding="utf-8-sig")
print("\nEn önemli 8 öznitelik (ortalama |SHAP|, µg/m³):")
print(tablo.head(8).to_string(index=False))

baslik = f"{SEHIR}, {UFUK} saat sonrası (Random Forest)"
shap.plots.beeswarm(sv, max_display=12, show=False)
plt.title(baslik + ": SHAP özeti")
plt.savefig(f"shap_{SEHIR}_{UFUK}saat_ozet.png", dpi=150, bbox_inches="tight")
plt.close("all")

shap.plots.bar(sv, max_display=12, show=False)
plt.title(baslik + ": ortalama |SHAP|")
plt.savefig(f"shap_{SEHIR}_{UFUK}saat_onem.png", dpi=150, bbox_inches="tight")
plt.close("all")
print(f"\nGrafikler kaydedildi: shap_{SEHIR}_{UFUK}saat_ozet.png ve shap_{SEHIR}_{UFUK}saat_onem.png")