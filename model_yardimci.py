import json
from sqlalchemy import text
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from db import engine


def sehir_id_bul(sehir):
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT id FROM locations WHERE name = :ad"), {"ad": sehir}
        ).scalar_one()


def metrikleri_hesapla(gercek, tahmin):
    rmse = mean_squared_error(gercek, tahmin) ** 0.5
    mae = mean_absolute_error(gercek, tahmin)
    r2 = r2_score(gercek, tahmin)
    return float(rmse), float(mae), float(r2)


def sonuclari_kaydet(model_adi, sehir_id, horizon, params,
                     hedef_zamanlar, tahmin, gercek):
    """model_runs, predictions ve model_metrics tablolarına yazar."""
    rmse, mae, r2 = metrikleri_hesapla(gercek, tahmin)

    kayitlar = [
        {"location_id": sehir_id, "target_ts": t.to_pydatetime(),
         "tahmin": float(p), "gercek": float(g)}
        for t, p, g in zip(hedef_zamanlar, tahmin, gercek)
    ]

    with engine.begin() as conn:
        run_id = conn.execute(
            text("""INSERT INTO model_runs
                        (model_name, location_id, horizon_saat, params_json)
                    VALUES (:model, :loc, :ufuk, :params)
                    RETURNING id"""),
            {"model": model_adi, "loc": sehir_id, "ufuk": horizon,
             "params": json.dumps(params)},
        ).scalar_one()

        for k in kayitlar:
            k["run_id"] = run_id
        conn.execute(
            text("""INSERT INTO predictions
                        (run_id, location_id, target_ts, predicted_pm25, actual_pm25)
                    VALUES (:run_id, :location_id, :target_ts, :tahmin, :gercek)"""),
            kayitlar,
        )
        conn.execute(
            text("""INSERT INTO model_metrics (run_id, rmse, mae, r2)
                    VALUES (:run_id, :rmse, :mae, :r2)"""),
            {"run_id": run_id, "rmse": rmse, "mae": mae, "r2": r2},
        )
    return run_id, rmse, mae, r2