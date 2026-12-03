from sqlalchemy import create_engine
from sqlalchemy.engine import URL

try:
    from yerel_ayar import KULLANICI, SIFRE, HOST, PORT, VERITABANI
except ImportError:
    raise SystemExit(
        "yerel_ayar.py bulunamadı.\n"
        "yerel_ayar_ornek.py dosyasını kopyalayıp adını yerel_ayar.py yap, "
        "içine kendi PostgreSQL şifreni yaz."
    )

url = URL.create(
    "postgresql+psycopg2",
    username=KULLANICI,
    password=SIFRE,
    host=HOST,
    port=PORT,
    database=VERITABANI,
)
engine = create_engine(url)