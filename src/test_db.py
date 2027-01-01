import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()
db_url = os.getenv("DATABASE_URL")

if not db_url:
    raise ValueError("DATABASE_URL tidak ditemukan di file .env")

engine = create_engine(db_url)
with engine.connect() as conn:
    version = conn.execute(text("SELECT version();")).scalar()
    tables = conn.execute(
        text("SELECT tablename FROM pg_tables WHERE schemaname = 'public';")
    ).fetchall()

print("Koneksi Supabase BERHASIL!")
print("PostgreSQL:", version[:50])
print("Tabel tersedia:", [t[0] for t in tables])